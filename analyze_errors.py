"""Post-hoc разбор ошибок модели на отложенных матчах.

Поддерживает как обучение на лету (--model-type spatial|multiclass, --ensemble),
так и оценку уже сохранённой модели (--model + --meta).

Примеры:
    python analyze_errors.py "replays/*.json.gz" --workers 4
    python analyze_errors.py "replays/*.json.gz" --model ward_model.cbm --meta ward_model_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.cache import load_or_build_dataset
from wardpred.config import DEFAULT_CONFIG
from wardpred.features import xy_to_cell
from wardpred.model import (GRID, _cell_centers, _expected_calibration_error,
                            fit_spatial_priors, is_spatial_model,
                            load_model, predict_proba_matrix,
                            train_ward_classifier)


def _cell_rc(cell: np.ndarray):
    return cell // GRID, cell % GRID


def main() -> int:
    parser = argparse.ArgumentParser(description="Разбор ошибок модели")
    parser.add_argument("matches", nargs="*", help="json/dem/json.gz-файлы или glob")
    parser.add_argument("--cache", default=None, help="готовый pickle-кэш признаков")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--model-type", choices=("spatial", "multiclass"), default="spatial")
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--model", default=None, help="путь к готовой .cbm модели")
    parser.add_argument("--meta", default=None, help="путь к JSON-метаданным готовой модели")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    if args.cache:
        dataset = pd.read_pickle(args.cache)
    else:
        if not args.matches:
            raise SystemExit("Укажите matches или --cache")
        dataset = load_or_build_dataset(
            args.matches, cfg, workers=args.workers, rebuild=args.rebuild_cache, verbose=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    y = dataset["cell"].astype(int)
    train_idx, val_idx = next(splitter.split(dataset, y, groups=dataset["match_id"]))
    tr_df = dataset.iloc[train_idx].reset_index(drop=True)

    if args.model and args.meta:
        with open(args.meta, encoding="utf-8") as fh:
            meta = json.load(fh)
        model = load_model(args.model, meta)
    else:
        model, meta = train_ward_classifier(
            dataset, model_type=args.model_type,
            ensemble=args.ensemble, cfg=cfg)

    if is_spatial_model(model, meta):
        local_meta = dict(meta)
        if "priors" not in local_meta:
            local_meta["priors"] = fit_spatial_priors(tr_df, "cell")
        val = dataset.iloc[val_idx].reset_index(drop=True)
    else:
        local_meta = meta
        classes_set = set(np.asarray(model.classes_).tolist())
        seen = y.iloc[val_idx].isin(classes_set).to_numpy()
        val = dataset.iloc[val_idx][seen].reset_index(drop=True)

    proba, classes = predict_proba_matrix(model, val, meta=local_meta, cfg=cfg)
    yt = val["cell"].to_numpy(np.int64)

    order = np.argsort(-proba, axis=1)
    pred = classes[order[:, 0]]
    top3 = classes[order[:, :min(3, proba.shape[1])]]
    top5 = classes[order[:, :min(5, proba.shape[1])]]

    hit1 = pred == yt
    hit3 = (top3 == yt[:, None]).any(axis=1)
    hit5 = (top5 == yt[:, None]).any(axis=1)
    pr, pc = _cell_rc(pred)
    tr, tc = _cell_rc(yt)
    cheb = np.maximum(np.abs(pr - tr), np.abs(pc - tc))
    near = cheb <= 1

    class_to_pos = {int(c): i for i, c in enumerate(classes)}
    pos_idx = np.array([class_to_pos[int(c)] for c in yt])
    nll = float(-np.log(np.clip(proba[np.arange(len(yt)), pos_idx], 1e-9, 1.0)).mean())
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(yt)), pos_idx] = 1.0
    brier = float(np.sum((proba - onehot) ** 2, axis=1).mean())
    ece = _expected_calibration_error(proba, pos_idx)
    ranks = np.where(order == pos_idx[:, None])[1] + 1
    mrr = float((1.0 / ranks).mean())
    ndcg5 = float(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0).mean())

    lx = val["last_x"].to_numpy(np.float64)
    ly = val["last_y"].to_numpy(np.float64)
    known = (lx != -1.0) & (ly != -1.0)
    lp_top1 = float((xy_to_cell(lx[known], ly[known], cfg) == yt[known]).mean()) if known.any() else float("nan")

    print(f"\n=== Ошибки модели (n={len(val)}, type={meta.get('model_type', 'multiclass')}) ===")
    print(f"Top-1: {hit1.mean():.3f} | Top-3: {hit3.mean():.3f} | Top-5: {hit5.mean():.3f} | "
          f"Near(<=1): {near.mean():.3f} | MRR: {mrr:.3f} | NDCG@5: {ndcg5:.3f}")
    print(f"NLL: {nll:.3f} | Brier: {brier:.3f} | ECE: {ece:.4f} | last_pos: {lp_top1:.3f}")
    if (~hit1).any():
        dist_info = ""
        if "ward_x" in val.columns and "ward_y" in val.columns:
            _, _, cx, cy = _cell_centers(cfg)
            mean_u = float(np.hypot(cx[pred] - val["ward_x"].to_numpy(np.float64),
                                    cy[pred] - val["ward_y"].to_numpy(np.float64)).mean())
            dist_info = f" ({mean_u:.0f} u в среднем)"
        print(f"Среднее Chebyshev-расстояние ошибки: {cheb[~hit1].mean():.2f} клеток{dist_info}")

    print("\nПо времени невидимости вардера:")
    bins = [0, 5, 15, 30, 60, 120, 601]
    labels = ["0-5с", "5-15с", "15-30с", "30-60с", "60-120с", "120с+"]
    tu = val["time_unseen"].to_numpy()
    for lo, hi, lab in zip(bins[:-1], bins[1:], labels):
        mask = (tu >= lo) & (tu < hi)
        if mask.any():
            print(f"  {lab:7s} n={int(mask.sum()):4d} | Top-1 {hit1[mask].mean():.3f} | "
                  f"Top-3 {hit3[mask].mean():.3f} | near {near[mask].mean():.3f}")

    print("\nПо фазам игры:")
    gt = val["game_time"].to_numpy()
    for name, lo, hi in (("early", -1e9, 600), ("mid", 600, 1500), ("late", 1500, 1e9)):
        mask = (gt >= lo) & (gt < hi)
        if mask.any():
            mk = mask & known
            lp_ph = float((xy_to_cell(lx[mk], ly[mk], cfg) == yt[mk]).mean()) if mk.any() else float("nan")
            print(f"  {name:5s} n={int(mask.sum()):4d} | Top-1 {hit1[mask].mean():.3f} | "
                  f"Top-3 {hit3[mask].mean():.3f} | near {near[mask].mean():.3f} | last_pos {lp_ph:.3f}")

    print("\nТоп-10 промахов (истина -> предсказание):")
    misses = pd.DataFrame({"true": yt[~hit1], "pred": pred[~hit1]})
    for (t, p), cnt in misses.value_counts().head(10).items():
        print(f"  {int(t):2d} -> {int(p):2d}: {cnt} раз (Chebyshev "
              f"{max(abs(t // GRID - p // GRID), abs(t % GRID - p % GRID))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
