"""Post-hoc разбор ошибок модели на отложенных матчах (TODO #5 из README).

Считает на том же сплите, что обучение:
  * долю «промахов мимо соседней клетки» (Chebyshev-расстояние <= 1) — насколько
    модель близка, даже когда Top-1 мимо;
  * ошибки по фазам игры и по времени невидимости вардера;
  * топ пар (истинная клетка -> предсказанная) среди промахов.

Пример:
    python analyze_errors.py "replays/*.json.gz" --workers 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.config import DEFAULT_CONFIG
from wardpred.features import xy_to_cell
from wardpred.model import GRID, train_ward_classifier
from experiments import build_dataset


def _cell_rc(cell: np.ndarray):
    return cell // GRID, cell % GRID


def main() -> int:
    parser = argparse.ArgumentParser(description="Разбор ошибок модели")
    parser.add_argument("matches", nargs="+", help="json/dem/json.gz-файлы или glob")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    dataset = build_dataset(args.matches, cfg, args.workers, "ext8200", args.rebuild)

    from sklearn.model_selection import GroupShuffleSplit
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    X = dataset[[c for c in dataset.columns if c not in ("cell", "ward_x", "ward_y", "match_id")]]
    y = dataset["cell"].astype(int)
    train_idx, val_idx = next(splitter.split(X, y, groups=dataset["match_id"]))

    model, meta = train_ward_classifier(dataset)
    feature_cols = meta["feature_cols"]
    classes = np.asarray(model.classes_)
    y_val = y.iloc[val_idx]
    seen = y_val.isin(classes).to_numpy()
    val = dataset.iloc[val_idx][seen].copy()
    proba = model.predict_proba(val[feature_cols])
    pred = classes[np.argmax(proba, axis=1)]
    top3 = classes[np.argsort(-proba, axis=1)[:, :3]]
    yt = val["cell"].to_numpy()

    hit1 = pred == yt
    hit3 = (top3 == yt[:, None]).any(axis=1)
    pr, pc = _cell_rc(pred)
    tr, tc = _cell_rc(yt)
    cheb = np.maximum(np.abs(pr - tr), np.abs(pc - tc))
    near = cheb <= 1

    print(f"\n=== Ошибки модели (n={len(val)}) ===")
    print(f"Top-1: {hit1.mean():.3f} | Top-3: {hit3.mean():.3f} | "
          f"промах не дальше соседней клетки: {near.mean():.3f}")
    print(f"Среднее Chebyshev-расстояние ошибки: {cheb[~hit1].mean():.2f} клеток")

    print("\nПо времени невидимости вардера:")
    bins = [0, 5, 15, 30, 60, 120, 600]
    labels = ["0-5с", "5-15с", "15-30с", "30-60с", "60-120с", "120с+"]
    tu = val["time_unseen"].to_numpy()
    for lo, hi, lab in zip(bins[:-1], bins[1:], labels):
        mask = (tu >= lo) & (tu < hi)
        if mask.any():
            print(f"  {lab:7s} n={int(mask.sum()):4d} | Top-1 {hit1[mask].mean():.3f} | "
                  f"near {near[mask].mean():.3f}")

    print("\nПо фазам игры:")
    gt = val["game_time"].to_numpy()
    for name, lo, hi in (("early", -1e9, 600), ("mid", 600, 1500), ("late", 1500, 1e9)):
        mask = (gt >= lo) & (gt < hi)
        if mask.any():
            print(f"  {name:5s} n={int(mask.sum()):4d} | Top-1 {hit1[mask].mean():.3f} | "
                  f"near {near[mask].mean():.3f}")

    print("\nТоп-10 промахов (истина -> предсказание):")
    misses = pd.DataFrame({"true": yt[~hit1], "pred": pred[~hit1]})
    top_miss = misses.value_counts().head(10)
    for (t, p), cnt in top_miss.items():
        print(f"  {int(t):2d} -> {int(p):2d}: {cnt} раз (Chebyshev "
              f"{max(abs(t // GRID - p // GRID), abs(t % GRID - p % GRID))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
