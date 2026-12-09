"""A/B-эксперименты качества модели (multiclass vs Spatial QuerySoftMax, границы карты, 5-fold CV).

Датасет признаков кэшируется по матчам в data/match_cache/<sig>/.

Примеры:
    python experiments.py "replays/*.json.gz" --workers 4
    python experiments.py "replays/*.json.gz" --workers 4 --cv 5
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.cache import load_or_build_dataset
from wardpred.config import DEFAULT_CONFIG, WardConfig
from wardpred.model import (ENSEMBLE_CONFIGS, GRID, N_CELLS, SPATIAL_PARAMS,
                            _apply_spatial_priors, _compute_oof_priors,
                            _fit_single_ranker, _softmax_rows,
                            build_candidate_table, evaluate_quality,
                            fit_spatial_priors, train_ward_classifier)

EXTENDED_EXTENT = 8200.0


def _cfg_for(extent: float) -> WardConfig:
    return replace(DEFAULT_CONFIG,
                   map_min_x=-extent, map_max_x=extent,
                   map_min_y=-extent, map_max_y=extent)


def build_dataset(patterns, cfg: WardConfig, workers: int, _tag: str = "",
                  rebuild: bool = False) -> pd.DataFrame:
    """Инкрементальный per-match кэш признаков в data/match_cache/<sig>/."""
    return load_or_build_dataset(patterns, cfg=cfg, workers=workers, rebuild=rebuild)


MULTICLASS_VARIANTS = [
    ("MC: OneVsAll + sqrt-веса", {}),
    ("MC: OneVsAll без весов", {"class_weights": None}),
    ("MC: MultiClass + sqrt-веса", {"loss_function": "MultiClass",
                                    "eval_metric": "MultiClass"}),
    ("MC: MultiClass без весов", {"loss_function": "MultiClass",
                                  "eval_metric": "MultiClass",
                                  "class_weights": None}),
]

FAST_MC_PARAMS = {"iterations": 1500, "metric_period": 500, "thread_count": 4}


def run_matrix(dataset: pd.DataFrame, cfg: WardConfig, title: str,
               include_multiclass: bool = True) -> list:
    print(f"\n=== {title} (n={len(dataset)}, матчей={dataset['match_id'].nunique()}) ===")
    rows = []

    if include_multiclass:
        for name, override in MULTICLASS_VARIANTS:
            t0 = time.monotonic()
            model, meta = train_ward_classifier(
                dataset, model_type="multiclass",
                params_override={**FAST_MC_PARAMS, **override}, cfg=cfg)
            m = evaluate_quality(model, dataset, cfg=cfg, meta=meta)
            rows.append((name, m))
            print(f"  {name:30s} Top-1 {m.get('top1', float('nan')):.3f} | "
                  f"Top-3 {m.get('top3', float('nan')):.3f} | "
                  f"Near {m.get('near_miss', float('nan')):.3f} | "
                  f"last_pos {m.get('last_position_top1', float('nan')):.3f} | "
                  f"{time.monotonic() - t0:.0f} с")

    spatial_runs = [
        ("Spatial QuerySoftMax (full)", False, False),
        ("Spatial QuerySoftMax (live)", True, False),
        ("Spatial Ensemble3 (live)", True, True),
    ]
    for name, live_only, ensemble in spatial_runs:
        t0 = time.monotonic()
        model, meta = train_ward_classifier(
            dataset, model_type="spatial", live_only=live_only,
            ensemble=ensemble, cfg=cfg)
        m = evaluate_quality(model, dataset, cfg=cfg, meta=meta)
        rows.append((name, m))
        print(f"  {name:30s} Top-1 {m.get('top1', float('nan')):.3f} | "
              f"Top-3 {m.get('top3', float('nan')):.3f} | "
              f"Near {m.get('near_miss', float('nan')):.3f} | "
              f"NLL {m.get('nll', float('nan')):.3f} | "
              f"{time.monotonic() - t0:.0f} с")
    return rows


def run_spatial_cv(dataset: pd.DataFrame, cfg: WardConfig, n_splits: int = 5,
                   live_only: bool = True) -> None:
    """Честная k-fold GroupKFold оценка одиночной Spatial-модели и 3-модельного ансамбля."""
    gkf = GroupKFold(n_splits=n_splits)
    single_res, ens_res = [], []
    mode = "live-only" if live_only else "full"
    print(f"\n=== {n_splits}-fold GroupKFold (Spatial {mode}, n={len(dataset)}) ===")
    for fold, (ti, vi) in enumerate(gkf.split(dataset, dataset["cell"], groups=dataset["match_id"])):
        t0 = time.monotonic()
        tdf = dataset.iloc[ti].reset_index(drop=True)
        vdf = dataset.iloc[vi].reset_index(drop=True)
        oof_pr = _compute_oof_priors(tdf, "cell", "match_id", n_splits=5)
        val_pr = _apply_spatial_priors(vdf, fit_spatial_priors(tdf, "cell"))

        Xt = build_candidate_table(tdf, oof_pr, live_only=live_only, cfg=cfg)
        yt = (np.tile(np.arange(N_CELLS), len(tdf))
              == np.repeat(tdf["cell"].to_numpy(np.int64), N_CELLS)).astype(np.float32)
        gt = np.repeat(np.arange(len(tdf), dtype=np.int32), N_CELLS)

        Xv = build_candidate_table(vdf, val_pr, live_only=live_only, cfg=cfg)
        yv = (np.tile(np.arange(N_CELLS), len(vdf))
              == np.repeat(vdf["cell"].to_numpy(np.int64), N_CELLS)).astype(np.float32)
        gv = np.repeat(np.arange(len(vdf), dtype=np.int32), N_CELLS)

        tr_pool, va_pool = Pool(Xt, yt, group_id=gt), Pool(Xv, yv, group_id=gv)
        scores_list = []
        for idx, cfg_ov in enumerate(ENSEMBLE_CONFIGS):
            params = {**SPATIAL_PARAMS, **cfg_ov, "metric_period": False,
                      "random_seed": SPATIAL_PARAMS["random_seed"] + fold * 10 + idx}
            m = _fit_single_ranker(tr_pool, va_pool, params)
            scores_list.append(np.asarray(m.predict(Xv), dtype=np.float64).reshape(len(vdf), N_CELLS))

        yt_v = vdf["cell"].to_numpy(np.int64)
        for idx_arr, target_list in ((scores_list[0], single_res), (np.mean(scores_list, axis=0), ens_res)):
            ord_ = np.argsort(-idx_arr, axis=1)
            h1 = float((ord_[:, 0] == yt_v).mean())
            h3 = float((ord_[:, :3] == yt_v[:, None]).any(axis=1).mean())
            h5 = float((ord_[:, :5] == yt_v[:, None]).any(axis=1).mean())
            ch = np.maximum(np.abs(ord_[:, 0] // GRID - yt_v // GRID),
                            np.abs(ord_[:, 0] % GRID - yt_v % GRID))
            near = float((ch <= 1).mean())
            proba = _softmax_rows(idx_arr)
            nll = float(-np.log(np.clip(proba[np.arange(len(yt_v)), yt_v], 1e-9, 1.0)).mean())
            target_list.append((h1, h3, h5, near, nll))
        s, e = single_res[-1], ens_res[-1]
        print(f"  Fold {fold} ({time.monotonic() - t0:.0f}с) | single: T1={s[0]:.3f} T3={s[1]:.3f} "
              f"Near={s[3]:.3f} NLL={s[4]:.3f} | ens3: T1={e[0]:.3f} T3={e[1]:.3f} "
              f"Near={e[3]:.3f} NLL={e[4]:.3f}")

    sr, er = np.array(single_res), np.array(ens_res)
    print(f"  MEAN SINGLE: Top-1 {sr[:,0].mean():.3f}±{sr[:,0].std():.3f} | "
          f"Top-3 {sr[:,1].mean():.3f}±{sr[:,1].std():.3f} | Top-5 {sr[:,2].mean():.3f} | "
          f"Near {sr[:,3].mean():.3f} | NLL {sr[:,4].mean():.3f}")
    print(f"  MEAN ENS-3 : Top-1 {er[:,0].mean():.3f}±{er[:,0].std():.3f} | "
          f"Top-3 {er[:,1].mean():.3f}±{er[:,1].std():.3f} | Top-5 {er[:,2].mean():.3f} | "
          f"Near {er[:,3].mean():.3f} | NLL {er[:,4].mean():.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B-эксперименты качества модели")
    parser.add_argument("matches", nargs="+", help="json/dem/json.gz-файлы или glob")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true",
                        help="пересобрать per-match кэш признаков")
    parser.add_argument("--skip-6800", action="store_true",
                        help="пропустить прогон границ ±6800")
    parser.add_argument("--cv", type=int, default=0,
                        help="дополнительно запустить k-fold GroupKFold для Spatial (например 5)")
    args = parser.parse_args()

    if not args.skip_6800:
        cfg_base = _cfg_for(6800.0)
        ds_base = build_dataset(args.matches, cfg_base, args.workers, "ext6800", args.rebuild)
        run_matrix(ds_base, cfg_base, "Границы ±6800")

    cfg_wide = _cfg_for(EXTENDED_EXTENT)
    ds_wide = build_dataset(args.matches, cfg_wide, args.workers, "ext8200", args.rebuild)
    run_matrix(ds_wide, cfg_wide, f"Границы ±{EXTENDED_EXTENT:.0f}")

    if args.cv >= 2:
        run_spatial_cv(ds_wide, cfg_wide, n_splits=args.cv, live_only=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
