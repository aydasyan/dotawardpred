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
import warnings
from dataclasses import replace
from typing import List, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.cache import load_or_build_dataset
from wardpred.config import DEFAULT_CONFIG, WardConfig
from wardpred.model import (ENSEMBLE_CONFIGS, GRID, N_CELLS, SPATIAL_PARAMS,
                            _apply_spatial_priors, _compute_oof_priors,
                            _expected_calibration_error, _fit_single_ranker,
                            _softmax_rows, build_candidate_table,
                            evaluate_quality, fit_spatial_priors,
                            train_ward_classifier)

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
        ("Spatial QuerySoftMax", False),
        ("Spatial Ensemble3", True),
    ]
    for name, ensemble in spatial_runs:
        t0 = time.monotonic()
        model, meta = train_ward_classifier(
            dataset, model_type="spatial", ensemble=ensemble, cfg=cfg)
        m = evaluate_quality(model, dataset, cfg=cfg, meta=meta)
        rows.append((name, m))
        print(f"  {name:30s} Top-1 {m.get('top1', float('nan')):.3f} | "
              f"Top-3 {m.get('top3', float('nan')):.3f} | "
              f"Near {m.get('near_miss', float('nan')):.3f} | "
              f"NLL {m.get('nll', float('nan')):.3f} | "
              f"{time.monotonic() - t0:.0f} с")
    return rows


def run_simple_baselines(dataset: pd.DataFrame, cfg: WardConfig, seed: int = 2026) -> None:
    """Сравнение простых spatial-моделей (статистика, LR, DecisionTree, HistGradientBoosting)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, va_idx = next(splitter.split(dataset, dataset["cell"], groups=dataset["match_id"]))
    tr_df = dataset.iloc[tr_idx].reset_index(drop=True)
    va_df = dataset.iloc[va_idx].reset_index(drop=True)
    yt_tr = tr_df["cell"].to_numpy(np.int64)
    yt_va = va_df["cell"].to_numpy(np.int64)

    priors = fit_spatial_priors(tr_df, "cell")
    oof_mats = _compute_oof_priors(tr_df, "cell", "match_id", n_splits=5)
    val_mats = _apply_spatial_priors(va_df, priors)

    X_tr = build_candidate_table(tr_df, oof_mats, cfg=cfg).to_numpy(np.float32)
    y_tr = (np.tile(np.arange(N_CELLS), len(tr_df)) == np.repeat(yt_tr, N_CELLS)).astype(np.int8)
    X_va = build_candidate_table(va_df, val_mats, cfg=cfg).to_numpy(np.float32)

    print(f"\n=== Сравнение простых моделей (holdout seed={seed}, n_val={len(va_df)}) ===")

    def _print_row(name: str, proba: np.ndarray, dt: float) -> None:
        proba = np.clip(proba, 1e-12, 1.0)
        proba = proba / proba.sum(axis=1, keepdims=True)
        ord_ = np.argsort(-proba, axis=1)
        h1 = float((ord_[:, 0] == yt_va).mean())
        h3 = float((ord_[:, :3] == yt_va[:, None]).any(axis=1).mean())
        h5 = float((ord_[:, :5] == yt_va[:, None]).any(axis=1).mean())
        ch = np.maximum(np.abs(ord_[:, 0] // GRID - yt_va // GRID),
                        np.abs(ord_[:, 0] % GRID - yt_va % GRID))
        near = float((ch <= 1).mean())
        nll = float(-np.log(np.clip(proba[np.arange(len(yt_va)), yt_va], 1e-9, 1.0)).mean())
        onehot = np.zeros_like(proba)
        onehot[np.arange(len(yt_va)), yt_va] = 1.0
        brier = float(np.sum((proba - onehot) ** 2, axis=1).mean())
        ece = _expected_calibration_error(proba, yt_va)
        ranks = np.where(ord_ == yt_va[:, None])[1] + 1
        mrr = float((1.0 / ranks).mean())
        ndcg5 = float(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
        print(f"  {name:30s} Top-1 {h1:.3f} | Top-3 {h3:.3f} | Top-5 {h5:.3f} | "
              f"Near {near:.3f} | MRR {mrr:.3f} | NDCG@5 {ndcg5:.3f} | "
              f"NLL {nll:.3f} | Brier {brier:.3f} | ECE {ece:.4f} | {dt:4.1f} с", flush=True)

    _print_row("Baseline: prior_trans", val_mats[3], 0.0)

    t0 = time.monotonic()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=200))
    lr.fit(X_tr, y_tr)
    lr_tr = lr.decision_function(X_tr).reshape(len(tr_df), N_CELLS)
    lr_va = lr.decision_function(X_va).reshape(len(va_df), N_CELLS)
    res_t = minimize_scalar(
        lambda T: -np.log(np.clip(_softmax_rows(lr_tr / T)[np.arange(len(yt_tr)), yt_tr], 1e-9, 1.0)).mean(),
        bounds=(0.1, 10.0), method="bounded",
    )
    _print_row(f"LogisticRegression (T={res_t.x:.2f})", _softmax_rows(lr_va / res_t.x),
               time.monotonic() - t0)

    t0 = time.monotonic()
    tree = DecisionTreeClassifier(max_depth=7, min_samples_leaf=50, random_state=seed)
    tree.fit(X_tr, y_tr)
    tree_p = tree.predict_proba(X_va)[:, 1].reshape(len(va_df), N_CELLS)
    _print_row("DecisionTree (d=7)", tree_p, time.monotonic() - t0)

    t0 = time.monotonic()
    hgb = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.06,
        l2_regularization=10.0, random_state=seed)
    hgb.fit(X_tr, y_tr)
    hgb_sc = hgb.decision_function(X_va).reshape(len(va_df), N_CELLS)
    _print_row("HistGradientBoosting", _softmax_rows(hgb_sc), time.monotonic() - t0)

    t0 = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        mlp = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=20,
                          batch_size=2048, early_stopping=True, random_state=seed),
        )
        mlp.fit(X_tr, y_tr)
    mlp_tr_p = np.clip(mlp.predict_proba(X_tr)[:, 1], 1e-9, 1.0 - 1e-9)
    mlp_tr_sc = np.log(mlp_tr_p / (1.0 - mlp_tr_p)).reshape(len(tr_df), N_CELLS)
    mlp_va_p = np.clip(mlp.predict_proba(X_va)[:, 1], 1e-9, 1.0 - 1e-9)
    mlp_va_sc = np.log(mlp_va_p / (1.0 - mlp_va_p)).reshape(len(va_df), N_CELLS)
    res_mlp = minimize_scalar(
        lambda T: -np.log(np.clip(_softmax_rows(mlp_tr_sc / T)[np.arange(len(yt_tr)), yt_tr], 1e-9, 1.0)).mean(),
        bounds=(0.1, 10.0), method="bounded",
    )
    _print_row(f"MLP (64,32) (T={res_mlp.x:.2f})", _softmax_rows(mlp_va_sc / res_mlp.x),
               time.monotonic() - t0)


def run_spatial_cv(dataset: pd.DataFrame, cfg: WardConfig, n_splits: int = 5,
                   folds: Optional[List[int]] = None) -> None:
    """Честная k-fold GroupKFold оценка одиночной Spatial-модели и 3-модельного ансамбля."""
    gkf = GroupKFold(n_splits=n_splits)
    selected = set(folds) if folds is not None else None
    single_res, ens_res = [], []
    t_cv = time.monotonic()
    print(f"\n=== {n_splits}-fold GroupKFold (Spatial, n={len(dataset)}"
          f"{f', folds={sorted(selected)}' if selected is not None else ''}) ===")
    for fold, (ti, vi) in enumerate(gkf.split(dataset, dataset["cell"], groups=dataset["match_id"])):
        if selected is not None and fold not in selected:
            continue
        t0 = time.monotonic()
        tdf = dataset.iloc[ti].reset_index(drop=True)
        vdf = dataset.iloc[vi].reset_index(drop=True)
        oof_pr = _compute_oof_priors(tdf, "cell", "match_id", n_splits=5)
        val_pr = _apply_spatial_priors(vdf, fit_spatial_priors(tdf, "cell"))

        Xt = build_candidate_table(tdf, oof_pr, cfg=cfg)
        yt = (np.tile(np.arange(N_CELLS), len(tdf))
              == np.repeat(tdf["cell"].to_numpy(np.int64), N_CELLS)).astype(np.float32)
        gt = np.repeat(np.arange(len(tdf), dtype=np.int32), N_CELLS)

        Xv = build_candidate_table(vdf, val_pr, cfg=cfg)
        yv = (np.tile(np.arange(N_CELLS), len(vdf))
              == np.repeat(vdf["cell"].to_numpy(np.int64), N_CELLS)).astype(np.float32)
        gv = np.repeat(np.arange(len(vdf), dtype=np.int32), N_CELLS)

        tr_pool, va_pool = Pool(Xt, yt, group_id=gt), Pool(Xv, yv, group_id=gv)
        scores_list = []
        for idx, cfg_ov in enumerate(ENSEMBLE_CONFIGS):
            params = {**SPATIAL_PARAMS, **cfg_ov, "verbose": False,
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
            ece = _expected_calibration_error(proba, yt_v)
            ranks = np.where(ord_ == yt_v[:, None])[1] + 1
            mrr = float((1.0 / ranks).mean())
            ndcg5 = float(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
            target_list.append((h1, h3, h5, near, nll, ece, mrr, ndcg5))
        s, e = single_res[-1], ens_res[-1]
        print(f"  Fold {fold} ({time.monotonic() - t0:.0f}с) | single: T1={s[0]:.3f} T3={s[1]:.3f} "
              f"Near={s[3]:.3f} MRR={s[6]:.3f} N5={s[7]:.3f} NLL={s[4]:.3f} ECE={s[5]:.4f} | "
              f"ens3: T1={e[0]:.3f} T3={e[1]:.3f} Near={e[3]:.3f} MRR={e[6]:.3f} N5={e[7]:.3f} "
              f"NLL={e[4]:.3f} ECE={e[5]:.4f}", flush=True)

    if not single_res:
        print("  Нет выбранных фолдов для расчёта")
        return
    sr, er = np.array(single_res), np.array(ens_res)
    print(f"  Общее время CV: {time.monotonic() - t_cv:.1f} с", flush=True)
    print(f"  MEAN SINGLE: Top-1 {sr[:,0].mean():.3f}±{sr[:,0].std():.3f} | "
          f"Top-3 {sr[:,1].mean():.3f}±{sr[:,1].std():.3f} | Top-5 {sr[:,2].mean():.3f} | "
          f"Near {sr[:,3].mean():.3f} | MRR {sr[:,6].mean():.3f} | NDCG@5 {sr[:,7].mean():.3f} | "
          f"NLL {sr[:,4].mean():.3f} | ECE {sr[:,5].mean():.4f}", flush=True)
    print(f"  MEAN ENS-3 : Top-1 {er[:,0].mean():.3f}±{er[:,0].std():.3f} | "
          f"Top-3 {er[:,1].mean():.3f}±{er[:,1].std():.3f} | Top-5 {er[:,2].mean():.3f} | "
          f"Near {er[:,3].mean():.3f} | MRR {er[:,6].mean():.3f} | NDCG@5 {er[:,7].mean():.3f} | "
          f"NLL {er[:,4].mean():.3f} | ECE {er[:,5].mean():.4f}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B-эксперименты качества модели")
    parser.add_argument("matches", nargs="+", help="json/dem/json.gz-файлы или glob")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true",
                        help="пересобрать per-match кэш признаков")
    parser.add_argument("--skip-6800", action="store_true",
                        help="пропустить прогон границ ±6800")
    parser.add_argument("--skip-matrix", action="store_true",
                        help="пропустить матрицу и запустить только --baselines/--cv")
    parser.add_argument("--baselines", action="store_true",
                        help="сравнить простые модели (prior_trans, LogisticRegression, DecisionTree, HistGradientBoosting)")
    parser.add_argument("--cv", type=int, default=0,
                        help="дополнительно запустить k-fold GroupKFold для Spatial (например 5)")
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="подмножество фолдов для --cv (например --folds 0 1 2 для второго ПК)")
    args = parser.parse_args()

    if not args.skip_6800 and not args.skip_matrix:
        cfg_base = _cfg_for(6800.0)
        ds_base = build_dataset(args.matches, cfg_base, args.workers, "ext6800", args.rebuild)
        run_matrix(ds_base, cfg_base, "Границы ±6800")

    cfg_wide = _cfg_for(EXTENDED_EXTENT)
    ds_wide = build_dataset(args.matches, cfg_wide, args.workers, "ext8200", args.rebuild)
    if not args.skip_matrix:
        run_matrix(ds_wide, cfg_wide, f"Границы ±{EXTENDED_EXTENT:.0f}")

    if args.baselines:
        run_simple_baselines(ds_wide, cfg_wide)

    if args.cv >= 2:
        run_spatial_cv(ds_wide, cfg_wide, n_splits=args.cv, folds=args.folds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
