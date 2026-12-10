"""Генератор графиков и аналитического отчёта (reports/) по итогам обучения.

Формирует 8 визуализаций высокого разрешения (180 DPI) для пояснительной записки
и презентации, запускает строгую 3-частную проверку Train/Val/Test (70/15/15) и
сохраняет сводку `reports/report_summary.md` + `reports/report_metrics.json`.

Пример:
    python report.py "replays/741f/*.json.gz" --workers 4 --model ward_model.cbm --meta ward_model_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.cache import load_or_build_dataset
from wardpred.config import DEFAULT_CONFIG, WardConfig
from wardpred.features import xy_to_cell
from wardpred.model import (GAME_PHASES, GRID, N_CELLS, SPATIAL_PARAMS,
                            SpatialWardEnsemble, _apply_spatial_priors,
                            _cell_centers, _compute_oof_priors,
                            _expected_calibration_error, _fit_single_ranker,
                            _softmax_rows, build_candidate_table,
                            evaluate_3way_split, fit_spatial_priors,
                            load_model, predict_proba_matrix, proba_to_heatmap)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
})


def _calc_metrics_row(name: str, proba: np.ndarray, yt: np.ndarray,
                      classes: np.ndarray, train_time_s: float = 0.0) -> dict:
    """Единый расчёт всех метрик для таблицы сравнения и графиков."""
    proba = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    order = np.argsort(-proba, axis=1)
    ranked = classes[order]

    class_to_pos = {int(c): i for i, c in enumerate(classes)}
    pos_idx = np.array([class_to_pos[int(c)] for c in yt])
    ranks = np.where(order == pos_idx[:, None])[1] + 1

    pred1 = ranked[:, 0]
    cheb = np.maximum(np.abs(pred1 // GRID - yt // GRID), np.abs(pred1 % GRID - yt % GRID))
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(yt)), pos_idx] = 1.0

    return {
        "model": name,
        "top1": float((pred1 == yt).mean()),
        "top3": float((ranked[:, :min(3, ranked.shape[1])] == yt[:, None]).any(axis=1).mean()),
        "top5": float((ranked[:, :min(5, ranked.shape[1])] == yt[:, None]).any(axis=1).mean()),
        "near": float((cheb <= 1).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "ndcg5": float(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0).mean()),
        "nll": float(-np.log(np.clip(proba[np.arange(len(yt)), pos_idx], 1e-9, 1.0)).mean()),
        "brier": float(np.sum((proba - onehot) ** 2, axis=1).mean()),
        "ece": _expected_calibration_error(proba, pos_idx),
        "time_s": round(float(train_time_s), 1),
    }


def _plot_learning_curves(meta: dict, out_path: Path) -> bool:
    """01: кривые train/val loss (QuerySoftMax) для всех членов ансамбля."""
    curves = meta.get("eval_curves") or []
    if not curves:
        return False
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), sharey=True)
    if n == 1:
        axes = [axes]
    titles = ["Модель #1 (depth=6)", "Модель #2 (depth=5)", "Модель #3 (depth=7)"]
    for idx, (ax, c) in enumerate(zip(axes, curves)):
        l_it = c.get("learn_iters") or c.get("iters", [])
        ax.plot(l_it, c["learn"], label="Train loss", color="#1f77b4", lw=2.0, marker="o", ms=3)
        if c.get("val"):
            v_it = c.get("val_iters") or l_it
            ax.plot(v_it, c["val"], label="Val loss", color="#ff7f0e", lw=2.0)
        best_it = c.get("best_iteration", l_it[-1])
        ax.axvline(best_it, color="#2ca02c", ls="--", lw=1.3,
                   label=f"best_iter={best_it}")
        ax.set_title(titles[idx] if idx < len(titles) else f"Модель #{idx + 1}")
        ax.set_xlabel("Итерация бустинга")
        if idx == 0:
            ax.set_ylabel("QuerySoftMax Loss")
        ax.legend(loc="upper right")
    fig.suptitle("Динамика обучения Spatial QuerySoftMax (Train vs Validation)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True


def _fit_baselines_and_compare(tr_df: pd.DataFrame, va_df: pd.DataFrame,
                               X_tr: pd.DataFrame, X_va: pd.DataFrame,
                               val_mats, model, ens_proba: np.ndarray,
                               meta: dict, seed: int,
                               cfg: WardConfig) -> Tuple[List[dict], Dict[str, np.ndarray]]:
    """Обучить/собрать все 10 моделей на одном сплите и вернуть (таблица, вероятности)."""
    yt_tr = tr_df["cell"].to_numpy(np.int64)
    yt_va = va_df["cell"].to_numpy(np.int64)
    classes = np.arange(N_CELLS, dtype=np.int64)
    n_va = len(va_df)

    X_tr_np = X_tr.to_numpy(np.float32)
    X_va_np = X_va.to_numpy(np.float32)
    y_tr_bin = (np.tile(np.arange(N_CELLS), len(tr_df)) == np.repeat(yt_tr, N_CELLS)).astype(np.int8)

    rows: List[dict] = []
    probs_for_calib: Dict[str, np.ndarray] = {}

    # 1. Равномерный baseline
    p_uni = np.full((n_va, N_CELLS), 1.0 / N_CELLS, dtype=np.float64)
    rows.append(_calc_metrics_row("Uniform (1/64)", p_uni, yt_va, classes, 0.0))

    # 2. Частотный baseline по train
    counts = np.bincount(yt_tr, minlength=N_CELLS).astype(np.float64)
    p_freq_vec = (counts + 1e-3) / (counts.sum() + N_CELLS * 1e-3)
    p_freq = np.broadcast_to(p_freq_vec[None, :], (n_va, N_CELLS)).copy()
    rows.append(_calc_metrics_row("Frequency (train)", p_freq, yt_va, classes, 0.0))

    # 3. Last-position (если враг виден, пик в last_cell, иначе freq)
    lx = va_df["last_x"].to_numpy(np.float64)
    ly = va_df["last_y"].to_numpy(np.float64)
    known = (lx != -1.0) & (ly != -1.0)
    p_last = p_freq.copy()
    if known.any():
        lc_va = xy_to_cell(lx[known], ly[known], cfg)
        p_last[known] = 1e-4
        p_last[np.flatnonzero(known), lc_va] = 1.0
        p_last[known] /= p_last[known].sum(axis=1, keepdims=True)
    rows.append(_calc_metrics_row("Last Position (heuristic)", p_last, yt_va, classes, 0.0))

    # 4. Статистический prior_trans
    rows.append(_calc_metrics_row("Prior Trans (stats)", val_mats[3], yt_va, classes, 0.0))

    # 5. LogisticRegression (с температурой по train)
    t0 = time.monotonic()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=200))
    lr.fit(X_tr_np, y_tr_bin)
    lr_tr = lr.decision_function(X_tr_np).reshape(len(tr_df), N_CELLS)
    lr_va = lr.decision_function(X_va_np).reshape(n_va, N_CELLS)
    res_lr = minimize_scalar(
        lambda T: -np.log(np.clip(_softmax_rows(lr_tr / T)[np.arange(len(yt_tr)), yt_tr], 1e-9, 1.0)).mean(),
        bounds=(0.1, 10.0), method="bounded",
    )
    p_lr = _softmax_rows(lr_va / res_lr.x)
    rows.append(_calc_metrics_row("LogisticRegression", p_lr, yt_va, classes, time.monotonic() - t0))
    probs_for_calib["LogisticRegression"] = p_lr

    # 6. DecisionTree (d=7)
    t0 = time.monotonic()
    dt_clf = DecisionTreeClassifier(max_depth=7, min_samples_leaf=50, random_state=seed)
    dt_clf.fit(X_tr_np, y_tr_bin)
    p_dt = dt_clf.predict_proba(X_va_np)[:, 1].reshape(n_va, N_CELLS)
    p_dt = np.clip(p_dt, 1e-9, 1.0)
    p_dt /= p_dt.sum(axis=1, keepdims=True)
    rows.append(_calc_metrics_row("DecisionTree (d=7)", p_dt, yt_va, classes, time.monotonic() - t0))

    # 7. MLP (64, 32) NeuralNet
    t0 = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        mlp = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=20,
                          batch_size=2048, early_stopping=True, random_state=seed),
        )
        mlp.fit(X_tr_np, y_tr_bin)
    mlp_tr_p = np.clip(mlp.predict_proba(X_tr_np)[:, 1], 1e-9, 1.0 - 1e-9)
    mlp_tr_sc = np.log(mlp_tr_p / (1.0 - mlp_tr_p)).reshape(len(tr_df), N_CELLS)
    mlp_va_p = np.clip(mlp.predict_proba(X_va_np)[:, 1], 1e-9, 1.0 - 1e-9)
    mlp_va_sc = np.log(mlp_va_p / (1.0 - mlp_va_p)).reshape(n_va, N_CELLS)
    res_mlp = minimize_scalar(
        lambda T: -np.log(np.clip(_softmax_rows(mlp_tr_sc / T)[np.arange(len(yt_tr)), yt_tr], 1e-9, 1.0)).mean(),
        bounds=(0.1, 10.0), method="bounded",
    )
    p_mlp = _softmax_rows(mlp_va_sc / res_mlp.x)
    rows.append(_calc_metrics_row("MLP (64,32) NeuralNet", p_mlp, yt_va, classes, time.monotonic() - t0))
    probs_for_calib["MLP (64,32)"] = p_mlp

    # 8. HistGradientBoosting
    t0 = time.monotonic()
    hgb = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.06,
        l2_regularization=10.0, random_state=seed)
    hgb.fit(X_tr_np, y_tr_bin)
    hgb_sc = hgb.decision_function(X_va_np).reshape(n_va, N_CELLS)
    p_hgb = _softmax_rows(hgb_sc)
    rows.append(_calc_metrics_row("HistGradientBoosting", p_hgb, yt_va, classes, time.monotonic() - t0))
    probs_for_calib["HistGradientBoosting"] = p_hgb

    # 9. Spatial Single (d6) из первого члена ансамбля (если ансамбль)
    if isinstance(model, SpatialWardEnsemble):
        sc0 = np.asarray(model.models[0].predict(X_va), dtype=np.float64).reshape(n_va, N_CELLS)
        p_single = _softmax_rows(sc0)
        rows.append(_calc_metrics_row("Spatial Single (d6)", p_single, yt_va, classes,
                                      float(meta.get("train_seconds", 0.0)) / len(model.models)))

    # 10. Spatial Ensemble3
    rows.append(_calc_metrics_row("Spatial Ensemble3 (ours)", ens_proba, yt_va, classes,
                                  float(meta.get("train_seconds", 0.0))))
    probs_for_calib["Spatial Ensemble3"] = ens_proba
    return rows, probs_for_calib


def _plot_model_comparison(rows: List[dict], out_path: Path) -> None:
    """02: сравнение всех моделей (Top-1/Top-3/NDCG@5 и NLL)."""
    df = pd.DataFrame(rows)
    y = np.arange(len(df))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), sharey=True,
                                   gridspec_kw={"width_ratios": [1.5, 1.0]})
    h = 0.26
    ax1.barh(y - h, df["top1"], height=h, label="Top-1", color="#2c7bb6")
    ax1.barh(y, df["top3"], height=h, label="Top-3", color="#abd9e9")
    ax1.barh(y + h, df["ndcg5"], height=h, label="NDCG@5", color="#1a9641")
    for i, r in df.iterrows():
        ax1.text(r["top1"] + 0.008, i - h, f"{r['top1']:.3f}", va="center", fontsize=8)
        ax1.text(r["top3"] + 0.008, i, f"{r['top3']:.3f}", va="center", fontsize=8)
        ax1.text(r["ndcg5"] + 0.008, i + h, f"{r['ndcg5']:.3f}", va="center", fontsize=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["model"])
    ax1.set_xlim(0.0, max(df["top3"].max(), df["ndcg5"].max()) + 0.10)
    ax1.set_xlabel("Значение метрики (выше = лучше)")
    ax1.set_title("Качество предсказания и ранжирования")
    ax1.legend(loc="lower right")

    nll_vals = df["nll"].to_numpy()
    colors = ["#d7191c" if "Uniform" in m or "Last" in m else
              "#2b83ba" if "Spatial" in m else "#8c96c6" for m in df["model"]]
    ax2.barh(y, nll_vals, height=0.55, color=colors)
    for i, v in enumerate(nll_vals):
        ax2.text(v + 0.06, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax2.set_xlim(0.0, nll_vals.max() + 0.7)
    ax2.set_xlabel("NLL (ниже = лучше)")
    ax2.set_title("Калибровка распределения (Log-Loss)")

    fig.suptitle("Сравнение моделей и бейзлайнов на отложенных матчах (423 матча 7.41f)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_calibration(probs_map: Dict[str, np.ndarray], yt: np.ndarray, out_path: Path) -> None:
    """03: Reliability Diagram + гистограмма уверенности."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.6),
                                   gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Идеальная калибровка")
    palette = {"Spatial Ensemble3": "#1f77b4", "HistGradientBoosting": "#ff7f0e",
               "MLP (64,32)": "#2ca02c", "LogisticRegression": "#d62728"}
    bins = np.linspace(0.0, 1.0, 11)

    for name, proba in probs_map.items():
        conf = proba.max(axis=1)
        pred = proba.argmax(axis=1)
        acc = (pred == yt).astype(np.float64)
        ece = _expected_calibration_error(proba, yt)
        xs, ys = [], []
        for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
            m = (conf >= lo) & (conf <= hi if i == 9 else conf < hi)
            if m.sum() >= 5:
                xs.append(float(conf[m].mean()))
                ys.append(float(acc[m].mean()))
        col = palette.get(name, None)
        ax1.plot(xs, ys, marker="o", lw=2.0, color=col, label=f"{name} (ECE={ece:.4f})")
        ax2.hist(conf, bins=bins, histtype="step", lw=1.8, color=col, label=name)

    ax1.set_ylabel("Фактическая точность (Top-1)")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_title("Reliability Diagram — калибровка вероятностей", fontweight="bold")
    ax1.legend(loc="upper left")

    ax2.set_xlabel("Уверенность модели max p(cell)")
    ax2.set_ylabel("Число снэпшотов")
    ax2.set_title("Распределение уверенности предсказаний")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_shap(model, X_va: pd.DataFrame, va_df: pd.DataFrame,
               out_path: Path, n_samples: int = 500) -> List[dict]:
    """04: точный CatBoost TreeSHAP (ShapValues) по стратифицированной подвыборке."""
    n = min(n_samples, len(va_df))
    step_idx = np.linspace(0, len(va_df) - 1, n, dtype=int)
    rows_idx = np.concatenate([np.arange(i * N_CELLS, (i + 1) * N_CELLS) for i in step_idx])
    X_sub = X_va.iloc[rows_idx].reset_index(drop=True)
    g_sub = np.repeat(np.arange(n, dtype=np.int32), N_CELLS)
    pool = Pool(X_sub, np.zeros(len(X_sub), dtype=np.float32), group_id=g_sub)

    members = model.models if isinstance(model, SpatialWardEnsemble) else [model]
    shap_sum = None
    for m in members:
        sv = np.asarray(m.get_feature_importance(pool, type="ShapValues"), dtype=np.float64)[:, :-1]
        shap_sum = sv if shap_sum is None else (shap_sum + sv)
    shap_vals = shap_sum / len(members)  # (n*64, n_features)

    feat_names = list(X_sub.columns)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    order15 = np.argsort(-mean_abs)[:15]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))
    # Левая панель: barh mean(|SHAP|)
    y15 = np.arange(15)
    vals15 = mean_abs[order15][::-1]
    names15 = [feat_names[i] for i in order15][::-1]
    ax1.barh(y15, vals15, color="#2b83ba")
    ax1.set_yticks(y15)
    ax1.set_yticklabels(names15)
    ax1.set_xlabel("mean(|SHAP value|) — средний вклад в логит клетки")
    ax1.set_title("Топ-15 признаков по CatBoost TreeSHAP")

    # Правая панель: направленный beeswarm/scatter для Топ-10
    top10 = order15[:10][::-1]
    rng = np.random.default_rng(2026)
    pt_idx = rng.choice(len(X_sub), size=min(3500, len(X_sub)), replace=False)
    for row_pos, f_idx in enumerate(top10):
        sv_col = shap_vals[pt_idx, f_idx]
        x_col = X_sub.iloc[pt_idx, f_idx].to_numpy(np.float64)
        lo, hi = np.nanpercentile(x_col, 2), np.nanpercentile(x_col, 98)
        norm_val = np.clip((x_col - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        jitter = rng.uniform(-0.24, 0.24, size=len(pt_idx))
        sc = ax2.scatter(sv_col, np.full_like(sv_col, row_pos) + jitter,
                         c=norm_val, cmap="coolwarm", s=6, alpha=0.55, edgecolors="none")
    ax2.axvline(0.0, color="k", ls="--", lw=1.0)
    ax2.set_yticks(np.arange(10))
    ax2.set_yticklabels([feat_names[i] for i in top10])
    ax2.set_xlabel("SHAP value (влияние на логит: <0 снижает, >0 повышает)")
    ax2.set_title("Направленность влияния (Топ-10 признаков)")
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Значение признака (мин → макс)")

    fig.suptitle(f"Интерпретация SpatialWardEnsemble через TreeSHAP (n={n} снэпшотов, {len(X_sub)} пар)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return [{"feature": feat_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)} for i in order15]


def _run_ablation(X_tr: pd.DataFrame, y_tr: np.ndarray, g_tr: np.ndarray,
                  X_va: pd.DataFrame, y_va: np.ndarray, g_va: np.ndarray,
                  yt_va: np.ndarray, out_path: Path) -> List[dict]:
    """05: Ablation Study — вклад каждой группы признаков (одиночный Spatial d6, 1000 iter)."""
    groups = {
        "Без Twin Gates": ["cell_dist_gate", "eff_dist_last", "eff_reach_ratio"],
        "Без динамических башен": [
            "cell_dist_ally_tower", "cell_dist_enemy_tower", "cell_frontline_diff",
            "ally_t1_alive", "enemy_t1_alive", "ally_towers_alive", "enemy_towers_alive",
            "dist_last_tower_kill", "time_since_tower_kill",
        ],
        "Без 7m-контекста": [
            "warder_vis_ratio_7m", "dist_warder_7m", "dist_our_team_7m",
            "dist_enemy_team_7m", "dist_deaths_7m", "deaths_7m_global", "local_deaths_7m",
        ],
        "Без наших вардов и 8×8 масок": [
            "our_wards_active", "cell_has_our_ward", "cell_our_ward_adj",
            "cell_has_death_7m", "cell_deaths_7m_adj",
        ],
        "Без OOF-приоров": [
            "prior_all", "prior_team", "prior_tp", "log_prior_tp",
            "prior_trans", "log_prior_trans",
        ],
        "Без вектора и проекции": [
            "dist_proj", "is_proj_cell", "cos_vel", "fwd_dx", "fwd_dy",
        ],
    }

    p = {**SPATIAL_PARAMS, "iterations": 1000, "verbose": False}
    classes = np.arange(N_CELLS, dtype=np.int64)
    results = []

    def _fit_eval(label: str, drop_cols: List[str]) -> dict:
        cols = [c for c in X_tr.columns if c not in drop_cols]
        tr_pool = Pool(X_tr[cols], y_tr, group_id=g_tr)
        va_pool = Pool(X_va[cols], y_va, group_id=g_va)
        t0 = time.monotonic()
        m = _fit_single_ranker(tr_pool, va_pool, p)
        sc = np.asarray(m.predict(X_va[cols]), dtype=np.float64).reshape(len(yt_va), N_CELLS)
        row = _calc_metrics_row(label, _softmax_rows(sc), yt_va, classes, time.monotonic() - t0)
        return row

    base_row = _fit_eval("Полная модель (59 фич)", [])
    results.append(base_row)
    for gname, dcols in groups.items():
        results.append(_fit_eval(gname, dcols))

    abl_df = pd.DataFrame(results[1:])
    abl_df["d_top1_pp"] = (abl_df["top1"] - base_row["top1"]) * 100.0
    abl_df["d_nll"] = abl_df["nll"] - base_row["nll"]
    abl_df = abl_df.sort_values("d_nll", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), sharey=True)
    y = np.arange(len(abl_df))
    ax1.barh(y, abl_df["d_top1_pp"], color="#d95f02")
    ax1.axvline(0.0, color="k", lw=1.0)
    lo1, hi1 = float(abl_df["d_top1_pp"].min()), float(abl_df["d_top1_pp"].max())
    pad1 = max(0.22, 0.25 * (hi1 - lo1))
    ax1.set_xlim(min(lo1, 0.0) - pad1, max(hi1, 0.0) + pad1)
    for i, v in enumerate(abl_df["d_top1_pp"]):
        ax1.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f} п.п.",
                 va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(abl_df["model"])
    ax1.set_xlabel("ΔTop-1 (п.п. относительно полной модели)")
    ax1.set_title("Падение/изменение Top-1 при удалении группы")

    ax2.barh(y, abl_df["d_nll"], color="#7570b3")
    ax2.axvline(0.0, color="k", lw=1.0)
    lo2, hi2 = float(abl_df["d_nll"].min()), float(abl_df["d_nll"].max())
    pad2 = max(0.004, 0.22 * (hi2 - lo2))
    ax2.set_xlim(min(lo2, 0.0) - pad2, max(hi2, 0.0) + pad2)
    for i, v in enumerate(abl_df["d_nll"]):
        ax2.text(v + (0.0006 if v >= 0 else -0.0006), i, f"{v:+.3f}",
                 va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax2.set_xlabel("ΔNLL (рост ошибки, >0 значит группа полезна)")
    ax2.set_title("Ухудшение NLL при удалении группы")

    fig.suptitle(f"Ablation Study (Spatial d6, 59 фич, 1000 iter | Base Top-1={base_row['top1']:.3f}, NLL={base_row['nll']:.3f})",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return results


def _run_data_scaling(tr_df: pd.DataFrame, va_df: pd.DataFrame,
                      cfg: WardConfig, seed: int, out_path: Path) -> List[dict]:
    """06: зависимость качества от числа обучающих матчей на фиксированной валидации."""
    rng = np.random.default_rng(seed)
    all_matches = np.array(tr_df["match_id"].unique())
    rng.shuffle(all_matches)
    sizes = [s for s in (50, 100, 200, 300) if s < len(all_matches)] + [len(all_matches)]
    yt_va = va_df["cell"].to_numpy(np.int64)
    classes = np.arange(N_CELLS, dtype=np.int64)
    p = {**SPATIAL_PARAMS, "iterations": 1000, "verbose": False}

    rows = []
    for k in sizes:
        sub_ids = set(all_matches[:k].tolist())
        sub_tr = tr_df.loc[tr_df["match_id"].isin(sub_ids)].reset_index(drop=True)
        priors = fit_spatial_priors(sub_tr, "cell")
        oof_mats = _compute_oof_priors(sub_tr, "cell", "match_id", n_splits=5)
        val_mats = _apply_spatial_priors(va_df, priors)

        Xt = build_candidate_table(sub_tr, oof_mats, cfg=cfg)
        yt = (np.tile(np.arange(N_CELLS), len(sub_tr))
              == np.repeat(sub_tr["cell"].to_numpy(np.int64), N_CELLS)).astype(np.float32)
        gt = np.repeat(np.arange(len(sub_tr), dtype=np.int32), N_CELLS)

        Xv = build_candidate_table(va_df, val_mats, cfg=cfg)
        yv = (np.tile(np.arange(N_CELLS), len(va_df))
              == np.repeat(yt_va, N_CELLS)).astype(np.float32)
        gv = np.repeat(np.arange(len(va_df), dtype=np.int32), N_CELLS)

        t0 = time.monotonic()
        m = _fit_single_ranker(Pool(Xt, yt, group_id=gt), Pool(Xv, yv, group_id=gv), p)
        sc = np.asarray(m.predict(Xv), dtype=np.float64).reshape(len(va_df), N_CELLS)
        row = _calc_metrics_row(f"{k} матчей", _softmax_rows(sc), yt_va, classes, time.monotonic() - t0)
        row["n_matches"] = int(k)
        row["n_snapshots"] = int(len(sub_tr))
        rows.append(row)

    sdf = pd.DataFrame(rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax1.plot(sdf["n_matches"], sdf["top1"], marker="o", lw=2.2, label="Top-1")
    ax1.plot(sdf["n_matches"], sdf["top3"], marker="s", lw=2.2, label="Top-3")
    ax1.plot(sdf["n_matches"], sdf["ndcg5"], marker="^", lw=2.2, label="NDCG@5")
    for _, r in sdf.iterrows():
        ax1.annotate(f"{r['top1']:.3f}", (r["n_matches"], r["top1"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax1.set_xlabel("Число матчей в обучении")
    ax1.set_ylabel("Метрика качества")
    ax1.set_title("Рост точности с увеличением датасета")
    ax1.legend()

    ax2.plot(sdf["n_matches"], sdf["nll"], marker="o", lw=2.2, color="#d62728", label="NLL")
    for _, r in sdf.iterrows():
        ax2.annotate(f"{r['nll']:.3f}", (r["n_matches"], r["nll"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax2.set_xlabel("Число матчей в обучении")
    ax2.set_ylabel("NLL (ниже = лучше)")
    ax2.set_title("Снижение Log-Loss при масштабировании данных")
    ax2.legend()

    fig.suptitle("Learning Curve по объёму данных (Spatial d6, фиксированный test)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return rows


def _plot_error_analysis(ens_proba: np.ndarray, va_df: pd.DataFrame,
                         cfg: WardConfig, out_path: Path) -> None:
    """07: ошибки по времени невидимости (time_unseen) и фазам игры."""
    yt = va_df["cell"].to_numpy(np.int64)
    order = np.argsort(-ens_proba, axis=1)
    pred1 = order[:, 0]
    hit1 = pred1 == yt
    hit3 = (order[:, :3] == yt[:, None]).any(axis=1)
    cheb = np.maximum(np.abs(pred1 // GRID - yt // GRID), np.abs(pred1 % GRID - yt % GRID))
    near = cheb <= 1

    lx = va_df["last_x"].to_numpy(np.float64)
    ly = va_df["last_y"].to_numpy(np.float64)
    known = (lx != -1.0) & (ly != -1.0)
    lp_hit = np.zeros(len(va_df), dtype=bool)
    lp_hit[known] = xy_to_cell(lx[known], ly[known], cfg) == yt[known]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    bins = [0, 5, 15, 30, 60, 120, 601]
    labels = ["0–5 с", "5–15 с", "15–30 с", "30–60 с", "60–120 с", "120+ с"]
    tu = va_df["time_unseen"].to_numpy()
    t1_b, t3_b, near_b, cnt_b = [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (tu >= lo) & (tu < hi)
        cnt_b.append(int(m.sum()))
        t1_b.append(float(hit1[m].mean()) if m.any() else 0.0)
        t3_b.append(float(hit3[m].mean()) if m.any() else 0.0)
        near_b.append(float(near[m].mean()) if m.any() else 0.0)

    x1 = np.arange(len(labels))
    w = 0.27
    ax1.bar(x1 - w, t1_b, width=w, label="Top-1", color="#2c7bb6")
    ax1.bar(x1, t3_b, width=w, label="Top-3", color="#abd9e9")
    ax1.bar(x1 + w, near_b, width=w, label="Near (≤1)", color="#1a9641")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{l}\n(n={c})" for l, c in zip(labels, cnt_b)])
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Доля верных")
    ax1.set_title("Зависимость качества от времени невидимости")
    ax1.legend()

    ph_names, ph_t1, ph_t3, ph_lp, ph_cnt = [], [], [], [], []
    gt = va_df["game_time"].to_numpy(np.float64)
    for pname, lo, hi in GAME_PHASES:
        m = (gt >= lo) & (gt < hi)
        if not m.any():
            continue
        mk = m & known
        ph_names.append(f"{pname}\n(n={int(m.sum())})")
        ph_t1.append(float(hit1[m].mean()))
        ph_t3.append(float(hit3[m].mean()))
        ph_lp.append(float(lp_hit[mk].mean()) if mk.any() else 0.0)
        ph_cnt.append(int(m.sum()))
    x2 = np.arange(len(ph_names))
    ax2.bar(x2 - w, ph_lp, width=w, label="Baseline last_pos", color="#999999")
    ax2.bar(x2, ph_t1, width=w, label="Model Top-1", color="#2c7bb6")
    ax2.bar(x2 + w, ph_t3, width=w, label="Model Top-3", color="#1a9641")
    for i in range(len(ph_names)):
        ax2.text(i, ph_t1[i] + 0.015, f"{ph_t1[i]:.3f}", ha="center", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ph_names)
    ax2.set_ylim(0.0, 0.85)
    ax2.set_ylabel("Доля верных")
    ax2.set_title("Качество по фазам матча vs Baseline")
    ax2.legend()

    fig.suptitle("Анализ ошибок SpatialWardEnsemble на отложенной выборке",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_sample_heatmaps(ens_proba: np.ndarray, classes: np.ndarray,
                          va_df: pd.DataFrame, out_path: Path) -> None:
    """08: 6 примеров реальных тепловых карт 8×8 (разные time_unseen)."""
    tu = va_df["time_unseen"].to_numpy()
    yt = va_df["cell"].to_numpy(np.int64)
    lc = va_df["last_cell"].to_numpy(np.int64)

    picks: List[int] = []
    for lo, hi in ((0.0, 5.0), (5.0, 30.0), (30.0, 700.0)):
        cand = np.flatnonzero((tu >= lo) & (tu < hi))
        if len(cand) >= 2:
            picks.extend([int(cand[len(cand) // 4]), int(cand[3 * len(cand) // 4])])
        elif len(cand) == 1:
            picks.append(int(cand[0]))
    while len(picks) < 6 and len(picks) < len(va_df):
        picks.append(len(picks))

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.6))
    for ax, idx in zip(axes.ravel(), picks[:6]):
        heat = proba_to_heatmap(ens_proba[idx], classes, sigma=0.7)
        ax.imshow(heat, origin="lower", cmap="YlOrRd", vmin=0.0, vmax=max(float(heat.max()), 1e-4))
        ax.set_xticks(range(GRID))
        ax.set_yticks(range(GRID))
        ax.set_xticks(np.arange(-0.5, GRID, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, GRID, 1), minor=True)
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5, alpha=0.45)
        ax.grid(which="major", visible=False)

        tr, tc = divmod(int(yt[idx]), GRID)
        pr_cell = int(np.argmax(ens_proba[idx]))
        pr, pc = divmod(pr_cell, GRID)
        ax.scatter(tc, tr, marker="*", s=210, color="#00cc44", edgecolors="black", lw=0.9, label="Истина")
        ax.scatter(pc, pr, marker="^", s=95, color="#1f77b4", edgecolors="white", lw=0.8, label="Топ-1")
        if lc[idx] >= 0:
            lr_, lc_ = divmod(int(lc[idx]), GRID)
            ax.scatter(lc_, lr_, marker="o", s=70, color="#ffffff", edgecolors="black", lw=1.0, label="Последняя поз.")

        p_true = float(ens_proba[idx, int(yt[idx])])
        gt_min = float(va_df.iloc[idx]["game_time"]) / 60.0
        ax.set_title(
            f"match={va_df.iloc[idx]['match_id']} | t={gt_min:.1f}м | unseen={tu[idx]:.0f}с\n"
            f"истина c{int(yt[idx])} (p={p_true:.3f}), pred c{pr_cell}",
            fontsize=9.5,
        )
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Примеры предсказанных тепловых карт 8×8 (σ=0.7)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _sample_prediction_rows(ens_proba: np.ndarray, va_df: pd.DataFrame,
                            cfg: WardConfig, seed: int = 2026, count: int = 20) -> List[dict]:
    """20 случайных примеров предсказаний (в духе примера пояснительной записки)."""
    rng = np.random.default_rng(seed)
    n = min(count, len(va_df))
    idx_list = np.sort(rng.choice(len(va_df), size=n, replace=False))
    order = np.argsort(-ens_proba, axis=1)
    _, _, cx, cy = _cell_centers(cfg)
    out = []
    for i in idx_list:
        yt = int(va_df.iloc[i]["cell"])
        pred = int(order[i, 0])
        rank = int(np.flatnonzero(order[i] == yt)[0]) + 1
        cheb = max(abs(pred // GRID - yt // GRID), abs(pred % GRID - yt % GRID))
        dist_u = float(np.hypot(cx[pred] - cx[yt], cy[pred] - cy[yt]))
        gt = float(va_df.iloc[i]["game_time"])
        phase = "early" if gt < 600 else ("mid" if gt < 1500 else "late")
        out.append({
            "match_id": str(va_df.iloc[i]["match_id"]),
            "time_min": round(gt / 60.0, 1),
            "phase": phase,
            "time_unseen": int(round(float(va_df.iloc[i]["time_unseen"]))),
            "true_cell": yt,
            "pred_cell": pred,
            "rank": rank,
            "p_true": round(float(ens_proba[i, yt]), 3),
            "cheb": cheb,
            "dist_u": int(round(dist_u)),
        })
    return out


def _write_summary_md(out_path: Path, comp_rows: List[dict], m3way: dict,
                      shap_top: List[dict], abl_rows: List[dict],
                      scale_rows: List[dict], samples: List[dict]) -> None:
    lines = [
        "# Аналитический отчёт DotaWardPrediction",
        "",
        "Сгенерировано автоматически скриптом `report.py` для пояснительной записки.",
        "",
        "## 1. Сравнение моделей (holdout `seed=2026`)",
        "",
        "| Модель / Baseline | Top-1 | Top-3 | Top-5 | Near (≤1) | MRR | NDCG@5 | NLL | Brier | ECE | Время |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comp_rows:
        lines.append(
            f"| {r['model']} | {r['top1']:.3f} | {r['top3']:.3f} | {r['top5']:.3f} | "
            f"{r['near']:.3f} | {r['mrr']:.3f} | {r['ndcg5']:.3f} | {r['nll']:.3f} | "
            f"{r['brier']:.3f} | {r['ece']:.4f} | {r['time_s']:.1f} с |"
        )
    lines += [
        "",
        "## 2. Строгая 3-частная проверка Train / Val / Untouched Test (70% / 15% / 15%)",
        "",
        f"- Train: **{m3way['n_train']}** снэпшотов | Early-Stop Val: **{m3way['n_val_es']}** | Untouched Test: **{m3way['n_test']}**",
        f"- **Top-1:** {m3way['top1']:.3f} | **Top-3:** {m3way['top3']:.3f} | **Top-5:** {m3way['top5']:.3f} | **Near (≤1):** {m3way['near_miss']:.3f}",
        f"- **MRR:** {m3way['mrr']:.3f} | **NDCG@3:** {m3way['ndcg3']:.3f} | **NDCG@5:** {m3way['ndcg5']:.3f}",
        f"- **NLL:** {m3way['nll']:.3f} | **Brier:** {m3way['brier']:.3f} | **ECE:** {m3way['ece']:.4f}",
        f"- **Средняя ошибка:** {m3way['mean_cheb_err']:.2f} кл. ({m3way.get('mean_dist_units', 0.0):.0f} world units)",
        "",
        "## 3. Топ-15 признаков по CatBoost TreeSHAP",
        "",
        "| Признак | mean(\\|SHAP\\|) |",
        "|---|---:|",
    ]
    for item in shap_top:
        lines.append(f"| `{item['feature']}` | {item['mean_abs_shap']:.4f} |")

    lines += [
        "",
        "## 4. Ablation Study (Spatial d6, 1000 iter)",
        "",
        "| Конфигурация | Top-1 | Top-3 | NLL |",
        "|---|---:|---:|---:|",
    ]
    for r in abl_rows:
        lines.append(f"| {r['model']} | {r['top1']:.3f} | {r['top3']:.3f} | {r['nll']:.3f} |")

    lines += [
        "",
        "## 5. Масштабирование по числу матчей (Learning Curve)",
        "",
        "| Обучающих матчей | Снэпшотов | Top-1 | Top-3 | NDCG@5 | NLL |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in scale_rows:
        lines.append(
            f"| {r['n_matches']} | {r['n_snapshots']} | {r['top1']:.3f} | "
            f"{r['top3']:.3f} | {r['ndcg5']:.3f} | {r['nll']:.3f} |"
        )

    lines += [
        "",
        "## 6. 20 случайных примеров предсказаний на тестовой выборке",
        "",
        "| Match | Время | Фаза | Unseen | Истина | Топ-1 | Ранг | p(истины) | Чебышёв | Дист. |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in samples:
        lines.append(
            f"| {s['match_id']} | {s['time_min']} м | {s['phase']} | {s['time_unseen']} с | "
            f"c{s['true_cell']} | c{s['pred_cell']} | #{s['rank']} | {s['p_true']:.3f} | "
            f"{s['cheb']} | {s['dist_u']} u |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Генератор визуального и аналитического отчёта")
    parser.add_argument("matches", nargs="*", default=["replays/741f/*.json.gz"],
                        help="файлы матчей или glob (по умолчанию replays/741f/*.json.gz)")
    parser.add_argument("--model", default="ward_model.cbm")
    parser.add_argument("--meta", default="ward_model_meta.json")
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = DEFAULT_CONFIG

    ds = load_or_build_dataset(args.matches, cfg, workers=args.workers, verbose=True)
    with open(args.meta, encoding="utf-8") as fh:
        meta = json.load(fh)
    model = load_model(args.model, meta)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    tr_idx, va_idx = next(splitter.split(ds, ds["cell"], groups=ds["match_id"]))
    tr_df = ds.iloc[tr_idx].reset_index(drop=True)
    va_df = ds.iloc[va_idx].reset_index(drop=True)
    yt_tr = tr_df["cell"].to_numpy(np.int64)
    yt_va = va_df["cell"].to_numpy(np.int64)

    priors = fit_spatial_priors(tr_df, "cell")
    oof_mats = _compute_oof_priors(tr_df, "cell", "match_id", n_splits=5)
    val_mats = _apply_spatial_priors(va_df, priors)

    X_tr = build_candidate_table(tr_df, oof_mats, cfg=cfg)
    y_tr = (np.tile(np.arange(N_CELLS), len(tr_df)) == np.repeat(yt_tr, N_CELLS)).astype(np.float32)
    g_tr = np.repeat(np.arange(len(tr_df), dtype=np.int32), N_CELLS)

    X_va = build_candidate_table(va_df, val_mats, cfg=cfg)
    y_va = (np.tile(np.arange(N_CELLS), len(va_df)) == np.repeat(yt_va, N_CELLS)).astype(np.float32)
    g_va = np.repeat(np.arange(len(va_df), dtype=np.int32), N_CELLS)

    ens_proba, classes = predict_proba_matrix(model, va_df, meta=meta, cfg=cfg)

    print("[1/8] График кривых обучения...", flush=True)
    _plot_learning_curves(meta, out_dir / "01_learning_curves.png")

    print("[2/8] Сравнение 10 моделей и бейзлайнов...", flush=True)
    comp_rows, probs_calib = _fit_baselines_and_compare(
        tr_df, va_df, X_tr, X_va, val_mats, model, ens_proba, meta, args.seed, cfg)
    _plot_model_comparison(comp_rows, out_dir / "02_model_comparison.png")

    print("[3/8] Reliability Diagram калибровки...", flush=True)
    _plot_calibration(probs_calib, yt_va, out_dir / "03_calibration_curve.png")

    print("[4/8] Точный CatBoost TreeSHAP...", flush=True)
    shap_top = _plot_shap(model, X_va, va_df, out_dir / "04_shap_analysis.png", n_samples=500)

    print("[5/8] Ablation Study по группам признаков...", flush=True)
    abl_rows = _run_ablation(X_tr, y_tr, g_tr, X_va, y_va, g_va, yt_va,
                             out_dir / "05_ablation_study.png")

    print("[6/8] Learning Curve по объёму данных...", flush=True)
    scale_rows = _run_data_scaling(tr_df, va_df, cfg, args.seed,
                                   out_dir / "06_data_scaling_curve.png")

    print("[7/8] График анализа ошибок (time_unseen + фазы)...", flush=True)
    _plot_error_analysis(ens_proba, va_df, cfg, out_dir / "07_error_analysis.png")

    print("[8/8] Примеры 6 тепловых карт 8×8...", flush=True)
    _plot_sample_heatmaps(ens_proba, classes, va_df, out_dir / "08_sample_heatmaps.png")

    print("[9/9] Строгая 3-way проверка Train/Val/Test (70/15/15)...", flush=True)
    m3way = evaluate_3way_split(
        ds, ensemble=True, params_override={"iterations": 1500}, cfg=cfg)
    samples = _sample_prediction_rows(ens_proba, va_df, cfg, seed=args.seed, count=20)

    _write_summary_md(out_dir / "report_summary.md", comp_rows, m3way,
                      shap_top, abl_rows, scale_rows, samples)
    payload = {
        "comparison": comp_rows,
        "split_3way": m3way,
        "shap_top15": shap_top,
        "ablation": abl_rows,
        "data_scaling": scale_rows,
        "sample_predictions": samples,
    }
    with open(out_dir / "report_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print(f"\nОтчёт сохранён в {out_dir}/ (8 PNG + report_summary.md + report_metrics.json)")
    print(f"3-way Test (n={m3way['n_test']}): Top-1={m3way['top1']:.3f} | Top-3={m3way['top3']:.3f} | "
          f"NDCG@5={m3way['ndcg5']:.3f} | NLL={m3way['nll']:.3f} | ECE={m3way['ece']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
