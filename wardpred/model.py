"""Модели предсказания зоны установки Observer Ward (8x8) + proba → тепловая карта.

Поддерживаются две архитектуры:
  1. `spatial` (по умолчанию) — Spatial Candidate-Scoring на CatBoostRanker с
     `loss_function=QuerySoftMax`: каждый снэпшот разворачивается в 64 пары
     `(снэпшот, клетка c)` с прямой геометрией расстояний до последней/экстраполированной
     позиции вардера, 7-минутных центроидов команд и смертей, landmarks и
     out-of-fold пространственными приорами.
  2. `multiclass` — 64-классовый CatBoostClassifier (`MultiClassOneVsAll` +
     sqrt-балансировка весов с капотом), оставлен для совместимости и A/B-сравнений.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.ndimage import gaussian_filter
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .config import DEFAULT_CONFIG, WardConfig
from .features import FEATURE_COLS, REPLAY_ONLY_FEATURES

GRID = 8
N_CELLS = GRID * GRID

# Границы фаз игры (секунды) для разбивки метрик качества
GAME_PHASES: Tuple[Tuple[str, float, float], ...] = (
    ("early", float("-inf"), 600.0),   # до 10 мин
    ("mid", 600.0, 1500.0),            # 10–25 мин
    ("late", 1500.0, float("inf")),    # 25+ мин
)

# Категориальные признаки для 64-классового классификатора
CAT_FEATURES = ["team", "hero_id", "last_cell", "proj_cell"]

BASE_PARAMS = dict(
    loss_function="MultiClassOneVsAll",
    eval_metric="MultiClassOneVsAll",
    iterations=4000,
    learning_rate=0.04,
    depth=7,
    l2_leaf_reg=5.0,
    min_data_in_leaf=20,
    bootstrap_type="Bayesian",
    bagging_temperature=1.0,
    random_strength=1.0,
    leaf_estimation_iterations=10,
    random_seed=2026,
    thread_count=-1,
    allow_writing_files=False,
    metric_period=100,
)

SPATIAL_PARAMS = dict(
    loss_function="QuerySoftMax",
    iterations=1500,
    learning_rate=0.035,
    depth=6,
    l2_leaf_reg=10.0,
    random_seed=2026,
    thread_count=-1,
    allow_writing_files=False,
    metric_period=200,
)


class TopKAccuracy:
    """Кастомная eval-метрика CatBoost: доля снэпшотов, где истинная клетка в Top-K."""

    def __init__(self, k: int = 3):
        self.k = k

    def is_max_optimal(self) -> bool:
        return True

    def get_final_error(self, error: float, weight: float) -> float:
        return error / (weight + 1e-12)

    def evaluate(self, approxes, target, weight):
        scores = np.vstack(list(approxes)).T            # (n_objects, n_classes)
        k = min(self.k, scores.shape[1])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        t = np.asarray(target).ravel()
        hits = (top == t[:, None]).any(axis=1).astype(np.float64)
        w = np.ones(len(t)) if weight is None else np.asarray(weight, dtype=np.float64)
        return float(np.dot(hits, w)), float(w.sum())


def build_class_weights(y: np.ndarray, n_cells: int = N_CELLS,
                        cap: float = 25.0) -> Tuple[Dict[int, float], np.ndarray]:
    """sqrt-балансировка весов клеток с капотом + нормировка на среднее 1."""
    counts = np.bincount(y, minlength=n_cells)
    present = np.nonzero(counts)[0]
    total = counts[present].sum()
    weights = np.sqrt(total / (len(present) * counts[present]))
    weights = np.minimum(weights, cap)
    weights = weights / weights.mean()
    return {int(cell): float(w) for cell, w in zip(present, weights)}, present


# --- Spatial Candidate-Scoring (QuerySoftMax по 64 клеткам) ----------------------
def _cell_centers(cfg: WardConfig = DEFAULT_CONFIG):
    rows = np.arange(N_CELLS) // GRID
    cols = np.arange(N_CELLS) % GRID
    w = (cfg.map_max_x - cfg.map_min_x) / GRID
    h = (cfg.map_max_y - cfg.map_min_y) / GRID
    cx = cfg.map_min_x + (cols + 0.5) * w
    cy = cfg.map_min_y + (rows + 0.5) * h
    return rows.astype(np.int16), cols.astype(np.int16), cx.astype(np.float32), cy.astype(np.float32)


def fit_spatial_priors(train_df: pd.DataFrame, target_col: str = "cell",
                       alpha: float = 12.0, trans_alpha: float = 20.0) -> dict:
    """Сглаженные априорные вероятности клеток строго по train-части (без утечек)."""
    y = train_df[target_col].to_numpy(np.int64)
    team = train_df["team"].to_numpy(np.int64)
    gt = train_df["game_time"].to_numpy(np.float64)
    phase = np.where(gt < 600.0, 0, np.where(gt < 1500.0, 1, 2))
    lc = train_df["last_cell"].to_numpy(np.int64) if "last_cell" in train_df.columns \
        else np.full(len(train_df), -1, dtype=np.int64)

    cnt_all = np.bincount(y, minlength=N_CELLS).astype(np.float64)
    p_all = (cnt_all + alpha / N_CELLS) / (cnt_all.sum() + alpha)

    p_team = np.zeros((2, N_CELLS), dtype=np.float64)
    for t in (0, 1):
        c = np.bincount(y[team == t], minlength=N_CELLS).astype(np.float64)
        p_team[t] = (c + alpha * p_all) / (c.sum() + alpha)

    p_tp = np.zeros((2, 3, N_CELLS), dtype=np.float64)
    for t in (0, 1):
        for ph in (0, 1, 2):
            c = np.bincount(y[(team == t) & (phase == ph)], minlength=N_CELLS).astype(np.float64)
            p_tp[t, ph] = (c + alpha * p_team[t]) / (c.sum() + alpha)

    p_trans = np.zeros((2, N_CELLS + 1, N_CELLS), dtype=np.float64)
    for t in (0, 1):
        for lcell in range(N_CELLS + 1):
            mask = (team == t) & ((lc == -1) if lcell == N_CELLS else (lc == lcell))
            c = np.bincount(y[mask], minlength=N_CELLS).astype(np.float64)
            p_trans[t, lcell] = (c + trans_alpha * p_team[t]) / (c.sum() + trans_alpha)

    return {
        "p_all": p_all.tolist(),
        "p_team": p_team.tolist(),
        "p_tp": p_tp.tolist(),
        "p_trans": p_trans.tolist(),
    }


def _apply_spatial_priors(df: pd.DataFrame, priors: dict):
    """Вернуть 4 матрицы (n, 64): prior_all, prior_team, prior_tp, prior_trans."""
    p_all = np.asarray(priors["p_all"], dtype=np.float64)
    p_team = np.asarray(priors["p_team"], dtype=np.float64)
    p_tp = np.asarray(priors["p_tp"], dtype=np.float64)
    p_trans = np.asarray(priors["p_trans"], dtype=np.float64)

    n = len(df)
    team = np.clip(df["team"].to_numpy(np.int64), 0, 1)
    gt = df["game_time"].to_numpy(np.float64)
    phase = np.where(gt < 600.0, 0, np.where(gt < 1500.0, 1, 2))
    lcell = df["last_cell"].to_numpy(np.int64) if "last_cell" in df.columns \
        else np.full(n, -1, dtype=np.int64)
    lc_idx = np.where((lcell < 0) | (lcell >= N_CELLS), N_CELLS, lcell)
    return (
        np.broadcast_to(p_all[None, :], (n, N_CELLS)).copy(),
        p_team[team],
        p_tp[team, phase],
        p_trans[team, lc_idx],
    )


def _compute_oof_priors(train_df: pd.DataFrame, target_col: str = "cell",
                        group_col: str = "match_id", n_splits: int = 5):
    """Out-of-fold приоры внутри train по match_id — исключает утечку target-encoding."""
    n = len(train_df)
    n_groups = int(train_df[group_col].nunique()) if group_col in train_df.columns else 0
    if n_groups < 2:
        return _apply_spatial_priors(train_df, fit_spatial_priors(train_df, target_col))

    k = min(n_splits, n_groups)
    pa = np.zeros((n, N_CELLS), dtype=np.float64)
    pt = np.zeros((n, N_CELLS), dtype=np.float64)
    ptp = np.zeros((n, N_CELLS), dtype=np.float64)
    ptr = np.zeros((n, N_CELLS), dtype=np.float64)
    gkf = GroupKFold(n_splits=k)
    for ti, vi in gkf.split(train_df, train_df[target_col], groups=train_df[group_col]):
        pr = fit_spatial_priors(train_df.iloc[ti], target_col)
        a, t, tp, tr = _apply_spatial_priors(train_df.iloc[vi], pr)
        pa[vi], pt[vi], ptp[vi], ptr[vi] = a, t, tp, tr
    return pa, pt, ptp, ptr


def _dist_to_point(df: pd.DataFrame, xcol: str, ycol: str,
                   cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    n = len(df)
    if xcol not in df.columns or ycol not in df.columns:
        return np.full(n * N_CELLS, -1.0, dtype=np.float32)
    px = df[xcol].to_numpy(np.float32)[:, None]
    py = df[ycol].to_numpy(np.float32)[:, None]
    ok = (px != -1.0) & (py != -1.0)
    return np.where(ok, np.hypot(cx[None, :] - px, cy[None, :] - py), -1.0).ravel().astype(np.float32)


def _col_or_default(df: pd.DataFrame, col: str, default: float, dtype=np.float32) -> np.ndarray:
    if col in df.columns:
        return df[col].to_numpy(dtype)
    return np.full(len(df), default, dtype=dtype)


def build_candidate_table(df: pd.DataFrame, prior_mats,
                          live_only: bool = False,
                          cfg: WardConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Развернуть N снэпшотов в N*64 пар (snapshot, cell) с 7-минутной геометрией."""
    p_all, p_team, p_tp, p_trans = prior_mats
    n = len(df)
    c_row, c_col, cx, cy = _cell_centers(cfg)

    rosh = np.minimum(
        np.hypot(cx - cfg.landmarks["roshan_a"][0], cy - cfg.landmarks["roshan_a"][1]),
        np.hypot(cx - cfg.landmarks["roshan_b"][0], cy - cfg.landmarks["roshan_b"][1]),
    )
    torm = np.minimum(
        np.hypot(cx - cfg.landmarks["tormentor_a"][0], cy - cfg.landmarks["tormentor_a"][1]),
        np.hypot(cx - cfg.landmarks["tormentor_b"][0], cy - cfg.landmarks["tormentor_b"][1]),
    )

    lx = _col_or_default(df, "last_x", -1.0)[:, None]
    ly = _col_or_default(df, "last_y", -1.0)[:, None]
    known = (lx != -1.0) & (ly != -1.0)
    lrow = _col_or_default(df, "last_row", -1, np.int16)[:, None]
    lcol = _col_or_default(df, "last_col", -1, np.int16)[:, None]

    px = _col_or_default(df, "proj_x", -1.0)[:, None]
    py = _col_or_default(df, "proj_y", -1.0)[:, None]
    px = np.where((px != -1.0) & (py != -1.0), px, lx)
    py = np.where((px != -1.0) & (py != -1.0), py, ly)
    p_cell = _col_or_default(df, "proj_cell", -1, np.int16)[:, None]

    vx = _col_or_default(df, "vx_15s", -1.0)[:, None]
    vy = _col_or_default(df, "vy_15s", -1.0)[:, None]
    v_known = (vx != -1.0) & (vy != -1.0) & known
    tu = _col_or_default(df, "time_unseen", cfg.max_time_unseen)[:, None]

    dx = cx[None, :] - lx
    dy = cy[None, :] - ly
    dist_last = np.where(known, np.hypot(dx, dy), -1.0)
    dist_proj = np.where(known, np.hypot(cx[None, :] - px, cy[None, :] - py), -1.0)

    v_norm = np.hypot(vx, vy)
    d_norm = np.hypot(dx, dy)
    cos_vel = np.where(
        v_known & (v_norm > 10.0) & (d_norm > 1.0),
        (vx * dx + vy * dy) / (np.maximum(v_norm, 1.0) * np.maximum(d_norm, 1.0)),
        0.0,
    )

    drow = np.where(known, c_row[None, :] - lrow, -99)
    dcol = np.where(known, c_col[None, :] - lcol, -99)
    cheb = np.where(known, np.maximum(np.abs(drow), np.abs(dcol)), -1)
    manh = np.where(known, np.abs(drow) + np.abs(dcol), -1)
    is_last = (c_row[None, :] == lrow) & (c_col[None, :] == lcol) & known
    is_proj = (np.arange(N_CELLS, dtype=np.int16)[None, :] == p_cell) & known
    reach_ratio = np.where(known, dist_last / (350.0 * np.maximum(tu, 1.0) + 600.0), -1.0)

    team_arr = _col_or_default(df, "team", 0, np.int8)
    sign = np.where(team_arr == 0, 1.0, -1.0)[:, None]
    fwd_dx = np.where(known, dx * sign, 0.0)
    fwd_dy = np.where(known, dy * sign, 0.0)

    def rep(col: str, default: float = -1.0, dtype=np.float32) -> np.ndarray:
        return np.repeat(_col_or_default(df, col, default, dtype), N_CELLS)

    data = {
        "cell_id": np.tile(np.arange(N_CELLS, dtype=np.int16), n),
        "cell_row": np.tile(c_row, n),
        "cell_col": np.tile(c_col, n),
        "cell_x": np.tile(cx, n),
        "cell_y": np.tile(cy, n),
        "cell_dist_roshan": np.tile(rosh, n),
        "cell_dist_tormentor": np.tile(torm, n),
        "dist_last": dist_last.ravel().astype(np.float32),
        "dist_proj": dist_proj.ravel().astype(np.float32),
        "fwd_dx": fwd_dx.ravel().astype(np.float32),
        "fwd_dy": fwd_dy.ravel().astype(np.float32),
        "cheb_last": cheb.ravel().astype(np.int16),
        "manh_last": manh.ravel().astype(np.int16),
        "is_last_cell": is_last.ravel().astype(np.int8),
        "is_proj_cell": is_proj.ravel().astype(np.int8),
        "cos_vel": cos_vel.ravel().astype(np.float32),
        "reach_ratio": reach_ratio.ravel().astype(np.float32),
        "dist_warder_7m": _dist_to_point(df, "warder_mean_x_7m", "warder_mean_y_7m", cx, cy),
        "dist_our_team": _dist_to_point(df, "our_team_cx", "our_team_cy", cx, cy),
        "dist_our_team_7m": _dist_to_point(df, "our_team_cx_7m", "our_team_cy_7m", cx, cy),
        "dist_enemy_team_7m": _dist_to_point(df, "enemy_team_cx_7m", "enemy_team_cy_7m", cx, cy),
        "dist_deaths_7m": _dist_to_point(df, "deaths_7m_cx", "deaths_7m_cy", cx, cy),
        "dist_last_death": _dist_to_point(df, "last_death_x", "last_death_y", cx, cy),
        "dist_last_tower_kill": _dist_to_point(df, "last_tower_kill_x", "last_tower_kill_y", cx, cy),
        "prior_all": p_all.ravel().astype(np.float32),
        "prior_team": p_team.ravel().astype(np.float32),
        "prior_tp": p_tp.ravel().astype(np.float32),
        "log_prior_tp": np.log(p_tp.ravel() + 1e-6).astype(np.float32),
        "prior_trans": p_trans.ravel().astype(np.float32),
        "log_prior_trans": np.log(p_trans.ravel() + 1e-6).astype(np.float32),
        "time_unseen": rep("time_unseen", cfg.max_time_unseen),
        "game_time": rep("game_time", 0.0),
        "is_night": rep("is_night", 0, np.int8),
        "team": np.repeat(team_arr, N_CELLS),
        "warder_vis_ratio_7m": rep("warder_vis_ratio_7m", 0.0),
        "networth_advantage": rep("networth_advantage", 0.0),
        "xp_advantage": rep("xp_advantage", 0.0),
        "ally_t1_alive": rep("ally_t1_alive", 3, np.int8),
        "enemy_t1_alive": rep("enemy_t1_alive", 3, np.int8),
        "ally_towers_alive": rep("ally_towers_alive", 11, np.int8),
        "enemy_towers_alive": rep("enemy_towers_alive", 11, np.int8),
        "deaths_7m_global": rep("deaths_7m_global", 0.0),
        "local_deaths_7m": rep("local_deaths_7m", 0.0),
        "time_since_last_death": rep("time_since_last_death", -1.0),
        "time_since_tower_kill": rep("time_since_tower_kill", -1.0),
    }
    if not live_only:
        data["obs_bought_60s"] = rep("obs_bought_60s", 0.0)
        data["obs_bought_120s"] = rep("obs_bought_120s", 0.0)
        data["time_since_obs_buy"] = rep("time_since_obs_buy", -1.0)
    return pd.DataFrame(data)


def _softmax_rows(scores_2d: np.ndarray) -> np.ndarray:
    s = scores_2d - scores_2d.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def _train_spatial(df: pd.DataFrame, target_col: str, group_col: str,
                   val_fraction: float, seed: int, live_only: bool,
                   params_override: Optional[dict], cfg: WardConfig):
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, df[target_col], groups=df[group_col]))
    tr_df = df.iloc[train_idx].reset_index(drop=True)
    va_df = df.iloc[val_idx].reset_index(drop=True)

    priors = fit_spatial_priors(tr_df, target_col)
    oof_mats = _compute_oof_priors(tr_df, target_col, group_col, n_splits=5)
    val_mats = _apply_spatial_priors(va_df, priors)

    X_tr = build_candidate_table(tr_df, oof_mats, live_only=live_only, cfg=cfg)
    y_tr = (np.tile(np.arange(N_CELLS), len(tr_df))
            == np.repeat(tr_df[target_col].to_numpy(np.int64), N_CELLS)).astype(np.float32)
    g_tr = np.repeat(np.arange(len(tr_df), dtype=np.int32), N_CELLS)

    X_va = build_candidate_table(va_df, val_mats, live_only=live_only, cfg=cfg)
    y_va = (np.tile(np.arange(N_CELLS), len(va_df))
            == np.repeat(va_df[target_col].to_numpy(np.int64), N_CELLS)).astype(np.float32)
    g_va = np.repeat(np.arange(len(va_df), dtype=np.int32), N_CELLS)

    params = {**SPATIAL_PARAMS}
    if params_override:
        params.update(params_override)
    early_stopping = params.pop("early_stopping_rounds", 150)

    train_pool = Pool(X_tr, y_tr, group_id=g_tr)
    val_pool = Pool(X_va, y_va, group_id=g_va)

    model = CatBoostRanker(**params)
    fit_kwargs = dict(eval_set=val_pool, verbose=params.get("metric_period", 200))
    if early_stopping is not None:
        fit_kwargs["early_stopping_rounds"] = early_stopping
    model.fit(train_pool, **fit_kwargs)

    excluded = set(REPLAY_ONLY_FEATURES) if live_only else set()
    feature_cols = [c for c in FEATURE_COLS if c in df.columns and c not in excluded]
    meta = {
        "model_type": "spatial",
        "feature_cols": feature_cols,
        "candidate_cols": list(X_tr.columns),
        "cat_cols": [],
        "live_only": live_only,
        "present_cells": list(range(N_CELLS)),
        "best_iteration": int(model.get_best_iteration()),
        "priors": priors,
    }
    return model, meta


def train_ward_classifier(df: pd.DataFrame,
                          target_col: str = "cell",
                          group_col: str = "match_id",
                          val_fraction: float = 0.2,
                          seed: int = 2026,
                          live_only: bool = False,
                          model_type: str = "spatial",
                          params_override: Optional[dict] = None,
                          cfg: WardConfig = DEFAULT_CONFIG):
    """Сплит ПО МАТЧАМ (не по строкам!) + обучение spatial или multiclass модели.

    При live_only=True исключаются replay-only признаки (покупки вардов врага),
    чтобы модель была переносима на live-данные.
    """
    if model_type == "spatial":
        return _train_spatial(df, target_col, group_col, val_fraction, seed,
                              live_only, params_override, cfg)

    excluded = set(REPLAY_ONLY_FEATURES) if live_only else set()
    feature_cols = [c for c in FEATURE_COLS if c in df.columns and c not in excluded]
    cat_cols = [c for c in CAT_FEATURES if c in feature_cols]
    X = df[feature_cols]
    y = df[target_col].astype(int)

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(X, y, groups=df[group_col]))
    y_train = y.iloc[train_idx]

    weights, present = build_class_weights(y_train.to_numpy())
    params = {**BASE_PARAMS, "class_weights": weights}
    if params_override:
        params.update(params_override)

    # классы, отсутствующие в train, из val убираем (CatBoost иначе упадёт)
    y_val = y.iloc[val_idx]
    unseen = ~y_val.isin(present)
    if unseen.any():
        import warnings
        warnings.warn(f"В val {int(unseen.sum())} снэпшотов с классами, "
                      f"которых нет в train — исключены из валидации")
        val_idx = val_idx[~unseen.to_numpy()]

    train_pool = Pool(X.iloc[train_idx], y_train, cat_features=cat_cols,
                      feature_names=feature_cols)
    val_pool = Pool(X.iloc[val_idx], y.iloc[val_idx], cat_features=cat_cols,
                    feature_names=feature_cols)

    early_stopping = params.pop("early_stopping_rounds", 200)
    model = CatBoostClassifier(**params)
    fit_kwargs = dict(eval_set=val_pool, verbose=params.get("metric_period", 100))
    if early_stopping is not None:
        fit_kwargs["early_stopping_rounds"] = early_stopping
    model.fit(train_pool, **fit_kwargs)

    meta = {
        "model_type": "multiclass",
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "live_only": live_only,
        "present_cells": present.tolist(),
        "best_iteration": int(model.get_best_iteration()),
    }
    return model, meta


def _subset_metrics(top_labels: np.ndarray, yt: np.ndarray,
                    freq_order: np.ndarray, ks: Tuple[int, ...],
                    k_max: int, lx: np.ndarray, ly: np.ndarray,
                    cfg: WardConfig) -> Dict[str, float]:
    """Метрики модели и baselines на заданном подмножестве валидации."""
    from .features import xy_to_cell

    m: Dict[str, float] = {"n_val": int(len(yt))}
    for k in ks:
        if k > k_max:
            continue
        m[f"top{k}"] = float((top_labels[:, :k] == yt[:, None]).any(axis=1).mean())
        m[f"uniform_top{k}"] = k / N_CELLS
        m[f"frequency_top{k}"] = float(np.isin(yt, freq_order[:k]).mean())

    pred1 = top_labels[:, 0]
    cheb = np.maximum(np.abs(pred1 // GRID - yt // GRID), np.abs(pred1 % GRID - yt % GRID))
    m["near_miss"] = float((cheb <= 1).mean())

    known = (lx != -1.0) & (ly != -1.0)
    if known.any():
        pred_cell = xy_to_cell(lx[known], ly[known], cfg)
        m["last_position_top1"] = float((pred_cell == yt[known]).mean())
        m["last_position_coverage"] = float(known.mean())
    return m


def evaluate_quality(model, df: pd.DataFrame,
                     target_col: str = "cell", group_col: str = "match_id",
                     val_fraction: float = 0.2, seed: int = 2026,
                     ks: Tuple[int, ...] = (1, 3, 5),
                     cfg: Optional[WardConfig] = None,
                     meta: Optional[dict] = None) -> dict:
    """Top-K accuracy, near-miss (Chebyshev <= 1) и baselines на отложенных матчах."""
    if cfg is None:
        cfg = DEFAULT_CONFIG

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, df[target_col], groups=df[group_col]))
    tr_df = df.iloc[train_idx].reset_index(drop=True)
    y_train = tr_df[target_col].astype(int)

    is_spatial = isinstance(model, CatBoostRanker) or (meta and meta.get("model_type") == "spatial")
    if is_spatial:
        val_rows = df.iloc[val_idx].reset_index(drop=True)
        if len(val_rows) == 0:
            return {"n_val": 0}
        priors = (meta or {}).get("priors") or fit_spatial_priors(tr_df, target_col)
        live_only = bool((meta or {}).get("live_only", False))
        X_va = build_candidate_table(val_rows, _apply_spatial_priors(val_rows, priors),
                                     live_only=live_only, cfg=cfg)
        cand_cols = (meta or {}).get("candidate_cols")
        if cand_cols:
            X_va = X_va[cand_cols]
        scores = np.asarray(model.predict(X_va), dtype=np.float64).reshape(len(val_rows), N_CELLS)
        proba = _softmax_rows(scores)
        classes = np.arange(N_CELLS, dtype=np.int64)
        yt = val_rows[target_col].astype(int).to_numpy()
    else:
        model_features = getattr(model, "feature_names_", None)
        if model_features:
            feature_cols = list(model_features)
        else:
            feature_cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[feature_cols]
        y = df[target_col].astype(int)

        classes = np.asarray(model.classes_)
        y_val = y.iloc[val_idx]
        seen = y_val.isin(classes).to_numpy()
        val_rows = df.iloc[val_idx][seen]
        X_val = X.iloc[val_idx][seen]
        y_val = y_val[seen]
        if len(y_val) == 0:
            return {"n_val": 0}
        proba = model.predict_proba(X_val)
        yt = y_val.to_numpy()

    k_max = min(max(ks), proba.shape[1])
    top = np.argpartition(-proba, k_max - 1, axis=1)[:, :k_max]
    top_scores = np.take_along_axis(proba, top, axis=1)
    order = np.argsort(-top_scores, axis=1)
    top = np.take_along_axis(top, order, axis=1)
    top_labels = classes[top]

    counts = np.bincount(y_train.to_numpy(), minlength=N_CELLS)
    freq_order = np.argsort(-counts)

    lx = val_rows["last_x"].to_numpy(np.float64)
    ly = val_rows["last_y"].to_numpy(np.float64)
    metrics: Dict[str, object] = _subset_metrics(
        top_labels, yt, freq_order, ks, k_max, lx, ly, cfg)

    # NLL по истинному классу (калибровка вероятностей)
    class_to_pos = {int(c): i for i, c in enumerate(classes)}
    pos_idx = np.array([class_to_pos[int(c)] for c in yt])
    p_true = np.clip(proba[np.arange(len(yt)), pos_idx], 1e-9, 1.0)
    metrics["nll"] = float(-np.log(p_true).mean())

    if "game_time" in val_rows.columns:
        gt = val_rows["game_time"].to_numpy(np.float64)
        by_phase: Dict[str, dict] = {}
        for phase_name, lo, hi in GAME_PHASES:
            mask = (gt >= lo) & (gt < hi)
            if mask.any():
                by_phase[phase_name] = _subset_metrics(
                    top_labels[mask], yt[mask], freq_order, ks, k_max,
                    lx[mask], ly[mask], cfg)
        if by_phase:
            metrics["by_phase"] = by_phase

    return metrics


def proba_to_heatmap(proba: np.ndarray, classes: np.ndarray,
                     sigma: float = 0.7) -> np.ndarray:
    """Вектор вероятностей → карта 8x8 с Gaussian blur (нормирована к сумме 1)."""
    grid = np.zeros((GRID, GRID), dtype=np.float64)
    for cell, p in zip(classes, proba):
        row, col = divmod(int(cell), GRID)
        grid[row, col] = p
    heat = gaussian_filter(grid, sigma=sigma, mode="constant", cval=0.0)
    total = heat.sum()
    return heat / total if total > 0 else heat


def predict_heatmap(model, X: pd.DataFrame,
                    sigma: float = 0.7,
                    meta: Optional[dict] = None,
                    cfg: WardConfig = DEFAULT_CONFIG) -> np.ndarray:
    """X — один снэпшот (DataFrame 1×n_features) → сглаженная карта 8x8."""
    if isinstance(model, CatBoostRanker) or (meta and meta.get("model_type") == "spatial"):
        if not meta or "priors" not in meta:
            raise ValueError("Для spatial-модели требуется meta с ключом 'priors'")
        live_only = bool(meta.get("live_only", False))
        X_cand = build_candidate_table(X.reset_index(drop=True),
                                       _apply_spatial_priors(X.reset_index(drop=True), meta["priors"]),
                                       live_only=live_only, cfg=cfg)
        cand_cols = meta.get("candidate_cols")
        if cand_cols:
            X_cand = X_cand[cand_cols]
        scores = np.asarray(model.predict(X_cand), dtype=np.float64).reshape(1, N_CELLS)
        proba = _softmax_rows(scores)[0]
        return proba_to_heatmap(proba, np.arange(N_CELLS, dtype=np.int64), sigma)

    proba = model.predict_proba(X)
    return proba_to_heatmap(proba[0], np.asarray(model.classes_), sigma)


def load_model(model_path: str, meta: Optional[dict] = None):
    """Загрузить CatBoostRanker (spatial) или CatBoostClassifier (multiclass) по meta."""
    if meta and meta.get("model_type") == "spatial":
        model = CatBoostRanker()
    else:
        model = CatBoostClassifier()
    model.load_model(model_path)
    return model


def save_meta(path: str, meta: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
