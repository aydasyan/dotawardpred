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
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.ndimage import gaussian_filter
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .config import DEFAULT_CONFIG, WardConfig
from .features import FEATURE_COLS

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
    leaf_estimation_method="Newton",
    leaf_estimation_iterations=2,
    border_count=128,
    rsm=0.5,
    iterations=2000,
    learning_rate=0.06,
    depth=6,
    l2_leaf_reg=10.0,
    early_stopping_rounds=100,
    random_seed=2026,
    thread_count=-1,
    allow_writing_files=False,
    metric_period=100,
)

# Разнообразные конфигурации глубин/регуляризации для SpatialWardEnsemble
ENSEMBLE_CONFIGS: Tuple[dict, ...] = (
    dict(depth=6, l2_leaf_reg=10.0, learning_rate=0.06, random_strength=1.0),
    dict(depth=5, l2_leaf_reg=15.0, learning_rate=0.07, random_strength=1.5),
    dict(depth=7, l2_leaf_reg=20.0, learning_rate=0.06, random_strength=1.5),
)


def _ensemble_member_paths(model_path: str, count: int) -> List[Path]:
    p = Path(model_path)
    return [p.with_name(f"{p.stem}_{i}{p.suffix}") for i in range(count)]


class SpatialWardEnsemble:
    """Ансамбль нескольких CatBoostRanker (разные глубины/регуляризация) с усреднением логитов."""

    def __init__(self, models: List[CatBoostRanker]):
        self.models = models

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = [np.asarray(m.predict(X), dtype=np.float64) for m in self.models]
        return np.mean(preds, axis=0)

    def get_best_iteration(self) -> int:
        return int(round(np.mean([m.get_best_iteration() for m in self.models])))

    def get_feature_importance(self) -> np.ndarray:
        """Средняя важность признаков (PredictionValuesChange) по всем членам ансамбля."""
        imps = [np.asarray(m.get_feature_importance(type="PredictionValuesChange"),
                           dtype=np.float64) for m in self.models]
        return np.mean(imps, axis=0)

    def get_evals_result(self) -> List[dict]:
        """Истории обучения/валидации по всем моделям ансамбля."""
        return [m.get_evals_result() for m in self.models]

    def save_model(self, path: str) -> List[str]:
        member_paths = _ensemble_member_paths(path, len(self.models))
        for m, mp in zip(self.models, member_paths):
            m.save_model(str(mp))
        return [mp.name for mp in member_paths]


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


def _dynamic_cell_tower_dists(df: pd.DataFrame, cx: np.ndarray, cy: np.ndarray,
                              cfg: WardConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Динамическое расстояние от каждой из 64 клеток до ближайшей ЖИВОЙ башни на момент T.

    Вычисляется векторно по битовой маске ``alive_towers_mask`` (порядок башен из cfg).
    Возвращает кортеж плоских float32 массивов длиной ``n * 64``: (ally, enemy).
    """
    n = len(df)
    towers = list(cfg.tower_positions.values())
    if not towers:
        neg = np.full(n * N_CELLS, -1.0, dtype=np.float32)
        return neg, neg.copy()

    # Предвычисленная матрица расстояний (n_towers, 64)
    t_xy = np.array([(x, y) for x, y, _ in towers], dtype=np.float32)
    t_team = np.array([tm for _, _, tm in towers], dtype=np.int8)
    dist_mat = np.hypot(cx[None, :] - t_xy[:, 0:1], cy[None, :] - t_xy[:, 1:2])  # (T, 64)

    default_mask = (1 << min(len(towers), 31)) - 1
    masks = _col_or_default(df, "alive_towers_mask", default_mask, np.int32)
    support_team = _col_or_default(df, "team", 0, np.int8)

    best_ally = np.full((n, N_CELLS), np.inf, dtype=np.float32)
    best_enemy = np.full((n, N_CELLS), np.inf, dtype=np.float32)
    for i in range(min(len(towers), 31)):
        alive = ((masks >> i) & 1).astype(bool)
        if not alive.any():
            continue
        is_ally = alive & (t_team[i] == support_team)
        is_enemy = alive & (t_team[i] != support_team) & (t_team[i] >= 0)
        d = dist_mat[i]
        if is_ally.any():
            best_ally[is_ally] = np.minimum(best_ally[is_ally], d)
        if is_enemy.any():
            best_enemy[is_enemy] = np.minimum(best_enemy[is_enemy], d)

    ally_out = np.where(np.isfinite(best_ally), best_ally, -1.0).ravel().astype(np.float32)
    enemy_out = np.where(np.isfinite(best_enemy), best_enemy, -1.0).ravel().astype(np.float32)
    return ally_out, enemy_out


def _unpack_mask_features(df: pd.DataFrame, col: str) -> Tuple[np.ndarray, np.ndarray]:
    """Распаковать 64-битную маску клеток в (has_cell, count_3x3) длиной n*64."""
    n = len(df)
    if col not in df.columns:
        zeros = np.zeros(n * N_CELLS, dtype=np.int8)
        return zeros, zeros.copy()
    masks = np.ascontiguousarray(df[col].to_numpy(dtype=np.int64)).view(np.uint64)
    bits = np.arange(N_CELLS, dtype=np.uint64)[None, :]
    has = ((masks[:, None] >> bits) & np.uint64(1)).astype(np.int8)  # (n, 64)
    grid = has.reshape(n, GRID, GRID)
    padded = np.pad(grid, ((0, 0), (1, 1), (1, 1)), mode="constant")
    adj = np.zeros((n, GRID, GRID), dtype=np.int8)
    for dr in range(3):
        for dc in range(3):
            adj += padded[:, dr:dr + GRID, dc:dc + GRID]
    return has.ravel(), adj.ravel()


def build_candidate_table(df: pd.DataFrame, prior_mats,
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
    has_gates = ("gate_a" in cfg.landmarks) and ("gate_b" in cfg.landmarks)
    if has_gates:
        ga_x, ga_y = cfg.landmarks["gate_a"]
        gb_x, gb_y = cfg.landmarks["gate_b"]
        c_dist_ga = np.hypot(cx - ga_x, cy - ga_y)
        c_dist_gb = np.hypot(cx - gb_x, cy - gb_y)
        gate_c = np.minimum(c_dist_ga, c_dist_gb)
    else:
        gate_c = np.full(N_CELLS, -1.0, dtype=np.float32)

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

    # Эффективное расстояние с учётом телепорта через Twin Gate (штраф 3с ≈ 1000 u)
    if has_gates:
        l_dist_ga = np.hypot(lx - ga_x, ly - ga_y)
        l_dist_gb = np.hypot(lx - gb_x, ly - gb_y)
        via_gate = np.minimum(l_dist_ga + c_dist_gb[None, :],
                              l_dist_gb + c_dist_ga[None, :]) + 1000.0
        eff_dist_last = np.where(known, np.minimum(dist_last, via_gate), -1.0)
    else:
        eff_dist_last = dist_last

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
    eff_reach_ratio = np.where(known, eff_dist_last / (350.0 * np.maximum(tu, 1.0) + 600.0), -1.0)

    team_arr = _col_or_default(df, "team", 0, np.int8)
    sign = np.where(team_arr == 0, 1.0, -1.0)[:, None]
    fwd_dx = np.where(known, dx * sign, 0.0)
    fwd_dy = np.where(known, dy * sign, 0.0)

    # Геометрия карты для каждой клетки: река (x + y = 0), своя/чужая половина, центр
    river_dist = (np.abs(cx + cy) / np.sqrt(2.0)).astype(np.float32)
    center_dist = np.hypot(cx, cy).astype(np.float32)
    cell_side = ((cx + cy)[None, :] * sign).ravel().astype(np.float32)

    # Динамические расстояния от клетки c до ближайших живых башен на момент T
    cell_ally_tw, cell_enemy_tw = _dynamic_cell_tower_dists(df, cx, cy, cfg)
    tw_ok = (cell_ally_tw >= 0.0) & (cell_enemy_tw >= 0.0)
    cell_frontline = np.where(tw_ok, cell_ally_tw - cell_enemy_tw, 0.0).astype(np.float32)

    # 64-битные пространственные маски наших активных вардов и смертей за 7 мин
    cell_has_our_ward, cell_our_ward_adj = _unpack_mask_features(df, "our_wards_cells_mask")
    cell_has_death_7m, cell_deaths_7m_adj = _unpack_mask_features(df, "deaths_7m_cells_mask")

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
        "cell_dist_gate": np.tile(gate_c, n),
        "cell_river_dist": np.tile(river_dist, n),
        "cell_dist_center": np.tile(center_dist, n),
        "cell_side": cell_side,
        "cell_dist_ally_tower": cell_ally_tw,
        "cell_dist_enemy_tower": cell_enemy_tw,
        "cell_frontline_diff": cell_frontline,
        "cell_has_our_ward": cell_has_our_ward,
        "cell_our_ward_adj": cell_our_ward_adj,
        "cell_has_death_7m": cell_has_death_7m,
        "cell_deaths_7m_adj": cell_deaths_7m_adj,
        "dist_last": dist_last.ravel().astype(np.float32),
        "eff_dist_last": eff_dist_last.ravel().astype(np.float32),
        "dist_proj": dist_proj.ravel().astype(np.float32),
        "fwd_dx": fwd_dx.ravel().astype(np.float32),
        "fwd_dy": fwd_dy.ravel().astype(np.float32),
        "cheb_last": cheb.ravel().astype(np.int16),
        "manh_last": manh.ravel().astype(np.int16),
        "is_last_cell": is_last.ravel().astype(np.int8),
        "is_proj_cell": is_proj.ravel().astype(np.int8),
        "cos_vel": cos_vel.ravel().astype(np.float32),
        "reach_ratio": reach_ratio.ravel().astype(np.float32),
        "eff_reach_ratio": eff_reach_ratio.ravel().astype(np.float32),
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
        "our_wards_active": rep("our_wards_active", 0.0, np.int16),
        "time_since_last_death": rep("time_since_last_death", -1.0),
        "time_since_tower_kill": rep("time_since_tower_kill", -1.0),
    }
    return pd.DataFrame(data)


def _softmax_rows(scores_2d: np.ndarray) -> np.ndarray:
    s = scores_2d - scores_2d.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def _top_feature_importances(model, feature_names: List[str],
                             top_n: int = 15) -> List[dict]:
    """Топ-N признаков по важности PredictionValuesChange (в сумме ~100%)."""
    if isinstance(model, SpatialWardEnsemble):
        imps = model.get_feature_importance()
    else:
        imps = np.asarray(model.get_feature_importance(type="PredictionValuesChange"),
                          dtype=np.float64)
    total = float(imps.sum())
    if total > 0:
        imps = imps * (100.0 / total)
    order = np.argsort(-imps)[:top_n]
    return [
        {"feature": str(feature_names[i]), "importance": round(float(imps[i]), 3)}
        for i in order
    ]


def _expected_calibration_error(proba: np.ndarray, pos_idx: np.ndarray,
                                n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) по максимальной предсказанной вероятности."""
    if len(proba) == 0:
        return 0.0
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == pos_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def _extract_eval_curves(model, step: int = 25) -> List[dict]:
    """Извлечь кривые train/validation loss для графиков обучения."""
    members = model.models if isinstance(model, SpatialWardEnsemble) else [model]
    curves: List[dict] = []
    for m in members:
        er = m.get_evals_result() or {}
        learn_dict = er.get("learn") or {}
        val_dict = er.get("validation") or {}
        metric_key = "QuerySoftMax" if "QuerySoftMax" in learn_dict else next(iter(learn_dict), None)
        if not metric_key:
            continue
        learn_vals = learn_dict.get(metric_key, [])
        val_vals = val_dict.get(metric_key, [])
        if not learn_vals:
            continue
        period = int(m.get_params().get("metric_period") or 1)
        val_total = len(val_vals)
        max_iter = (val_total - 1) if val_total > 0 else (len(learn_vals) - 1) * period
        learn_iters = [min(i * period, max_iter) for i in range(len(learn_vals))]
        if val_total > 0:
            val_idx = sorted(set(range(0, val_total, step)) | {val_total - 1})
            val_sampled = [round(float(val_vals[i]), 5) for i in val_idx]
        else:
            val_idx, val_sampled = [], []
        curves.append({
            "learn_iters": learn_iters,
            "learn": [round(float(v), 5) for v in learn_vals],
            "val_iters": val_idx,
            "val": val_sampled,
            "best_iteration": int(m.get_best_iteration()),
        })
    return curves


def _fit_single_ranker(train_pool: Pool, val_pool: Pool, params: dict) -> CatBoostRanker:
    p = {**params}
    early_stopping = p.pop("early_stopping_rounds", 100)
    verbose = p.pop("verbose", p.get("metric_period", 100))
    model = CatBoostRanker(**p)
    fit_kwargs = dict(eval_set=val_pool, verbose=verbose)
    if early_stopping is not None:
        fit_kwargs["early_stopping_rounds"] = early_stopping
    model.fit(train_pool, **fit_kwargs)
    return model


def _train_spatial(df: pd.DataFrame, target_col: str, group_col: str,
                   val_fraction: float, seed: int, ensemble: bool,
                   params_override: Optional[dict], cfg: WardConfig):
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, df[target_col], groups=df[group_col]))
    tr_df = df.iloc[train_idx].reset_index(drop=True)
    va_df = df.iloc[val_idx].reset_index(drop=True)

    priors = fit_spatial_priors(tr_df, target_col)
    oof_mats = _compute_oof_priors(tr_df, target_col, group_col, n_splits=5)
    val_mats = _apply_spatial_priors(va_df, priors)

    X_tr = build_candidate_table(tr_df, oof_mats, cfg=cfg)
    y_tr = (np.tile(np.arange(N_CELLS), len(tr_df))
            == np.repeat(tr_df[target_col].to_numpy(np.int64), N_CELLS)).astype(np.float32)
    g_tr = np.repeat(np.arange(len(tr_df), dtype=np.int32), N_CELLS)

    X_va = build_candidate_table(va_df, val_mats, cfg=cfg)
    y_va = (np.tile(np.arange(N_CELLS), len(va_df))
            == np.repeat(va_df[target_col].to_numpy(np.int64), N_CELLS)).astype(np.float32)
    g_va = np.repeat(np.arange(len(va_df), dtype=np.int32), N_CELLS)

    train_pool = Pool(X_tr, y_tr, group_id=g_tr)
    val_pool = Pool(X_va, y_va, group_id=g_va)

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    if ensemble:
        models = []
        base_seed = int((params_override or {}).get("random_seed", SPATIAL_PARAMS["random_seed"]))
        for idx, cfg_ov in enumerate(ENSEMBLE_CONFIGS):
            params = {**SPATIAL_PARAMS, **cfg_ov, **(params_override or {}),
                      "random_seed": base_seed + idx}
            models.append(_fit_single_ranker(train_pool, val_pool, params))
        model = SpatialWardEnsemble(models)
        meta = {
            "model_type": "spatial",
            "ensemble": True,
            "ensemble_size": len(models),
            "ensemble_iterations": [int(m.get_best_iteration()) for m in models],
            "feature_cols": feature_cols,
            "candidate_cols": list(X_tr.columns),
            "cat_cols": [],
            "present_cells": list(range(N_CELLS)),
            "best_iteration": model.get_best_iteration(),
            "top_features": _top_feature_importances(model, list(X_tr.columns)),
            "eval_curves": _extract_eval_curves(model),
            "priors": priors,
        }
        return model, meta

    params = {**SPATIAL_PARAMS, **(params_override or {})}
    model = _fit_single_ranker(train_pool, val_pool, params)
    meta = {
        "model_type": "spatial",
        "ensemble": False,
        "feature_cols": feature_cols,
        "candidate_cols": list(X_tr.columns),
        "cat_cols": [],
        "present_cells": list(range(N_CELLS)),
        "best_iteration": int(model.get_best_iteration()),
        "top_features": _top_feature_importances(model, list(X_tr.columns)),
        "eval_curves": _extract_eval_curves(model),
        "priors": priors,
    }
    return model, meta


def train_ward_classifier(df: pd.DataFrame,
                          target_col: str = "cell",
                          group_col: str = "match_id",
                          val_fraction: float = 0.2,
                          seed: int = 2026,
                          model_type: str = "spatial",
                          ensemble: bool = False,
                          params_override: Optional[dict] = None,
                          cfg: WardConfig = DEFAULT_CONFIG):
    """Сплит ПО МАТЧАМ (не по строкам!) + обучение spatial или multiclass модели."""
    if model_type == "spatial":
        return _train_spatial(df, target_col, group_col, val_fraction, seed,
                              ensemble, params_override, cfg)
    if ensemble:
        raise ValueError("ensemble=True поддерживается только для model_type='spatial'")

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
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


def is_spatial_model(model, meta: Optional[dict] = None) -> bool:
    return isinstance(model, (CatBoostRanker, SpatialWardEnsemble)) or bool(
        meta and meta.get("model_type") == "spatial"
    )


def predict_proba_matrix(model, df: pd.DataFrame,
                         meta: Optional[dict] = None,
                         cfg: WardConfig = DEFAULT_CONFIG) -> Tuple[np.ndarray, np.ndarray]:
    """Единый inference для spatial (CatBoostRanker/Ensemble) и multiclass.

    Возвращает `(proba (n, n_classes), classes (n_classes,))`.
    """
    if is_spatial_model(model, meta):
        if not meta or "priors" not in meta:
            raise ValueError("Для spatial-модели требуется meta с ключом 'priors'")
        rows = df.reset_index(drop=True)
        classes = np.arange(N_CELLS, dtype=np.int64)
        if len(rows) == 0:
            return np.empty((0, N_CELLS), dtype=np.float64), classes
        X_cand = build_candidate_table(rows, _apply_spatial_priors(rows, meta["priors"]),
                                       cfg=cfg)
        cand_cols = meta.get("candidate_cols")
        if cand_cols:
            X_cand = X_cand[cand_cols]
        scores = np.asarray(model.predict(X_cand), dtype=np.float64).reshape(len(rows), N_CELLS)
        return _softmax_rows(scores), classes

    if meta and meta.get("feature_cols"):
        feature_cols = list(meta["feature_cols"])
    elif getattr(model, "feature_names_", None):
        feature_cols = list(model.feature_names_)
    else:
        feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    proba = np.asarray(model.predict_proba(df[feature_cols]), dtype=np.float64)
    classes = np.asarray(model.classes_, dtype=np.int64)
    return proba, classes


def _compute_full_metrics(proba: np.ndarray, classes: np.ndarray,
                          yt: np.ndarray, val_rows: pd.DataFrame,
                          y_train: pd.Series, ks: Tuple[int, ...],
                          cfg: WardConfig) -> dict:
    """Единый расчёт Top-K, Near, MRR, NDCG@3/5, NLL, Brier, ECE и геом. ошибок."""
    k_max = min(max(ks), proba.shape[1])
    order = np.argsort(-proba, axis=1)
    ranked_labels = classes[order]
    top_labels = ranked_labels[:, :k_max]

    counts = np.bincount(y_train.to_numpy(), minlength=N_CELLS)
    freq_order = np.argsort(-counts)

    lx = val_rows["last_x"].to_numpy(np.float64)
    ly = val_rows["last_y"].to_numpy(np.float64)
    metrics: Dict[str, object] = _subset_metrics(
        top_labels, yt, freq_order, ks, k_max, lx, ly, cfg)

    # NLL, Brier, ECE, MRR и NDCG@K по полному ранжированию
    class_to_pos = {int(c): i for i, c in enumerate(classes)}
    pos_idx = np.array([class_to_pos[int(c)] for c in yt])
    p_true = np.clip(proba[np.arange(len(yt)), pos_idx], 1e-9, 1.0)
    metrics["nll"] = float(-np.log(p_true).mean())
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(yt)), pos_idx] = 1.0
    metrics["brier"] = float(np.sum((proba - onehot) ** 2, axis=1).mean())
    metrics["ece"] = _expected_calibration_error(proba, pos_idx)

    ranks = np.where(order == pos_idx[:, None])[1] + 1
    metrics["mrr"] = float((1.0 / ranks).mean())
    metrics["ndcg3"] = float(np.where(ranks <= 3, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
    metrics["ndcg5"] = float(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0).mean())

    pred1 = ranked_labels[:, 0]
    cheb = np.maximum(np.abs(pred1 // GRID - yt // GRID), np.abs(pred1 % GRID - yt % GRID))
    metrics["mean_cheb_err"] = float(cheb.mean())
    if "ward_x" in val_rows.columns and "ward_y" in val_rows.columns:
        _, _, cx, cy = _cell_centers(cfg)
        wx = val_rows["ward_x"].to_numpy(np.float64)
        wy = val_rows["ward_y"].to_numpy(np.float64)
        metrics["mean_dist_units"] = float(np.hypot(cx[pred1] - wx, cy[pred1] - wy).mean())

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


def evaluate_quality(model, df: pd.DataFrame,
                     target_col: str = "cell", group_col: str = "match_id",
                     val_fraction: float = 0.2, seed: int = 2026,
                     ks: Tuple[int, ...] = (1, 3, 5),
                     cfg: Optional[WardConfig] = None,
                     meta: Optional[dict] = None) -> dict:
    """Top-K accuracy, near-miss, MRR/NDCG, калибровка и baselines на отложенных матчах."""
    if cfg is None:
        cfg = DEFAULT_CONFIG

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, df[target_col], groups=df[group_col]))
    tr_df = df.iloc[train_idx].reset_index(drop=True)
    y_train = tr_df[target_col].astype(int)

    if is_spatial_model(model, meta):
        val_rows = df.iloc[val_idx].reset_index(drop=True)
        if len(val_rows) == 0:
            return {"n_val": 0}
        local_meta = dict(meta or {})
        if "priors" not in local_meta:
            local_meta["priors"] = fit_spatial_priors(tr_df, target_col)
        proba, classes = predict_proba_matrix(model, val_rows, meta=local_meta, cfg=cfg)
        yt = val_rows[target_col].astype(int).to_numpy()
    else:
        classes = np.asarray(model.classes_, dtype=np.int64)
        y_val = df[target_col].astype(int).iloc[val_idx]
        seen = y_val.isin(classes).to_numpy()
        val_rows = df.iloc[val_idx][seen]
        if len(val_rows) == 0:
            return {"n_val": 0}
        proba, classes = predict_proba_matrix(model, val_rows, meta=meta, cfg=cfg)
        yt = val_rows[target_col].astype(int).to_numpy()

    return _compute_full_metrics(proba, classes, yt, val_rows, y_train, ks, cfg)


def evaluate_3way_split(df: pd.DataFrame,
                        target_col: str = "cell",
                        group_col: str = "match_id",
                        val_fraction: float = 0.15,
                        test_fraction: float = 0.15,
                        seed: int = 2026,
                        ensemble: bool = True,
                        params_override: Optional[dict] = None,
                        cfg: WardConfig = DEFAULT_CONFIG) -> dict:
    """Строгая 3-частная проверка по match_id: Train (~70%) / Early-Stop Val (~15%) / Test (~15%)."""
    s1 = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    dev_idx, test_idx = next(s1.split(df, df[target_col], groups=df[group_col]))
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    rel_val = val_fraction / max(1.0 - test_fraction, 1e-6)
    s2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed + 1)
    tr_idx, va_idx = next(s2.split(dev_df, dev_df[target_col], groups=dev_df[group_col]))
    tr_df = dev_df.iloc[tr_idx].reset_index(drop=True)
    va_df = dev_df.iloc[va_idx].reset_index(drop=True)

    priors = fit_spatial_priors(tr_df, target_col)
    oof_mats = _compute_oof_priors(tr_df, target_col, group_col, n_splits=5)
    val_mats = _apply_spatial_priors(va_df, priors)

    X_tr = build_candidate_table(tr_df, oof_mats, cfg=cfg)
    y_tr = (np.tile(np.arange(N_CELLS), len(tr_df))
            == np.repeat(tr_df[target_col].to_numpy(np.int64), N_CELLS)).astype(np.float32)
    g_tr = np.repeat(np.arange(len(tr_df), dtype=np.int32), N_CELLS)

    X_va = build_candidate_table(va_df, val_mats, cfg=cfg)
    y_va = (np.tile(np.arange(N_CELLS), len(va_df))
            == np.repeat(va_df[target_col].to_numpy(np.int64), N_CELLS)).astype(np.float32)
    g_va = np.repeat(np.arange(len(va_df), dtype=np.int32), N_CELLS)

    tr_pool, va_pool = Pool(X_tr, y_tr, group_id=g_tr), Pool(X_va, y_va, group_id=g_va)
    if ensemble:
        models = []
        base_seed = int((params_override or {}).get("random_seed", SPATIAL_PARAMS["random_seed"]))
        for idx, cfg_ov in enumerate(ENSEMBLE_CONFIGS):
            params = {**SPATIAL_PARAMS, **cfg_ov, **(params_override or {}),
                      "verbose": False, "random_seed": base_seed + idx}
            models.append(_fit_single_ranker(tr_pool, va_pool, params))
        model = SpatialWardEnsemble(models)
    else:
        params = {**SPATIAL_PARAMS, **(params_override or {}), "verbose": False}
        model = _fit_single_ranker(tr_pool, va_pool, params)

    local_meta = {
        "model_type": "spatial",
        "priors": priors,
        "candidate_cols": list(X_tr.columns),
    }
    proba, classes = predict_proba_matrix(model, test_df, meta=local_meta, cfg=cfg)
    yt = test_df[target_col].astype(int).to_numpy()
    metrics = _compute_full_metrics(proba, classes, yt, test_df, tr_df[target_col].astype(int), (1, 3, 5), cfg)
    metrics["n_train"] = int(len(tr_df))
    metrics["n_val_es"] = int(len(va_df))
    metrics["n_test"] = int(len(test_df))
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
    proba, classes = predict_proba_matrix(model, X, meta=meta, cfg=cfg)
    return proba_to_heatmap(proba[0], classes, sigma)


def load_model(model_path: str, meta: Optional[dict] = None):
    """Загрузить CatBoostRanker, SpatialWardEnsemble или CatBoostClassifier по meta."""
    if meta and meta.get("model_type") == "spatial":
        if meta.get("ensemble"):
            base_dir = Path(model_path).parent
            if meta.get("ensemble_files"):
                paths = [base_dir / name for name in meta["ensemble_files"]]
            else:
                paths = _ensemble_member_paths(
                    model_path, int(meta.get("ensemble_size", len(ENSEMBLE_CONFIGS))))
            models = []
            for p in paths:
                m = CatBoostRanker()
                m.load_model(str(p))
                models.append(m)
            return SpatialWardEnsemble(models)
        model = CatBoostRanker()
    else:
        model = CatBoostClassifier()
    model.load_model(model_path)
    return model


def save_meta(path: str, meta: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
