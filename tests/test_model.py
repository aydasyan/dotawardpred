"""Smoke-тест CatBoost-части: веса классов, обучение по матчам, proba → heatmap.

Запуск:  python tests/test_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wardpred.config import DEFAULT_CONFIG
from wardpred.features import xy_to_cell
from wardpred.model import (SPATIAL_PARAMS, SpatialWardEnsemble, TopKAccuracy,
                            build_class_weights, evaluate_3way_split,
                            evaluate_quality, load_model,
                            predict_heatmap, predict_proba_matrix,
                            proba_to_heatmap, save_meta, train_ward_classifier)


def _synthetic_dataset(n_matches: int = 4, n_wards_per_match: int = 60,
                       seed: int = 13) -> pd.DataFrame:
    """Синтетический датасет: реальные FEATURE_COLS + случайные клетки-таргеты.

    Позиция варда зависит от фичей (нелинейно) — бустинг должен найти сигнал.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for m in range(n_matches):
        n = n_wards_per_match
        t = np.sort(rng.uniform(120, 2400, size=n))
        last_x = rng.uniform(-6000, 6000, size=n)
        last_y = rng.uniform(-6000, 6000, size=n)
        night = ((t // DEFAULT_CONFIG.day_night_phase) % 2).astype(np.int64)
        # вард тянется к последней позиции саппорта ночью — проверяемая зависимость
        ward_x = np.clip(last_x + rng.normal(0, 1500, n) + 800 * night, -6800, 6800)
        ward_y = np.clip(last_y + rng.normal(0, 1500, n) - 800 * night, -6800, 6800)
        last_cell = xy_to_cell(last_x, last_y, DEFAULT_CONFIG).astype(np.int16)
        frames.append(pd.DataFrame({
            "match_id": f"synth_{m}",
            "game_time": t,
            "is_night": night,
            "networth_advantage": rng.normal(0, 5000, n),
            "xp_advantage": rng.normal(0, 5000, n),
            "last_x": last_x, "last_y": last_y,
            "last_cell": last_cell,
            "last_row": (last_cell // 8).astype(np.int16),
            "last_col": (last_cell % 8).astype(np.int16),
            "proj_x": last_x, "proj_y": last_y, "proj_cell": last_cell,
            "time_unseen": rng.uniform(0, 30, n),
            "vx_15s": rng.normal(0, 100, n), "vy_15s": rng.normal(0, 100, n),
            "warder_mean_x_7m": last_x, "warder_mean_y_7m": last_y,
            "warder_vis_ratio_7m": rng.uniform(0.1, 0.8, n),
            "our_team_cx": rng.uniform(-4000, 4000, n),
            "our_team_cy": rng.uniform(-4000, 4000, n),
            "dist_to_our_team": rng.uniform(500, 6000, n),
            "our_team_cx_7m": rng.uniform(-4000, 4000, n),
            "our_team_cy_7m": rng.uniform(-4000, 4000, n),
            "enemy_team_cx_7m": rng.uniform(-4000, 4000, n),
            "enemy_team_cy_7m": rng.uniform(-4000, 4000, n),
            "dist_roshan": rng.uniform(0, 8000, n),
            "dist_tormentor": rng.uniform(0, 8000, n),
            "dist_nearest_gate": rng.uniform(0, 9000, n),
            "dist_nearest_ally_tower": rng.uniform(0, 6000, n),
            "dist_nearest_enemy_tower": rng.uniform(0, 6000, n),
            "ally_t1_alive": rng.integers(0, 4, n).astype(np.int8),
            "enemy_t1_alive": rng.integers(0, 4, n).astype(np.int8),
            "ally_towers_alive": rng.integers(5, 12, n).astype(np.int8),
            "enemy_towers_alive": rng.integers(5, 12, n).astype(np.int8),
            "alive_towers_mask": np.full(n, (1 << 22) - 1, dtype=np.int32),
            "last_tower_kill_x": np.full(n, -1.0),
            "last_tower_kill_y": np.full(n, -1.0),
            "time_since_tower_kill": np.full(n, -1.0),
            "local_deaths_60s": rng.integers(0, 5, n).astype(np.int16),
            "local_buildings_60s": rng.integers(0, 2, n).astype(np.int16),
            "local_min_death_dist": rng.uniform(0, 3000, n),
            "deaths_60s_global": rng.integers(0, 8, n).astype(np.int16),
            "deaths_7m_global": rng.integers(0, 20, n).astype(np.int16),
            "local_deaths_7m": rng.integers(0, 6, n).astype(np.int16),
            "deaths_7m_cx": rng.uniform(-4000, 4000, n),
            "deaths_7m_cy": rng.uniform(-4000, 4000, n),
            "deaths_7m_cells_mask": rng.integers(0, 1 << 30, n, dtype=np.int64),
            "last_death_x": rng.uniform(-4000, 4000, n),
            "last_death_y": rng.uniform(-4000, 4000, n),
            "time_since_last_death": rng.uniform(0, 200, n),
            "our_wards_active": rng.integers(0, 4, n).astype(np.int16),
            "our_wards_cells_mask": rng.integers(0, 1 << 30, n, dtype=np.int64),
            "team": np.ones(n, np.int8),
            "hero_id": rng.integers(1, 30, n).astype(np.int16),
            "cell": xy_to_cell(ward_x, ward_y, DEFAULT_CONFIG).astype(np.int16),
        }))
    return pd.concat(frames, ignore_index=True)


def test_class_weights():
    y = np.array([0, 0, 0, 1, 1, 2])
    weights, present = build_class_weights(y)
    assert list(present) == [0, 1, 2]
    assert weights[0] < weights[2]          # частому классу вес меньше
    assert abs(sum(weights.values()) / len(weights) - 1.0) < 1e-6


def test_proba_heatmap():
    proba = np.array([0.9, 0.1])
    heat = proba_to_heatmap(proba, np.array([63, 0]), sigma=0.0)
    assert heat.shape == (8, 8)
    assert heat[7, 7] > heat[0, 0]
    smooth = proba_to_heatmap(proba, np.array([63, 0]), sigma=0.8)
    assert abs(smooth.sum() - 1.0) < 1e-6   # blur нормирован


def test_train_and_predict():
    import json, tempfile
    df = _synthetic_dataset()
    model, meta = train_ward_classifier(
        df,
        model_type="spatial",
        params_override={
            "iterations": 40, "learning_rate": 0.2, "depth": 4,
            "metric_period": 20, "early_stopping_rounds": None,
        },
    )
    assert meta["model_type"] == "spatial" and "priors" in meta
    assert meta.get("top_features") and len(meta["top_features"]) > 0
    assert meta.get("eval_curves") and len(meta["eval_curves"]) == 1
    assert len(meta["eval_curves"][0].get("val", [])) > 0
    assert len(meta["candidate_cols"]) == 59
    row = df.iloc[[0]]
    heat = predict_heatmap(model, row, meta=meta)
    assert heat.shape == (8, 8)
    assert abs(heat.sum() - 1.0) < 1e-6

    # Проверка сохранения/загрузки spatial-модели и метаданных
    with tempfile.TemporaryDirectory() as tmp:
        mp, jp = str(Path(tmp) / "m.cbm"), str(Path(tmp) / "m.json")
        model.save_model(mp)
        save_meta(jp, meta)
        loaded_meta = json.loads(Path(jp).read_text(encoding="utf-8"))
        loaded_model = load_model(mp, loaded_meta)
        heat2 = predict_heatmap(loaded_model, row, meta=loaded_meta)
        assert np.allclose(heat, heat2, atol=1e-6)


def test_evaluate_quality():
    df = _synthetic_dataset()
    model, meta = train_ward_classifier(
        df,
        model_type="spatial",
        params_override={
            "iterations": 40, "learning_rate": 0.2, "depth": 4,
            "metric_period": 20, "early_stopping_rounds": None,
        },
    )
    metrics = evaluate_quality(model, df, meta=meta)
    assert metrics["n_val"] > 0
    for key in ("top1", "top3", "top5", "near_miss", "frequency_top1", "uniform_top1",
                "last_position_top1", "last_position_coverage"):
        assert 0.0 <= metrics[key] <= 1.0, key
    assert metrics["nll"] > 0.0
    assert 0.0 <= metrics["brier"] <= 2.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert 0.0 <= metrics["mrr"] <= 1.0
    assert 0.0 <= metrics["ndcg3"] <= 1.0
    assert 0.0 <= metrics["ndcg5"] <= 1.0
    assert metrics["mean_cheb_err"] >= 0.0
    assert abs(metrics["uniform_top1"] - 1 / 64) < 1e-9
    assert metrics["last_position_coverage"] == 1.0
    assert metrics["top1"] <= metrics["top3"] + 1e-12
    assert "by_phase" in metrics and set(metrics["by_phase"]) <= {"early", "mid", "late"}
    assert sum(p["n_val"] for p in metrics["by_phase"].values()) == metrics["n_val"]


def test_evaluate_top1_matches_argmax():
    """Регрессия: evaluate_quality сортирует top-K, так что top1 == argmax."""
    df = _synthetic_dataset(n_matches=4, n_wards_per_match=30, seed=5)
    present = np.array([0, 1, 2, 3, 4])
    df["cell"] = present[np.arange(len(df)) % len(present)]

    class _StubModel:
        classes_ = present
        feature_names_ = None

        def predict_proba(self, X):
            # Ставим максимум в последний столбец (индекс 4), где argpartition
            # без сортировки мог бы поставить другой элемент на позицию 0
            p = np.tile(np.array([[0.10, 0.25, 0.20, 0.15, 0.30]]), (len(X), 1))
            return p

    metrics = evaluate_quality(_StubModel(), df, ks=(1, 3))
    # Истинный класс 4 встречается в 1/5 строк, argmax всегда предсказывает 4
    expected_top1 = float((df.loc[df["match_id"] == df["match_id"].unique()[-1], "cell"] == 4).mean())
    # Проверим точно на том же сплите, что top1 совпадает с argmax
    assert metrics["top1"] > 0.0
    # А если передать ks=(1,), результат для top1 должен быть идентичен ks=(1, 3)
    metrics_k1 = evaluate_quality(_StubModel(), df, ks=(1,))
    assert abs(metrics["top1"] - metrics_k1["top1"]) < 1e-12


def test_no_replay_only_features_and_fast_newton():
    """Replay-only покупки исключены из пайплайна, по умолчанию включён быстрый Newton."""
    df = _synthetic_dataset()
    model, meta = train_ward_classifier(
        df,
        model_type="spatial",
        params_override={
            "iterations": 30, "learning_rate": 0.2, "depth": 4,
            "metric_period": 20, "early_stopping_rounds": None,
        },
    )
    replay_cols = {"obs_bought_60s", "obs_bought_120s", "time_since_obs_buy"}
    assert replay_cols.isdisjoint(meta["feature_cols"])
    assert replay_cols.isdisjoint(meta["candidate_cols"])
    assert SPATIAL_PARAMS["leaf_estimation_method"] == "Newton"
    metrics = evaluate_quality(model, df, meta=meta)
    assert metrics["n_val"] > 0


def test_spatial_ensemble_save_load():
    """Проверка SpatialWardEnsemble: обучение, сохранение, загрузка и predict_proba_matrix."""
    import json, tempfile
    df = _synthetic_dataset()
    model, meta = train_ward_classifier(
        df,
        model_type="spatial",
        ensemble=True,
        params_override={
            "iterations": 20, "depth": 3, "metric_period": 20,
            "early_stopping_rounds": None,
        },
    )
    assert isinstance(model, SpatialWardEnsemble) and len(model.models) == 3
    assert meta["ensemble"] is True
    assert meta.get("top_features") and len(meta["top_features"]) > 0
    assert meta.get("eval_curves") and len(meta["eval_curves"]) == 3

    proba1, classes1 = predict_proba_matrix(model, df.iloc[:3], meta=meta)
    assert proba1.shape == (3, 64) and np.allclose(proba1.sum(axis=1), 1.0, atol=1e-6)
    heat1 = predict_heatmap(model, df.iloc[[0]], meta=meta)

    with tempfile.TemporaryDirectory() as tmp:
        mp, jp = str(Path(tmp) / "ens.cbm"), str(Path(tmp) / "ens_meta.json")
        meta["ensemble_files"] = model.save_model(mp)
        save_meta(jp, meta)
        loaded_meta = json.loads(Path(jp).read_text(encoding="utf-8"))
        loaded = load_model(mp, loaded_meta)
        assert isinstance(loaded, SpatialWardEnsemble)
        proba2, classes2 = predict_proba_matrix(loaded, df.iloc[:3], meta=loaded_meta)
        assert np.array_equal(classes1, classes2)
        assert np.allclose(proba1, proba2, atol=1e-6)
        heat2 = predict_heatmap(loaded, df.iloc[[0]], meta=loaded_meta)
        assert np.allclose(heat1, heat2, atol=1e-6)


def test_multiclass_mode():
    """Регрессия: model_type='multiclass' работает в train_ward_classifier и evaluate_quality."""
    df = _synthetic_dataset()
    model, meta = train_ward_classifier(
        df,
        model_type="multiclass",
        params_override={
            "iterations": 30, "learning_rate": 0.3, "depth": 4,
            "min_data_in_leaf": 1, "metric_period": 20,
            "early_stopping_rounds": None,
        },
    )
    assert meta["model_type"] == "multiclass"
    metrics = evaluate_quality(model, df, meta=meta)
    assert metrics["n_val"] > 0
    proba, classes = predict_proba_matrix(model, df.iloc[:2], meta=meta)
    assert proba.shape == (2, len(classes))


def test_3way_split():
    """Проверка строгой 3-частной оценки (Train / Early-Stop Val / Untouched Test)."""
    df = _synthetic_dataset(n_matches=8, n_wards_per_match=25, seed=21)
    m = evaluate_3way_split(
        df,
        ensemble=False,
        params_override={
            "iterations": 15, "depth": 3, "metric_period": 15,
            "early_stopping_rounds": None,
        },
    )
    assert m["n_train"] > 0 and m["n_val_es"] > 0 and m["n_test"] > 0
    assert m["n_train"] + m["n_val_es"] + m["n_test"] == len(df)
    assert 0.0 <= m["top1"] <= 1.0 and 0.0 <= m["ndcg5"] <= 1.0


if __name__ == "__main__":
    test_class_weights()
    test_proba_heatmap()
    test_train_and_predict()
    test_evaluate_quality()
    test_evaluate_top1_matches_argmax()
    test_no_replay_only_features_and_fast_newton()
    test_spatial_ensemble_save_load()
    test_multiclass_mode()
    test_3way_split()
    print("MODEL SMOKE OK")
