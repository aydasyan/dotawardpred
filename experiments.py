"""A/B-эксперименты качества модели (TODO #1, #2 из README).

Матрица:
  * веса классов: sqrt(cap=25) vs без весов;
  * loss: MultiClassOneVsAll vs MultiClass;
  * границы карты: ±6800 (текущие) vs ±8200 (варды patch 7.4x доходят до ±8157).

Датасет признаков кэшируется в pickle (data/features_<tag>.pkl), чтобы не
пересобирать снимки между прогонами. Сборка признаков параллелится.

Примеры:
    python experiments.py "replays/*.json.gz" --workers 4
    python experiments.py "replays/*.json.gz" --workers 4 --rebuild
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.config import DEFAULT_CONFIG, WardConfig
from wardpred.features import build_match_features
from wardpred.model import evaluate_quality, train_ward_classifier

EXTENDED_EXTENT = 8200.0


def _cfg_for(extent: float) -> WardConfig:
    return replace(DEFAULT_CONFIG,
                   map_min_x=-extent, map_max_x=extent,
                   map_min_y=-extent, map_max_y=extent)


def _features_for_file(task) -> tuple:
    path, cfg = task
    from wardpred.gem_loader import load_match_gem
    try:
        frames = [build_match_features(m, cfg) for m in load_match_gem(path, cfg)]
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return path, frame, None
    except Exception as exc:
        return path, None, repr(exc)


def build_dataset(patterns, cfg: WardConfig, workers: int, tag: str,
                  rebuild: bool) -> pd.DataFrame:
    cache = Path("data") / f"features_{tag}.pkl"
    if cache.exists() and not rebuild:
        print(f"Датасет из кэша: {cache}")
        return pd.read_pickle(cache)

    paths = []
    for pattern in patterns:
        if any(ch in pattern for ch in "*?["):
            paths.extend(sorted(Path().glob(pattern)))
        else:
            paths.append(Path(pattern))
    if not paths:
        raise SystemExit("Нет файлов для обработки")

    frames = []
    t0 = time.monotonic()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for path, frame, error in pool.map(_features_for_file, [(p, cfg) for p in paths]):
                if error:
                    print(f"[skip] {path}: {error}")
                elif len(frame):
                    frames.append(frame)
    else:
        for path in paths:
            _, frame, error = _features_for_file((path, cfg))
            if error:
                print(f"[skip] {path}: {error}")
            elif len(frame):
                frames.append(frame)
    if not frames:
        raise SystemExit("Ни в одном матче не оказалось obs-событий")

    dataset = pd.concat(frames, ignore_index=True)
    cache.parent.mkdir(exist_ok=True)
    dataset.to_pickle(cache)
    print(f"Датасет: {len(dataset)} снэпшотов из {len(paths)} файлов "
          f"за {time.monotonic() - t0:.0f} с -> {cache}")
    return dataset


VARIANTS = [
    ("OneVsAll + sqrt-веса", {}),
    ("OneVsAll без весов", {"class_weights": None}),
    ("MultiClass + sqrt-веса", {"loss_function": "MultiClass",
                                "eval_metric": "MultiClass"}),
    ("MultiClass без весов", {"loss_function": "MultiClass",
                              "eval_metric": "MultiClass",
                              "class_weights": None}),
]

# thread_count ограничен: эксперименты могут идти параллельно со сбором датасета
FAST_PARAMS = {"iterations": 1500, "metric_period": 500, "thread_count": 4}


def run_matrix(dataset: pd.DataFrame, cfg: WardConfig, title: str) -> list:
    print(f"\n=== {title} (n={len(dataset)}, "
          f"матчей={dataset['match_id'].nunique()}) ===")
    rows = []
    for name, override in VARIANTS:
        t0 = time.monotonic()
        model, _meta = train_ward_classifier(
            dataset, params_override={**FAST_PARAMS, **override})
        m = evaluate_quality(model, dataset, cfg=cfg)
        rows.append((name, m))
        print(f"  {name:26s} Top-1 {m.get('top1', float('nan')):.3f} | "
              f"Top-3 {m.get('top3', float('nan')):.3f} | "
              f"last_pos {m.get('last_position_top1', float('nan')):.3f} | "
              f"freq1 {m.get('frequency_top1', float('nan')):.3f} | "
              f"{time.monotonic() - t0:.0f} с")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B-эксперименты качества модели")
    parser.add_argument("matches", nargs="+", help="json/dem/json.gz-файлы или glob")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true",
                        help="пересобрать кэш признаков")
    args = parser.parse_args()

    cfg_base = _cfg_for(6800.0)
    cfg_wide = _cfg_for(EXTENDED_EXTENT)

    ds_base = build_dataset(args.matches, cfg_base, args.workers, "ext6800", args.rebuild)
    run_matrix(ds_base, cfg_base, "Границы ±6800")

    ds_wide = build_dataset(args.matches, cfg_wide, args.workers, "ext8200", args.rebuild)
    run_matrix(ds_wide, cfg_wide, f"Границы ±{EXTENDED_EXTENT:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
