"""Инкрементальный per-match кэш признаков (TODO #2 из README).

Каждый файл матча кэшируется отдельно в ``data/match_cache/<sig>/<stem>.pkl``,
где ``<sig>`` — короткий хэш от ``FEATURE_COLS`` и ключевых параметров ``WardConfig``.
При добавлении новых матчей пересчитываются только они; при изменении признаков
или калибровки конфига автоматически создаётся новая директория ``<sig>``.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import pandas as pd

from .config import DEFAULT_CONFIG, WardConfig
from .features import FEATURE_COLS, build_match_features
from .loader import load_match


def config_signature(cfg: WardConfig = DEFAULT_CONFIG) -> str:
    """Детерминированная сигнатура набора признаков и конфигурации карты."""
    payload = {
        "features": list(FEATURE_COLS),
        "n_cells": cfg.n_cells,
        "bounds": [cfg.map_min_x, cfg.map_max_x, cfg.map_min_y, cfg.map_max_y],
        "windows": [cfg.window_seconds, cfg.long_window_seconds,
                    cfg.context_window_seconds, cfg.obs_lifetime_seconds,
                    cfg.velocity_window, cfg.proj_max_seconds],
        "local_radius": cfg.local_radius,
        "landmarks": sorted(cfg.landmarks.items()),
        "towers": sorted(cfg.tower_positions.items()),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def _load_any(path: Path, cfg: WardConfig) -> list:
    name = path.name.lower()
    if path.suffix.lower() in (".dem", ".json") or name.endswith(".json.gz"):
        from .gem_loader import load_match_gem
        return load_match_gem(path, cfg)
    return [load_match(path, cfg)]


def _match_cache_key(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".json.gz"):
        return name[:-8]
    return path.stem


def _build_one(task: Tuple[Path, Path, WardConfig]) -> Tuple[Path, Optional[pd.DataFrame], Optional[str]]:
    path, cache_file, cfg = task
    try:
        frames = [build_match_features(m, cfg) for m in _load_any(path, cfg)]
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        tmp = cache_file.with_suffix(".pkl.tmp")
        frame.to_pickle(tmp)
        tmp.replace(cache_file)
        return path, frame, None
    except Exception as exc:
        return path, None, repr(exc)


def expand_match_paths(patterns: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        if any(ch in pattern for ch in "*?["):
            paths.extend(sorted(Path().glob(pattern)))
        else:
            paths.append(Path(pattern))
    return paths


def load_or_build_dataset(patterns: Iterable[str],
                          cfg: WardConfig = DEFAULT_CONFIG,
                          workers: int = 1,
                          cache_root: str = "data/match_cache",
                          rebuild: bool = False,
                          verbose: bool = True) -> pd.DataFrame:
    """Собрать датасет из файлов матчей с инкрементальным per-match кэшем."""
    paths = expand_match_paths(patterns)
    if not paths:
        raise SystemExit("Нет файлов для обработки")

    sig = config_signature(cfg)
    cache_dir = Path(cache_root) / sig
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames: List[pd.DataFrame] = []
    to_build: List[Tuple[Path, Path, WardConfig]] = []
    n_cached = 0

    for path in paths:
        cfile = cache_dir / f"{_match_cache_key(path)}.pkl"
        if cfile.exists() and not rebuild:
            try:
                frame = pd.read_pickle(cfile)
                if len(frame):
                    frames.append(frame)
                n_cached += 1
                continue
            except Exception:
                pass
        to_build.append((path, cfile, cfg))

    t0 = time.monotonic()
    n_built = 0
    if to_build:
        if verbose:
            print(f"Кэш {cache_dir}: готово {n_cached}, нужно собрать {len(to_build)}...",
                  flush=True)
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for path, frame, error in pool.map(_build_one, to_build):
                    if error:
                        if verbose:
                            print(f"[skip] {path}: {error}", flush=True)
                    else:
                        n_built += 1
                        if frame is not None and len(frame):
                            frames.append(frame)
        else:
            for task in to_build:
                path, frame, error = _build_one(task)
                if error:
                    if verbose:
                        print(f"[skip] {path}: {error}", flush=True)
                else:
                    n_built += 1
                    if frame is not None and len(frame):
                        frames.append(frame)

    if not frames:
        raise SystemExit("Ни в одном матче не оказалось obs-событий")

    dataset = pd.concat(frames, ignore_index=True)
    if verbose:
        dt = time.monotonic() - t0
        print(f"Датасет: {len(dataset)} снэпшотов из {dataset['match_id'].nunique()} матчей "
              f"(из кэша: {n_cached}, собрано: {n_built} за {dt:.1f} с, sig={sig})", flush=True)
    return dataset
