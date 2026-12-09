"""Сквозная проверка gem-пути на реальном реплее: MatchEvents -> признаки."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred import FEATURE_COLS
from wardpred.features import build_match_features
from wardpred.gem_loader import load_match_gem


def _default_replay() -> str:
    for candidate in ("replays/9097129353.json.gz", "replays/9097129353.json"):
        if Path(candidate).exists():
            return candidate
    raise SystemExit("Не найден тестовый реплей replays/9097129353.json[.gz]; передайте путь аргументом")


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка gem-адаптера на реальном реплее")
    parser.add_argument("replay", nargs="?", default=None, help="путь к .json.gz / .json / .dem")
    args = parser.parse_args()

    replay_path = args.replay or _default_replay()
    matches = load_match_gem(replay_path)
    print("файл:", replay_path, "| перспектив:", len(matches))
    for m in matches:
        our_cnt = len(m.our_obs) if m.our_obs is not None else 0
        print(f"  match_id={m.match_id} intervals={len(m.intervals)} obs={len(m.obs)} "
              f"our_obs={our_cnt} purchases={len(m.purchases)} "
              f"deaths={len(m.deaths)} buildings={len(m.buildings)}")
        assert m.intervals["visible"].isin([0, 1]).all()

        frame = build_match_features(m)
        print(f"  снэпшотов: {len(frame)}, непустых клеток: {frame['cell'].nunique()}")
        if len(frame):
            feat = frame[FEATURE_COLS]
            assert not feat.isna().any().any(), "NaN в признаках!"
            print("  NaN в признаках: нет")
            tu = frame["time_unseen"]
            print(f"  time_unseen: min={tu.min():.0f} median={tu.median():.0f} max={tu.max():.0f}")
            seen = (frame["last_x"] != -1.0).mean()
            print(f"  доля снэпшотов с известной позицией вардера: {seen:.1%}")
            print(f"  game_time: {frame['game_time'].min():.0f}..{frame['game_time'].max():.0f}")
            print(f"  ward_x range: {frame['ward_x'].min():.0f}..{frame['ward_x'].max():.0f}")
            print(f"  ward_y range: {frame['ward_y'].min():.0f}..{frame['ward_y'].max():.0f}")
            bought = frame["obs_bought_120s"]
            print(f"  obs_bought_120s>0: {(bought > 0).mean():.1%}")
            assert frame["cell"].between(0, 63).all()

    print("\nGEM ADAPTER OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
