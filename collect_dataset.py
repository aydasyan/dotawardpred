"""Автоматический сбор датасета реплеев: OpenDota API -> .dem -> .json кэш.

Поток на каждый матч:
  1. Берём свежие match_id из OpenDota (/api/proMatches или /api/parsedMatches
     с пагинацией less_than_match_id), либо из --match-ids / --ids-file.
  2. При --shard i/N берём только i-ю долю списка (для распределения по ПК).
  3. Пропускаем уже закэшированные (<out_dir>/<match_id>.json).
  4. Скачиваем реплей через gem.fetch_replay, парсим через gem.parse и
     сохраняем кэш gem.to_json (параллельно при --workers > 1).
  5. По умолчанию удаляем сырой .dem после успешного кэширования (экономия
     сотен МБ на матч; флаг --keep-dem оставляет .dem).

Фильтры списка матчей (до скачивания):
  * окно дат --since/--until YYYY-MM-DD (по start_time);
  * MMR --min-rank-tier/--max-rank-tier (только --source public: avg_rank_tier,
    5-6k MMR ~ Divine = 70-79);
  * дубликаты не скачиваются: повторный запуск видит существующий кэш
    <match_id>.json[.gz] и пропускает матч ([cached]).

Примеры:
    python collect_dataset.py --limit 100 --workers 4 --out-dir replays
    python collect_dataset.py --source public --since 2026-11-01 --until 2026-12-15 \
        --min-rank-tier 70 --max-rank-tier 79 --limit 200 --workers 4
    python collect_dataset.py --limit 300 --dump-ids match_ids.txt
    python collect_dataset.py --ids-file match_ids.txt --shard 0/2 --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_OPENDOTA_ENDPOINTS = {
    "pro": "https://api.opendota.com/api/proMatches",
    "parsed": "https://api.opendota.com/api/parsedMatches",
    "public": "https://api.opendota.com/api/publicMatches",
}
_OPENDOTA_EXPLORER_URL = "https://api.opendota.com/api/explorer"


def fetch_recent_match_ids(source: str, limit: int, max_age_days: float,
                           page_delay: float = 1.0,
                           since_ts: Optional[float] = None,
                           until_ts: Optional[float] = None,
                           min_rank_tier: Optional[int] = None,
                           max_rank_tier: Optional[int] = None,
                           game_modes: Optional[set] = None,
                           lobby_types: Optional[set] = None) -> List[int]:
    """Получить до `limit` свежих match_id из OpenDota API (с пагинацией).

    Фильтры: окно дат [since_ts, until_ts] (по start_time; since заменяет
    max_age_days), диапазон avg_rank_tier (только источник public — в pro/parsed
    этого поля нет). Дубликаты match_id отсекаются здесь (seen) и повторно при
    скачивании (по имени кэш-файла).
    """
    base_url = _OPENDOTA_ENDPOINTS[source]
    cutoff = since_ts if since_ts is not None else time.time() - max_age_days * 86400.0
    ids: List[int] = []
    seen = set()
    less_than: Optional[int] = None

    for page in range(1000):  # защита от бесконечной пагинации (~100k матчей)
        url = f"{base_url}?less_than_match_id={less_than}" if less_than else base_url
        req = urllib.request.Request(url, headers={"User-Agent": "DotaWardPrediction/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if not payload:
            break

        min_mid: Optional[int] = None
        reached_cutoff = False
        for row in payload:
            mid = row.get("match_id")
            if mid is None:
                continue
            mid = int(mid)
            min_mid = mid if min_mid is None else min(min_mid, mid)
            start_time = row.get("start_time")
            if start_time is not None:
                st = float(start_time)
                if until_ts is not None and st > until_ts:
                    continue  # слишком свежий — пропускаем, пагинация продолжается
                if st < cutoff:
                    reached_cutoff = True
                    continue
            if min_rank_tier is not None or max_rank_tier is not None:
                tier = row.get("avg_rank_tier")
                if tier is None:
                    continue  # без ранга (нерейтинг) — не подходит под MMR-фильтр
                if min_rank_tier is not None and int(tier) < min_rank_tier:
                    continue
                if max_rank_tier is not None and int(tier) > max_rank_tier:
                    continue
            if game_modes is not None and row.get("game_mode") not in game_modes:
                continue
            if lobby_types is not None and row.get("lobby_type") not in lobby_types:
                continue
            if mid in seen:
                continue
            seen.add(mid)
            ids.append(mid)
            if len(ids) >= limit:
                return ids

        if reached_cutoff or min_mid is None or min_mid == less_than:
            break
        less_than = min_mid
        if page_delay > 0:
            time.sleep(page_delay)

    return ids


def fetch_explorer_match_ids(limit: int,
                             since_ts: Optional[float] = None,
                             until_ts: Optional[float] = None,
                             min_rank_tier: Optional[int] = None,
                             max_rank_tier: Optional[int] = None,
                             game_modes: Optional[set] = None,
                             lobby_types: Optional[set] = None,
                             min_duration: int = 900) -> List[int]:
    """Получить до `limit` match_id из исторической таблицы `public_matches` через /api/explorer SQL."""
    conds = []
    if since_ts is not None:
        conds.append(f"start_time >= {int(since_ts)}")
    if until_ts is not None:
        conds.append(f"start_time <= {int(until_ts)}")
    if min_rank_tier is not None:
        conds.append(f"avg_rank_tier >= {int(min_rank_tier)}")
    if max_rank_tier is not None:
        conds.append(f"avg_rank_tier <= {int(max_rank_tier)}")
    if game_modes:
        vals = ", ".join(str(int(m)) for m in sorted(game_modes))
        conds.append(f"game_mode IN ({vals})")
    if lobby_types:
        vals = ", ".join(str(int(l)) for l in sorted(lobby_types))
        conds.append(f"lobby_type IN ({vals})")
    if min_duration and int(min_duration) > 0:
        conds.append(f"duration >= {int(min_duration)}")

    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    sql = (
        f"SELECT match_id FROM public_matches {where} "
        f"ORDER BY start_time DESC LIMIT {int(limit)}"
    )
    url = f"{_OPENDOTA_EXPLORER_URL}?sql={urllib.parse.quote(sql)}"
    req = urllib.request.Request(url, headers={"User-Agent": "DotaWardPrediction/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("err"):
        raise RuntimeError(f"OpenDota explorer error: {payload['err']}")

    ids: List[int] = []
    seen = set()
    for row in payload.get("rows") or []:
        mid = row.get("match_id")
        if mid is None:
            continue
        mid = int(mid)
        if mid not in seen:
            seen.add(mid)
            ids.append(mid)
    return ids


def _request_parse(match_id: int) -> None:
    """Попросить OpenDota распарсить матч (иначе replay_url ещё нет)."""
    req = urllib.request.Request(
        f"https://api.opendota.com/api/request/{match_id}",
        method="POST", headers={"User-Agent": "DotaWardPrediction/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30):
            pass
    except Exception:
        pass  # лимит/сеть — следующая попытка fetch всё равно проверит


def _parse_date(spec: str, end_of_day: bool) -> float:
    """YYYY-MM-DD -> unix timestamp (UTC); end_of_day=True — конец суток."""
    from datetime import datetime, timezone
    dt = datetime.strptime(spec, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    return dt.timestamp()


def _parse_shard(spec: str) -> Tuple[int, int]:
    parts = spec.split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Формат --shard: i/N (например, 0/2)")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise argparse.ArgumentTypeError("Требуется 0 <= i < N и N >= 1")
    return idx, total


def process_match(match_id: int, out_dir_str: str, keep_dem: bool = False,
                  compress: bool = True) -> Tuple[int, bool, str]:
    """Скачать, распарсить и закэшировать один матч. Возвращает (id, ok, status_line)."""
    import gem  # локальный импорт: gem нужен только при фактическом запуске

    out_dir = Path(out_dir_str)
    cache_path = out_dir / f"{match_id}.json.gz" if compress else out_dir / f"{match_id}.json"
    if cache_path.exists() or (out_dir / f"{match_id}.json").exists() \
            or (out_dir / f"{match_id}.json.gz").exists():
        return match_id, True, f"[cached] {match_id}: уже есть кэш"

    dem_path = out_dir / f"{match_id}.dem"
    t0 = time.monotonic()
    try:
        if not dem_path.exists():
            fetched = None
            last_exc = None
            # свежие паблики OpenDota ещё не парсил: запрашиваем парсинг и ждём
            for attempt in range(3):
                try:
                    fetched = gem.fetch_replay(match_id, str(out_dir))
                    break
                except ValueError as exc:
                    last_exc = exc
                    if "no replay_url" not in str(exc) or attempt == 2:
                        raise
                    _request_parse(match_id)
                    time.sleep(60)
            if fetched:
                dem_path = Path(fetched)
        if not dem_path.exists():
            return match_id, False, f"[skip]   {match_id}: реплей не скачался"

        match = gem.parse(str(dem_path))
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        raw = gem.to_json(match)
        if compress:
            import gzip
            tmp_path.write_bytes(gzip.compress(raw.encode("utf-8"), compresslevel=6))
        else:
            tmp_path.write_text(raw, encoding="utf-8")
        tmp_path.replace(cache_path)

        if not keep_dem and dem_path.exists():
            dem_path.unlink()

        dt = time.monotonic() - t0
        size_mb = cache_path.stat().st_size / (1024 * 1024)
        return match_id, True, f"[ok]     {match_id}: {cache_path.name} ({size_mb:.1f} МБ, {dt:.0f} с)"
    except Exception as exc:
        if not keep_dem and dem_path.exists():
            try:
                dem_path.unlink()
            except OSError:
                pass
        return match_id, False, f"[skip]   {match_id}: {exc!r}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Сбор и кэширование реплеев Dota 2")
    parser.add_argument("--source", choices=("pro", "parsed", "public", "explorer"), default="pro",
                        help="эндпоинт OpenDota (explorer — быстрый SQL по историческим датам; по умолчанию: pro)")
    parser.add_argument("--limit", type=int, default=20,
                        help="сколько матчей собрать (по умолчанию: 20)")
    parser.add_argument("--match-ids", type=int, nargs="+",
                        help="явный список match_id вместо запроса к OpenDota")
    parser.add_argument("--ids-file", default=None,
                        help="прочитать список match_id из файла (по одному в строке)")
    parser.add_argument("--dump-ids", default=None,
                        help="сохранить полученный список match_id в файл и выйти")
    parser.add_argument("--shard", type=_parse_shard, default=None,
                        help="обработать только долю i/N списка (например, 0/2 и 1/2 на двух ПК)")
    parser.add_argument("--out-dir", default="replays",
                        help="каталог для кэшей .json (по умолчанию: replays)")
    parser.add_argument("--max-age-days", type=float, default=12.0,
                        help="максимальный возраст матча в днях, если не задан --since")
    parser.add_argument("--since", default=None,
                        help="нижняя граница даты матча, YYYY-MM-DD (например, 2026-11-01)")
    parser.add_argument("--until", default=None,
                        help="верхняя граница даты матча, YYYY-MM-DD (например, 2026-12-15)")
    parser.add_argument("--min-rank-tier", type=int, default=None,
                        help="минимальный avg_rank_tier (только --source public; "
                             "5-6k MMR ~ Divine = 70-79)")
    parser.add_argument("--max-rank-tier", type=int, default=None,
                        help="максимальный avg_rank_tier (только --source public)")
    parser.add_argument("--game-mode", type=int, nargs="+", default=None,
                        help="допустимые game_mode (1=All Pick, 2=Captains Mode, "
                             "13=Limited Heroes, 19=event; только --source public)")
    parser.add_argument("--lobby-type", type=int, nargs="+", default=None,
                        help="допустимые lobby_type (7=ranked, 12=event; только --source public/explorer)")
    parser.add_argument("--min-duration", type=int, default=900,
                        help="минимальная длительность матча в секундах для --source explorer (по умолчанию: 900)")
    parser.add_argument("--workers", type=int, default=1,
                        help="число параллельных процессов парсинга (по умолчанию: 1)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="пауза между запуском задач в секундах (по умолчанию: 1.0)")
    parser.add_argument("--keep-dem", action="store_true",
                        help="не удалять сырой .dem после создания кэша")
    parser.add_argument("--no-compress", action="store_true",
                        help="писать plain .json вместо .json.gz (~30x больше)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    since_ts = _parse_date(args.since, end_of_day=False) if args.since else None
    until_ts = _parse_date(args.until, end_of_day=True) if args.until else None
    rank_filter = args.min_rank_tier is not None or args.max_rank_tier is not None
    if rank_filter and args.source not in ("public", "explorer") and not (args.match_ids or args.ids_file):
        print("ВНИМАНИЕ: avg_rank_tier есть только у --source public/explorer; "
              "фильтр MMR проигнорирован", flush=True)
        rank_filter = False

    if args.match_ids:
        match_ids = list(args.match_ids)
    elif args.ids_file:
        with open(args.ids_file, encoding="utf-8") as fh:
            match_ids = [int(line.strip()) for line in fh if line.strip() and not line.startswith("#")]
    elif args.source == "explorer" or (args.source == "public" and until_ts is not None):
        print("Запрос исторических матчей через OpenDota /api/explorer (SQL)...", flush=True)
        match_ids = fetch_explorer_match_ids(
            args.limit,
            since_ts=since_ts, until_ts=until_ts,
            min_rank_tier=args.min_rank_tier if rank_filter else None,
            max_rank_tier=args.max_rank_tier if rank_filter else None,
            game_modes=set(args.game_mode) if args.game_mode else None,
            lobby_types=set(args.lobby_type) if args.lobby_type else None,
            min_duration=args.min_duration,
        )
        print(f"Получено {len(match_ids)} match_id", flush=True)
    else:
        print(f"Запрос до {args.limit} матчей из OpenDota ({args.source})...", flush=True)
        match_ids = fetch_recent_match_ids(
            args.source, args.limit, args.max_age_days,
            since_ts=since_ts, until_ts=until_ts,
            min_rank_tier=args.min_rank_tier if rank_filter else None,
            max_rank_tier=args.max_rank_tier if rank_filter else None,
            game_modes=set(args.game_mode) if args.game_mode else None,
            lobby_types=set(args.lobby_type) if args.lobby_type else None)
        print(f"Получено {len(match_ids)} match_id", flush=True)

    if args.dump_ids:
        Path(args.dump_ids).write_text("\n".join(map(str, match_ids)) + "\n", encoding="utf-8")
        print(f"Сохранено {len(match_ids)} id в {args.dump_ids}")
        return 0

    if args.shard is not None:
        idx, total = args.shard
        match_ids = [mid for i, mid in enumerate(match_ids) if i % total == idx]
        print(f"Шард {idx}/{total}: {len(match_ids)} матчей", flush=True)

    if not match_ids:
        print("Нет матчей для обработки")
        return 1

    t_start = time.monotonic()
    ok = 0
    done = 0
    total_n = len(match_ids)

    if args.workers > 1:
        print(f"Запуск в {args.workers} воркеров (всего {total_n} матчей)...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = []
            for i, mid in enumerate(match_ids):
                futures.append(pool.submit(process_match, mid, str(out_dir), args.keep_dem, not args.no_compress))
                # Небольшой сдвиг старта первых воркеров, чтобы не бить одновременно в API
                if i < args.workers and args.delay > 0:
                    time.sleep(args.delay)
            for fut in as_completed(futures):
                _mid, success, msg = fut.result()
                done += 1
                if success:
                    ok += 1
                elapsed = (time.monotonic() - t_start) / 60.0
                print(f"[{done}/{total_n} | ok={ok} | {elapsed:.1f}м] {msg}", flush=True)
    else:
        for i, mid in enumerate(match_ids):
            _mid, success, msg = process_match(mid, str(out_dir), args.keep_dem, not args.no_compress)
            done += 1
            if success:
                ok += 1
            elapsed = (time.monotonic() - t_start) / 60.0
            print(f"[{done}/{total_n} | ok={ok} | {elapsed:.1f}м] {msg}", flush=True)
            if i + 1 < total_n and args.delay > 0:
                time.sleep(args.delay)

    total_min = (time.monotonic() - t_start) / 60.0
    print(f"\nГотово: {ok}/{total_n} матчей в {out_dir} за {total_min:.1f} мин", flush=True)
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
