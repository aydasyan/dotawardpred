"""Сборка датасета из матчей и обучение модели.

Входные файлы:
  * .jsonl — логи в стиле OpenDota/Clarity (loader.load_match);
  * .dem   — сырой реплей Source 2, парсится через gem-dota (медленно);
  * .json / .json.gz — кэш gem.to_json, загрузка за ~30 с (gem-dota).

Пути .dem/.json дают честный туман войны (authoritative-видимость из реплея)
и раскрываются в две перспективы на матч — см. wardpred/gem_loader.py.

Примеры:
    python train.py replays/*.json.gz --workers 4
    python train.py replays/*.json.gz --workers 4 --ensemble
    python train.py data/matches/*.jsonl --model-out ward_model.cbm
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from wardpred.cache import load_or_build_dataset
from wardpred.config import DEFAULT_CONFIG
from wardpred.model import (SpatialWardEnsemble, evaluate_quality, save_meta,
                            train_ward_classifier)


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучение предсказателя вардов")
    parser.add_argument("matches", nargs="*", help="jsonl/dem/json/json.gz-файлы или glob")
    parser.add_argument("--cache", default=None,
                        help="готовый pickle-кэш признаков (вместо парсинга matches)")
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="пересобрать per-match кэш признаков в data/match_cache/")
    parser.add_argument("--model-type", choices=("spatial", "multiclass"), default="spatial",
                        help="архитектура: spatial (QuerySoftMax, по умолчанию) или multiclass")
    parser.add_argument("--ensemble", action="store_true",
                        help="обучить 3-модельный ансамбль глубин d5/d6/d7 (для spatial)")
    parser.add_argument("--model-out", default="ward_model.cbm")
    parser.add_argument("--meta-out", default="ward_model_meta.json")
    parser.add_argument("--workers", type=int, default=1,
                        help="процессы для сборки датасета (1 = последовательно)")
    args = parser.parse_args()

    if args.cache:
        dataset = pd.read_pickle(args.cache)
        print(f"Загружен кэш признаков: {args.cache} ({len(dataset)} снэпшотов)")
    else:
        if not args.matches:
            raise SystemExit("Нет файлов для обработки (укажите matches или --cache)")
        dataset = load_or_build_dataset(
            args.matches, DEFAULT_CONFIG,
            workers=args.workers, rebuild=args.rebuild_cache, verbose=True)

    print(f"\nДатасет: {len(dataset)} снэпшотов, "
          f"{dataset['match_id'].nunique()} матчей, "
          f"{dataset['cell'].nunique()} непустых клеток из 64")
    print(dataset["cell"].value_counts().describe().to_string())

    t_train = time.monotonic()
    model, meta = train_ward_classifier(
        dataset, model_type=args.model_type, ensemble=args.ensemble)
    train_sec = time.monotonic() - t_train
    meta["train_seconds"] = round(train_sec, 1)
    print(f"Время обучения: {train_sec:.1f} с")

    metrics = evaluate_quality(model, dataset, meta=meta)
    meta["metrics"] = metrics
    if metrics.get("n_val"):
        print("\nКачество на отложенных матчах (n={n_val}, model={type}{ens}):".format(
            n_val=metrics["n_val"], type=args.model_type,
            ens="+ens3" if args.ensemble else ""))
        for k in (1, 3, 5):
            if f"top{k}" in metrics:
                print(f"  Top-{k}: модель {metrics[f'top{k}']:.3f} | "
                      f"частоты {metrics[f'frequency_top{k}']:.3f} | "
                      f"равномерно {metrics[f'uniform_top{k}']:.3f}")
        if "near_miss" in metrics:
            print(f"  Near (Chebyshev <= 1): {metrics['near_miss']:.3f} | "
                  f"NLL: {metrics.get('nll', float('nan')):.3f} | "
                  f"Brier: {metrics.get('brier', float('nan')):.3f} | "
                  f"ECE: {metrics.get('ece', float('nan')):.4f}")
        if "mrr" in metrics:
            dist_str = (f" | Ср. ошибка: {metrics['mean_cheb_err']:.2f} кл. "
                        f"({metrics['mean_dist_units']:.0f} u)"
                        if "mean_dist_units" in metrics else
                        f" | Ср. ошибка: {metrics.get('mean_cheb_err', float('nan')):.2f} кл.")
            print(f"  Ранжирование: MRR {metrics['mrr']:.3f} | "
                  f"NDCG@3 {metrics['ndcg3']:.3f} | NDCG@5 {metrics['ndcg5']:.3f}{dist_str}")
        if "last_position_top1" in metrics:
            print(f"  Baseline 'клетка последней позиции': "
                  f"{metrics['last_position_top1']:.3f} "
                  f"(покрытие {metrics['last_position_coverage']:.0%})")
        by_phase = metrics.get("by_phase") or {}
        if by_phase:
            print("  По фазам игры:")
            for phase_name in ("early", "mid", "late"):
                pm = by_phase.get(phase_name)
                if not pm:
                    continue
                parts = [f"n={pm['n_val']}"]
                if "top1" in pm:
                    parts.append(f"Top-1 {pm['top1']:.3f} (freq {pm['frequency_top1']:.3f})")
                if "top3" in pm:
                    parts.append(f"Top-3 {pm['top3']:.3f} (freq {pm['frequency_top3']:.3f})")
                if "near_miss" in pm:
                    parts.append(f"near {pm['near_miss']:.3f}")
                if "last_position_top1" in pm:
                    parts.append(f"last_pos {pm['last_position_top1']:.3f}")
                print(f"    {phase_name:5s}: " + " | ".join(parts))
        top_feats = meta.get("top_features") or []
        if top_feats:
            print("  Топ-10 признаков (PredictionValuesChange):")
            print("    " + ", ".join(
                f"{item['feature']} ({item['importance']:.1f}%)"
                for item in top_feats[:10]))

    if isinstance(model, SpatialWardEnsemble):
        meta["ensemble_files"] = model.save_model(args.model_out)
    else:
        model.save_model(args.model_out)
    save_meta(args.meta_out, meta)
    print(f"\nМодель: {args.model_out} (best_iteration={meta['best_iteration']})")
    print(f"Мета:   {args.meta_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
