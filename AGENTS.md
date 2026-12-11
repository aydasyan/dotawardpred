# Руководство для AI-агентов

## Обзор проекта

DotaWardPrediction — учебный ML-пайплайн на Python для предсказания зоны установки вражеского Observer Ward в Dota 2. Для каждого события `obs` в момент `T` код собирает снимок признаков из событий матча, отображает координаты варда в одну из 64 ячеек сетки 8×8 и обучает CatBoost-классификатор. Вероятности классов можно преобразовать в нормированную тепловую карту 8×8 с Gaussian blur для последующего отображения в UI.

Это локальный исследовательский код обучения и inference-функций, а не готовый сервис. В репозитории нет UI, HTTP/API-сервера, схемы live-интеграции, примеров реальных данных или процесса развёртывания.

Основная документация, docstring'и и комментарии написаны по-русски; сохраняйте этот язык при изменении проекта.

## Структура и поток данных

- `wardpred/config.py` — неизменяемый dataclass `WardConfig` и `DEFAULT_CONFIG`: размеры окон, сетка карты, нормализация координат, предметы вардов, фазы дня/ночи, landmarks и позиции башен. Здесь также перечислены поддерживаемые типы combatlog-событий.
- `wardpred/loader.py` — потоково читает один JSONL-файл матча в `MatchEvents`: пять основных DataFrame (`intervals`, `purchases`, `deaths`, `obs`, `buildings`) и опциональный `our_obs` (`Optional[pd.DataFrame] = None`). `match_id` равен имени файла без расширения. Используется `orjson`, а при его отсутствии — стандартный `json`.
- `wardpred/gem_loader.py` — адаптер gem-dota: `.dem` (через `gem.parse`, медленно) или кэш `.json`/`.json.gz` (`gem.to_json`, gzip ~30x) в `MatchEvents` (включая `our_obs` — наши Observer Wards без утечки). Колонка `visible` заполняется authoritative-видимостью реплея (`gem.hero_visibility_at`). Один матч раскрывается в ДВА MatchEvents (по перспективе каждой команды) с ОДИНАКОВЫМ `match_id` — это обязательное условие корректного группового разбиения. Координаты gem (0..32768) переводятся в world units вычитанием 16384 (`GEM_COORD_OFFSET`). Импорт `gem` локальный — пакет опционален для JSONL-пути.
- `wardpred/features.py` — строит снимки признаков: `build_snapshots` (для произвольных `(time, slot)` без привязки к `obs`, подходит для inference) и `build_match_features` (по одному снимку на каждое дедуплицированное `obs`-событие). Содержит `FEATURE_COLS` (54 live-совместимых признака: 7-минутный контекст 420 с, `proj_x`/`proj_y`/`proj_cell`, 7m-центроиды вардера/наших героев/видимых врагов/смертей, `dist_nearest_gate`, `alive_towers_mask`, `our_wards_active`, 64-битные маски `our_wards_cells_mask` и `deaths_7m_cells_mask` в `uint64`→`int64`; без replay-only покупок врага), преобразование `xy_to_cell`, rolling-окна и last-known-позиции. Итоговый DataFrame `build_match_features` имеет порядок колонок `FEATURE_COLS + ["cell", "ward_x", "ward_y", "match_id"]`.
- `wardpred/cache.py` — инкрементальный per-match кэш признаков `load_or_build_dataset` в `data/match_cache/<sig>/`, где `<sig>` зависит от `FEATURE_COLS` и `WardConfig`.
- `wardpred/model.py` — обучение основной Spatial `QuerySoftMax` модели (`CatBoostRanker` в быстром режиме `Newton`: `leaf_estimation_iterations=2`, `border_count=128`, `rsm=0.5`, `iterations=2000`, `model_type="spatial"` или 3-модельный ансамбль `SpatialWardEnsemble` при `ensemble=True` с out-of-fold приорами по `match_id`, динамическими живыми башнями, Twin Gate reachability и 8×8 масками) и опционального 64-классового классификатора (`model_type="multiclass"`), единый `predict_proba_matrix`, `load_model`, `predict_heatmap` / `proba_to_heatmap` / `evaluate_quality` / `evaluate_3way_split` (Top-1/3/5, near-miss, MRR, NDCG@3/5, `mean_cheb_err`/`mean_dist_units`, NLL, Brier score, ECE, baselines и разбивка `by_phase`), а также сохранение `top_features` и `eval_curves` в метаданных.
- `wardpred/__init__.py` — публично экспортирует конфигурацию, загрузчики, кэш (`load_or_build_dataset`, `config_signature`), построение признаков (`build_match_features`, `build_snapshots`) и `FEATURE_COLS`; функции модели импортируются из `wardpred.model`.
- `train.py` — CLI обучения: строит/дочитывает инкрементальный кэш (или `--cache` pickle), обучает модель (`--model-type spatial|multiclass`, `--ensemble`) и сохраняет артефакты (включая `train_seconds`, `top_features`, `eval_curves` и `metrics` с `mrr`/`ndcg3`/`ndcg5`/`mean_cheb_err`/`mean_dist_units`/`brier`/`ece`).
- `predict.py` — CLI inference: строит снэпшот для заданных `--time` и `--slot` через `build_snapshots`, поддерживает `.json.gz`/`.json`/`.dem`/`.jsonl` и одиночные/ансамблевые модели через `load_model`, выводит Top-K клеток и ASCII-тепловую карту 8×8 (опционально `--json-out`).
- `collect_dataset.py` — CLI сбора датасета: OpenDota API (`/api/proMatches`, `/api/parsedMatches`, `/api/publicMatches` и `/api/explorer` SQL для исторических дат) → `gem.fetch_replay` → `.json.gz` кэш (по умолчанию удаляет `.dem` после кэширования). Фильтры списка до скачивания: окно дат `--since/--until`, MMR `--min-rank-tier/--max-rank-tier` (`avg_rank_tier`; 5–6k MMR ≈ 70–79), режим `--game-mode/--lobby-type`, длительность `--min-duration`. Дубли не скачиваются: кэш `<match_id>.json[.gz]` проверяется перед скачиванием.
- `experiments.py` — A/B-матрица качества (`multiclass` и `Spatial` / `Ensemble3`), сравнение простых моделей (`--baselines`: `prior_trans`, `LogisticRegression`, `DecisionTree`, `MLP (64,32)`, `HistGradientBoosting`), `--cv` для k-fold GroupKFold (с `MRR` и `NDCG@5`), `--skip-matrix` и `--folds` для распределённого CV на нескольких ПК на общем инкрементальном кэше `data/match_cache/`.
- `analyze_errors.py` — post-hoc разбор ошибок на валидации (`spatial`, `SpatialWardEnsemble`, `multiclass`, либо готовая модель через `--model`/`--meta`): near-miss по Чебышёву, средняя ошибка (`mean_dist_units`), MRR, NDCG@5, NLL, Brier score, ECE, ошибки по фазам и `time_unseen`, топ пар «истина → предсказание».
- `report.py` и `reports/` — генератор аналитического отчёта (`01_learning_curves.png` .. `08_sample_heatmaps.png`, `report_summary.md`, `report_metrics.json`): сравнение 10 моделей, строгий 3-way split, CatBoost TreeSHAP, Ablation Study, Data Scaling и примеры тепловых карт.
- `build_note.py` — генератор полной пояснительной записки к проекту в `reports/` (`explanatory_note.md`, `Пояснительная_записка_DotaWardPrediction.docx` через Microsoft Word COM и экспорт `Пояснительная_записка_DotaWardPrediction.pdf`) на основе `reports/report_metrics.json` и графиков.
- `tests/test_smoke.py` — синтетический сквозной тест JSONL → загрузка → признаки, без обучения CatBoost.
- `tests/test_model.py` — синтетический тест весов классов, обучения, предсказания и тепловой карты.
- `requirements.txt` — единственный файл зависимостей и основной конфигурационный файл окружения.
- `README.md` — подробное описание фактического состояния, формата данных, запуска, inference, ограничений и главных правил защиты от утечек.

Поток обучения: `JSONL → load_match → MatchEvents` или `.dem/.json → load_match_gem → MatchEvents (×2 перспективы)`, далее `→ build_match_features → DataFrame → train_ward_classifier → ward_model.cbm + ward_model_meta.json`.

## Окружение, сборка и запуск

Проект не является устанавливаемым пакетом: `pyproject.toml`, `setup.py`, `setup.cfg` и lock-файл отсутствуют. Отдельной сборки нет; запуск выполняется из корня репозитория. В каталоге есть локальное `.venv`, команды README используют его Windows-интерпретатор.

Установка зависимостей в выбранное окружение:

```bash
python -m pip install -r requirements.txt
```

Заявлены минимальные, но не фиксированные версии: NumPy 1.24+, pandas 2.0+, SciPy 1.10+, scikit-learn 1.3+, CatBoost 1.2+, orjson 3.9+, gem-dota 0.14+ (опционально, только для пути через реплеи). Версия Python в requirements не закреплена.

Обучение по одному или нескольким файлам/glob-шаблонам (`.jsonl`, `.dem`, `.json`, `.json.gz`):

```bash
.venv\Scripts\python.exe train.py data\*.jsonl --workers 4
.venv\Scripts\python.exe train.py replays\*.json.gz --workers 4
.venv\Scripts\python.exe train.py data\matches\*.jsonl --model-out ward_model.cbm --meta-out ward_model_meta.json
```

Аргументы CLI:

- `matches` — список локальных файлов матчей или glob-шаблонов (необязателен при `--cache`);
- `--workers` — число процессов для сборки датасета, по умолчанию `1`; значения больше `1` включают `ProcessPoolExecutor`;
- `--rebuild-cache` — принудительно пересобрать per-match кэш признаков в `data/match_cache/`;
- `--model-type` — `spatial` (по умолчанию) или `multiclass`;
- `--ensemble` — обучить 3-модельный ансамбль глубин `d5`/`d6`/`d7` (`SpatialWardEnsemble`, файлы `<stem>_0..2.cbm`);
- `--model-out` — путь CatBoost-модели, по умолчанию `ward_model.cbm`;
- `--meta-out` — путь JSON-метаданных, по умолчанию `ward_model_meta.json`.

Ошибка обработки одного матча выводится как `[skip]`, а остальные файлы продолжают обрабатываться. Если нет входных путей или ни один матч не дал `obs`-снимков, команда завершается с ошибкой. Метаданные содержат использованные признаки, категориальные колонки, присутствующие классы, `best_iteration`, `train_seconds` и `metrics` (включая `by_phase`).

Для inference используйте CLI `predict.py <match> --time T --slot S` или программно `wardpred.features.build_snapshots` + `wardpred.model.load_model` + `wardpred.model.predict_heatmap(model, snap, meta=meta)`.

## Формат данных и модель

Загрузчик ожидает JSONL в стиле OpenDota/Clarity. Основные записи:

- `interval`: `time`/`game_time`, `slot`/`player_slot`, координаты, `gold`, `net_worth`/`networth`, `xp`, `hero_id`, необязательный `visible`;
- покупки: типы из `PURCHASE_EVENT_TYPES`, предметы из `obs_items` (`item_ward_observer` — имя в combatlog gem/OpenDota, плюс `item_observer_ward` и `item_ward_dispenser`);
- смерти: типы из `DEATH_EVENT_TYPES`;
- `obs`: время, слот и координаты установленного варда — источник целевой переменной;
- разрушения строений: типы из `BUILDING_EVENT_TYPES`.

Слоты `0..4` считаются Radiant, `5..9` — Dire. Если слот не указан явно, загрузчик пытается сопоставить имя героя с ранее встреченными interval-записями. Повреждённые JSON-строки пропускаются. Координаты вида сетки `0..127` переводятся в world units по эвристике из `loader.py`; уже мировые координаты сохраняются.

`xy_to_cell` использует row-major индексацию `0..63`: строка растёт по Y снизу вверх, колонка — по X слева направо; координаты за границами обрезаются к крайней ячейке. Целевые `obs` дедуплицируются по слоту, близкому времени и координатам в `features.py`.

В модели `team`, `hero_id`, `last_cell` — категориальные признаки. Разбиение train/validation выполняется только по `match_id` через `GroupShuffleSplit`, по умолчанию 20% матчей в validation. Используются `MultiClassOneVsAll`, sqrt-балансировка весов с ограничением и ранняя остановка. Классы, отсутствующие в train, удаляются из validation с предупреждением; при inference `model.classes_` необходим для правильного восстановления полной сетки 8×8. Тепловая карта сглаживается и нормализуется к сумме 1, если в ней есть ненулевая масса.

## Главный инвариант: отсутствие утечек

При любых изменениях загрузчика и признаков сохраняйте правила:

1. В снимок в момент `T` входят только данные с `time <= T`; границы rolling-окон включительны.
2. Целевой поток `obs` не используется как источник признаков. Признаки строятся из intervals, покупок, смертей и разрушений.
3. `last_x`, `last_y`, `time_unseen` рассчитываются по последним **видимым** interval-срезам. Если колонки `visible` нет, код предупреждает, что поток должен уже быть от лица наблюдателя; full-parse координаты врага создают утечку.
4. Не заменяйте групповое разбиение по матчам случайным разбиением строк: снимки одного матча не должны попадать одновременно в train и validation. Перспективы одного матча из `gem_loader.py` обязаны сохранять общий `match_id` — иначе одна и та же игра окажется по обе стороны разбиения.
5. Покупки врага из combatlog в признаки не включаются — все 54 признака совместимы с live-интеграцией.

## Калибровка и известные ограничения

Все зависимые от парсера и патча значения держите в `wardpred/config.py`, а не разносите по алгоритмам. Перед работой с реальными данными проверьте систему координат, landmarks, башни, фазы дня/ночи и длины окон.

Текущие координаты башен и landmarks извлечены entity-экстрактором (`extract_buildings.py`) и откалиброваны под patch **7.41** (целевая кампания сбора — 7.41f, окно 1.10–15.11.2026). Важно: в 7.42 мидовые T1/T2 сдвинуты к центру на ~260–360 ед. (проверено сравнением дампов 7.41 ↔ 7.42), остальные башни и landmarks совпадают. Для данных другого патча конфиг пересобирается: `python extract_buildings.py <replay.dem>`. Окна 60/120 с и радиус 1500 — конструктивные гиперпараметры, не калибровка патча. День/ночь (фаза 300 с) сверена с циклом gem.

## Стиль кода

- Python с аннотациями типов и `from __future__ import annotations`; конфигурация — frozen dataclass, потоки матча — dataclass.
- pandas DataFrame служат табличным контрактом между модулями; вычисления по возможности векторизованы через NumPy (`searchsorted`), а локальное геометрическое окно использует `deque`.
- Централизуйте новые признаки в `FEATURE_COLS` и сохраняйте канонический порядок выходных колонок. Категориальные признаки дополнительно отражайте в `CAT_FEATURES` и метаданных модели.
- Отсутствующие позиционные данные обычно преобразуются в маркер `-1.0`, а `time_unseen` ограничивается конфигурацией; не допускайте непредусмотренных NaN в итоговом векторе признаков.
- Приватные вспомогательные функции начинаются с `_`. Соблюдайте существующие русскоязычные docstring'и, четырёхпробельные отступы и компактные именованные параметры.
- Конфигурации линтера, форматтера, type-checker'а и pre-commit в репозитории нет. Не вводите новые зависимости или инструменты без необходимости.

## Тестирование

Канонические проверки — два самостоятельных скрипта с обычными `assert`, без тестового фреймворка и внешних данных:

```bash
.venv\Scripts\python.exe tests\test_smoke.py
.venv\Scripts\python.exe tests\test_model.py
```

Ожидаемые финальные строки — `SMOKE OK` и `MODEL SMOKE OK`. Первый тест быстро проверяет загрузку, нормализацию координат, дедупликацию, rolling-признаки (включая границу локального окна: событие ровно на T−60 остаётся, старше — нет), hero_id строго на момент T и отсутствие NaN. Второй обучает небольшую CatBoost-модель на синтетическом датасете и проверяет тепловую карту и `evaluate_quality` (радиусы значений, покрытие baseline'а последней позиции); он выводит журнал обучения и может выдавать предупреждения о редких классах. Тесты самостоятельно добавляют корень репозитория в `sys.path`.

`pytest` не объявлен зависимостью и не настроен. Для новых проверок следуйте существующему стилю: детерминированный генератор случайных чисел, синтетические данные, обычные `assert`, вызов тестовых функций из блока `__main__`. После изменения признаков обязательно проверяйте как временную границу `T`, так и групповое разбиение по матчам.

## Безопасность и развёртывание

Код работает с локальными JSONL и создаваемыми локально артефактами; сетевых вызовов, секретов, учётных данных и конфигурации окружения в проекте нет. Главный риск корректности — утечка невидимой игроку информации в признаки, описанная выше.

CI, контейнеризация, release-процесс и deployment-конфигурация отсутствуют. Результат запуска `train.py` — CatBoost-файл модели и JSON-метаданные; сохраняйте их вместе, поскольку метаданные описывают порядок признаков и присутствующие классы. Автоматического экспорта в приложение или UI не реализовано.
