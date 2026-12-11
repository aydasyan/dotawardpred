"""Генератор пояснительной записки к проекту DotaWardPrediction.

Формирует три файла в ``reports/`` на базе актуальных метрик из
``reports/report_metrics.json`` и графиков ``reports/01_*.png .. 08_*.png``:
  * ``reports/explanatory_note.md`` — полная пояснительная записка в Markdown + LaTeX;
  * ``reports/Пояснительная_записка_DotaWardPrediction.docx`` — оформленный Word-документ
    по академическим правилам (титульный лист, Times New Roman 14 пт, поля ГОСТ,
    сквозные рисунки с подписями, таблицы с повторением шапок, нумерация со 2-й стр.);
  * ``reports/Пояснительная_записка_DotaWardPrediction.pdf`` — экспорт из Word.

Запуск из корня репозитория:
    .venv\\Scripts\\python.exe -X utf8 build_note.py
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_DOCX_NAME = "Пояснительная_записка_DotaWardPrediction.docx"
DEFAULT_PDF_NAME = "Пояснительная_записка_DotaWardPrediction.pdf"
DEFAULT_MD_NAME = "explanatory_note.md"

# Зафиксированные результаты 5-fold GroupKFold CV (experiments.py --cv 5, 423 матча)
CV_5FOLD = {
    "n_matches": 423,
    "n_snapshots": 14562,
    "cv_seconds": 2474.3,
    "single": {
        "top1": "0.402 ± 0.010",
        "top3": "0.649 ± 0.010",
        "top5": "0.749",
        "near": "0.730",
        "mrr": "0.557",
        "ndcg5": "0.587",
        "nll": "2.006",
        "ece": "0.0223",
    },
    "ensemble3": {
        "top1": "0.405 ± 0.011",
        "top3": "0.652 ± 0.012",
        "top5": "0.750",
        "near": "0.733",
        "mrr": "0.559",
        "ndcg5": "0.589",
        "nll": "1.998",
        "ece": "0.0213",
    },
}

# Разбивка по фазам игры и времени невидимости (ward_model.cbm / analyze_errors.py, seed=2026, n=3011)
PHASE_ROWS = [
    ("early (< 10 мин)", 801, "0.416", "0.689", "0.803", "0.306", "0.121"),
    ("mid (10–25 мин)", 1091, "0.382", "0.616", "0.706", "0.236", "0.050"),
    ("late (≥ 25 мин)", 1119, "0.400", "0.618", "0.693", "0.228", "0.034"),
]

UNSEEN_ROWS = [
    ("0–5 с", 1015, "0.712", "0.949", "0.994"),
    ("5–15 с", 732, "0.303", "0.597", "0.779"),
    ("15–30 с", 500, "0.196", "0.412", "0.490"),
    ("30–60 с", 368, "0.163", "0.337", "0.413"),
    ("60–120 с", 181, "0.171", "0.337", "0.425"),
    ("120 с+", 215, "0.298", "0.581", "0.633"),
]

PVC_TOP10 = [
    ("eff_reach_ratio", "11.7%"),
    ("reach_ratio", "10.6%"),
    ("prior_trans", "8.9%"),
    ("time_unseen", "7.9%"),
    ("log_prior_tp", "5.6%"),
    ("log_prior_trans", "5.4%"),
    ("dist_proj", "5.2%"),
    ("prior_tp", "4.2%"),
    ("dist_our_team", "3.9%"),
    ("cell_dist_ally_tower", "2.6%"),
]


def _load_metrics(reports_dir: Path) -> Dict[str, Any]:
    path = reports_dir / "report_metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден {path}. Сначала выполните report.py для расчёта метрик и графиков."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_time(t: float) -> str:
    return f"{t:.1f} с"


def _fmt_row_comparison(r: Dict[str, Any]) -> List[str]:
    return [
        str(r["model"]),
        f"{r['top1']:.3f}",
        f"{r['top3']:.3f}",
        f"{r['top5']:.3f}",
        f"{r['near']:.3f}",
        f"{r['mrr']:.3f}",
        f"{r['ndcg5']:.3f}",
        f"{r['nll']:.3f}",
        f"{r['brier']:.3f}",
        f"{r['ece']:.4f}",
        _fmt_time(float(r["time_s"])),
    ]


def _md_table(headers: List[str], rows: List[List[str]], align_right_from: int = 1) -> str:
    aligns = [
        "---:" if i >= align_right_from else "---"
        for i in range(len(headers))
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _html_table(
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[str] | None = None,
    right_from: int = 1,
    highlight_last: bool = False,
) -> str:
    out = ['<table class="data-table">']
    out.append("<thead><tr>")
    for i, h in enumerate(headers):
        cls = ' class="num"' if i >= right_from else ""
        w = f' style="width:{col_widths[i]}"' if col_widths else ""
        out.append(f"<th{cls}{w}>{html.escape(h)}</th>")
    out.append("</tr></thead><tbody>")
    for idx, row in enumerate(rows):
        tr_cls = ' class="hl-row"' if (highlight_last and idx == len(rows) - 1) else ""
        out.append(f"<tr{tr_cls}>")
        for i, cell in enumerate(row):
            cls = ' class="num"' if i >= right_from else ""
            out.append(f"<td{cls}>{html.escape(cell)}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def _figure_html(img_name: str, number: int, caption: str) -> str:
    return (
        '<div class="fig-block">\n'
        f'  <p class="fig-img"><img src="{html.escape(img_name)}" alt="Рисунок {number}" /></p>\n'
        f'  <p class="fig-cap">Рисунок {number} — {html.escape(caption)}</p>\n'
        "</div>"
    )


def _formula_html(expr_html: str, num: str) -> str:
    return (
        '<table class="formula-table"><tr>'
        f'<td class="f-expr">{expr_html}</td>'
        f'<td class="f-num">({html.escape(num)})</td>'
        "</tr></table>"
    )


def build_markdown(metrics: Dict[str, Any]) -> str:
    comp_rows = [_fmt_row_comparison(r) for r in metrics["comparison"]]
    s3 = metrics["split_3way"]
    shap_rows = [[f"`{r['feature']}`", f"{r['mean_abs_shap']:.4f}"] for r in metrics["shap_top15"]]

    ab_base = metrics["ablation"][0]
    ab_rows = []
    for r in metrics["ablation"]:
        dt1 = (r["top1"] - ab_base["top1"]) * 100.0
        dnll = r["nll"] - ab_base["nll"]
        ab_rows.append([
            r["model"],
            f"{r['top1']:.3f}",
            f"{r['top3']:.3f}",
            f"{r['ndcg5']:.3f}",
            f"{r['nll']:.3f}",
            f"{dt1:+.2f} п.п." if r is not ab_base else "0.00 п.п.",
            f"{dnll:+.3f}" if r is not ab_base else "0.000",
        ])

    sc_rows = [
        [
            str(r["n_matches"]),
            str(r["n_snapshots"]),
            f"{r['top1']:.3f}",
            f"{r['top3']:.3f}",
            f"{r['ndcg5']:.3f}",
            f"{r['nll']:.3f}",
            f"{r['brier']:.3f}",
        ]
        for r in metrics["data_scaling"]
    ]

    sample_rows = [
        [
            r["match_id"],
            f"{r['time_min']:.1f} м",
            r["phase"],
            f"{r['time_unseen']} с",
            f"c{r['true_cell']}",
            f"c{r['pred_cell']}",
            f"#{r['rank']}",
            f"{r['p_true']:.3f}",
            str(r["cheb"]),
            f"{r['dist_u']} u",
        ]
        for r in metrics["sample_predictions"]
    ]

    cv_rows = [
        [
            "`Spatial QuerySoftMax` (Single `d6`)",
            CV_5FOLD["single"]["top1"],
            CV_5FOLD["single"]["top3"],
            CV_5FOLD["single"]["top5"],
            CV_5FOLD["single"]["near"],
            CV_5FOLD["single"]["mrr"],
            CV_5FOLD["single"]["ndcg5"],
            CV_5FOLD["single"]["nll"],
            CV_5FOLD["single"]["ece"],
            "—",
        ],
        [
            "`SpatialWardEnsemble` (Ens-3 `d5/d6/d7`)",
            CV_5FOLD["ensemble3"]["top1"],
            CV_5FOLD["ensemble3"]["top3"],
            CV_5FOLD["ensemble3"]["top5"],
            CV_5FOLD["ensemble3"]["near"],
            CV_5FOLD["ensemble3"]["mrr"],
            CV_5FOLD["ensemble3"]["ndcg5"],
            CV_5FOLD["ensemble3"]["nll"],
            CV_5FOLD["ensemble3"]["ece"],
            f"{CV_5FOLD['cv_seconds']:.1f} с (~41.2 мин)",
        ],
    ]

    phase_tbl = [
        [ph, str(n), t1, t3, nr, lp, fq]
        for ph, n, t1, t3, nr, lp, fq in PHASE_ROWS
    ]
    unseen_tbl = [[u, str(n), t1, t3, nr] for u, n, t1, t3, nr in UNSEEN_ROWS]
    pvc_tbl = [[f"`{f}`", imp] for f, imp in PVC_TOP10]

    parts = [
        "# Пояснительная записка к проекту DotaWardPrediction\n",
        "**Тема:** Прогнозирование зон установки Observer Ward в Dota 2 на основе контекстных данных последних 7 минут\n",
        "**Дисциплина:** «Основы машинного обучения» | **БГУИР, ФИТУ, кафедра систем управления** | Минск, 2026\n",
        "**Выполнил:** Ст. гр. `[XXXXXX]` `[Фамилия И. О.]`\n",
        "---",
        "## 1. Введение\n",
        "В соревновательных играх жанра MOBA (на примере Dota 2) контроль карты с помощью обзорных точек (*Observer Ward*) является ключевым элементом макростратегии. Наличие информации о вероятных позициях вражеских вардов позволяет эффективнее проводить девардинг (снятие обзора соперника с помощью *Sentry Ward*), выбирать маршруты гангов и снижать риск попадания в засады.\n",
        "В отличие от классических табличных задач, прямое прогнозирование 64 классов на основе глобального вектора признаков страдает от разреженности примеров в редких зонах карты и не использует явную пространственную геометрию между последней позицией героя-вардера и конкретной точкой на карте. В проекте **DotaWardPrediction** реализован полный воспроизводимый ML-пайплайн, переводящий задачу к **пространственному ранжированию кандидатов (Spatial Candidate-Scoring)** на сетке $8 \\times 8$ с функцией потерь `QuerySoftMax` поверх градиентного бустинга CatBoost.\n",
        "**Цель проекта:** разработка и экспериментальная валидация модели и программного комплекса прогнозирования зоны установки вражеского *Observer Ward* на основе 7-минутного (420 с) контекста наблюдаемой игровой ситуации без утечек скрытой информации тумана войны.\n",
        "**Архитектура программного комплекса:**",
        "- `wardpred/config.py` и `extract_buildings.py` — замороженный конфиг `WardConfig`, константы окон (60 с, 120 с, 420 с), геометрия сетки $8 \\times 8$ ($\\pm 8200$ u) и калибровка координат башен, Рошана, Мучителей и Twin Gates под patch 7.41.",
        "- `collect_dataset.py`, `wardpred/gem_loader.py` и `wardpred/loader.py` — сбор матчей через OpenDota API (`publicMatches`/`explorer`), парсинг реплеев через `gem-dota` в `.json.gz` и построение `MatchEvents` для **двух перспектив на матч** с authoritative-видимостью (`visible`) и общим `match_id`.",
        "- `wardpred/features.py` и `wardpred/cache.py` — построение **54 live-совместимых признаков** (`FEATURE_COLS`) с временным срезом строго $\\le T$, векторизацией через `np.searchsorted`, `deque`-окнами, 64-битными битовыми масками живых башен/наших вардов/смертей и инкрементальным кэшем `data/match_cache/<sig>/`.",
        "- `wardpred/model.py`, `train.py` и `predict.py` — обучение `CatBoostRanker` (`QuerySoftMax`, `Newton`), 3-модельного ансамбля `SpatialWardEnsemble`, расчёт out-of-fold байесовских приоров, генерация сглаженной тепловой карты $8 \\times 8$ и CLI для обучения и inference.",
        "- `experiments.py`, `analyze_errors.py`, `report.py`, `build_note.py` и `tests/` — A/B-эксперименты, сравнение с 8 базовыми и ML-моделями, 5-fold `GroupKFold` CV, post-hoc разбор ошибок, автоматическая генерация графиков (TreeSHAP, Ablation, Data Scaling, 3-way split) и синтетические unit/smoke-тесты.\n",
        "## 2. Формальная постановка задачи и математическая модель\n",
        "Карта Dota 2 в границах $[-8200, +8200]^2$ world units разбивается на регулярную сетку $8 \\times 8$ из $C = 64$ клеток. Для точки установки $(x, y)$ целевой класс $c \\in \\{0, \\dots, 63\\}$ вычисляется в row-major порядке:",
        "$$col = \\operatorname{clip}\\left(\\left\\lfloor\\frac{x - x_{\\min}}{\\Delta x}\\right\\rfloor, 0, 7\\right), \\quad row = \\operatorname{clip}\\left(\\left\\lfloor\\frac{y - y_{\\min}}{\\Delta y}\\right\\rfloor, 0, 7\\right), \\quad c = 8 \\cdot row + col$$",
        "Вместо независимого 64-классового классификатора для каждого снэпшота $i$ в момент $T$ строятся 64 пары $(i, c)$ с 59 признаками взаимодействия $z_{i,c}$ (прямые и эффективные через Twin Gates расстояния от последней/экстраполированной позиции вардера до центра клетки $c$, расстояния до 7-минутных центроидов, динамические расстояния до живых башен и 64-битные пространственные маски). Модель оценивает логит $s_{i,c} = f(z_{i,c})$, а вероятностное распределение по карте получается через `softmax` внутри запроса $i$:",
        "$$P(Y_i = c \\mid x_i) = \\frac{\\exp(s_{i,c})}{\\sum_{c'=0}^{63} \\exp(s_{i,c'})}, \\qquad \\mathcal{L}_{\\text{QuerySoftMax}} = -\\sum_{i=1}^{N} \\log P(Y_i = y_i \\mid x_i)$$",
        "Финальный ансамбль `SpatialWardEnsemble` объединяет три модели `CatBoostRanker` с различными глубинами и регуляризацией (`d6/l2=10`, `d5/l2=15`, `d7/l2=20`) в быстром режиме `Newton` (`leaf_estimation_iterations=2`, `border_count=128`, `rsm=0.5`, до 2000 итераций с `early_stopping_rounds=100`):",
        "$$\\bar{s}_{i,c} = \\frac{1}{3}\\sum_{m=1}^{3} f^{(m)}(z_{i,c})$$",
        "Для учёта позиционной асимметрии и переходов без переобучения используются иерархически сглаженные байесовские приоры (`p_all`, `p_team`, `p_tp`, `p_trans`), которые внутри `train` вычисляются строго **out-of-fold** (`5`-fold `GroupKFold` по `match_id`):",
        "$$p_{\\text{tp}}(c \\mid t, ph) = \\frac{N_{t,ph,c} + \\alpha \\cdot p_{\\text{team}}(c \\mid t)}{N_{t,ph} + \\alpha}, \\qquad p_{\\text{trans}}(c \\mid t, c_{\\text{last}}) = \\frac{N_{t,c_{\\text{last}},c} + \\alpha_{\\text{tr}} \\cdot p_{\\text{team}}(c \\mid t)}{N_{t,c_{\\text{last}}} + \\alpha_{\\text{tr}}}$$",
        "Эффективное расстояние до клетки учитывает телепортацию через парные порталы *Twin Gates* ($g_a, g_b$) со штрафом перемещения $\\delta_{\\text{gate}} = 1000$ u и индекс достижимости:",
        "$$d_{\\text{eff}}(L, c) = \\min\\Big(\\|L - c\\|_2,\\; \\min(\\|L - g_a\\|_2 + \\|g_b - c\\|_2,\\; \\|L - g_b\\|_2 + \\|g_a - c\\|_2) + 1000\\Big)$$",
        "$$\\text{eff\\_reach\\_ratio} = \\frac{d_{\\text{eff}}(L, c)}{350 \\cdot \\max(\\text{time\\_unseen}, 1) + 600}$$",
        "На этапе post-processing матрица вероятностей $8 \\times 8$ сглаживается гауссовым фильтром ($\\sigma = 0.8$) и нормируется на единицу (`proba_to_heatmap`).\n",
        "**Пять жёстких инвариантов защиты от утечек:**",
        "1. В снимок момента $T$ входят исключительно события с $t \\le T$.",
        "2. Целевой поток вражеских `obs` никогда не используется в качестве признаков; собственные варды наблюдателя (`our_obs`) отделены.",
        "3. Позиция и вектор движения вражеского саппорта вычисляются только по последним **видимым** срезам (`visible == True`).",
        "4. Разбиения `GroupShuffleSplit` и `GroupKFold` строятся исключительно по `match_id`, причём обе перспективы одного матча имеют общий идентификатор.",
        "5. Скрытые от наблюдателя покупки врага из combatlog не используются — все 54 признака снэпшота совместимы с live-интеграцией.\n",
        "## 3. Описание модулей программного комплекса\n",
        "- **`wardpred/config.py` и `extract_buildings.py`:** конфигурация `WardConfig` хранит длины окон (`60`, `120`, `420` с), время жизни варда (`360` с), радиус локальной активности (`1500` u), цикл дня/ночи (`300` с), границы карты ($\\pm 8200$), 6 ключевых landmarks и координаты 22 башен (откалибровано на patch `7.41`).",
        "- **`collect_dataset.py`, `wardpred/gem_loader.py` и `wardpred/loader.py`:** загрузка реплеев из OpenDota (`/api/proMatches`, `/api/parsedMatches`, `/api/publicMatches`, `/api/explorer` SQL) с фильтрами по датам, MMR, режиму игры и длительности, автоматической дедупликацией и конвертацией `.dem` → `.json.gz` (~30× сжатие). Адаптер `gem_loader.py` преобразует координаты `gem` вычитанием `16384` и извлекает authoritative-состояния тумана войны.",
        "- **`wardpred/features.py` и `wardpred/cache.py`:** функции `build_snapshots` и `build_match_features` формируют 54 признака и дедуплицируют повторные срабатывания диспенсера ($\\Delta t < 1$ с, $|\\Delta x|, |\\Delta y| < 1$). Кэш `cache.py` хранит готовые таблицы по матчам в `data/match_cache/<sig>/`, где `<sig>` зависит от `FEATURE_COLS` и параметров карты `WardConfig`.",
        "- **`wardpred/model.py`, `train.py` и `predict.py`:** обучение одиночной и ансамблевой моделей (`--model-type spatial|multiclass`, `--ensemble`), сохранение весов `.cbm` и JSON-метаданных (`priors`, `candidate_cols`, `eval_curves`, `top_features`, `metrics`), единый API `predict_proba_matrix` / `predict_heatmap` и CLI `predict.py`.",
        "- **`experiments.py`, `analyze_errors.py`, `report.py` и `build_note.py`:** полный бенчмарк с baseline-моделями, k-fold CV с поддержкой распределённого запуска `--folds`, анализ ошибок и автоматическая генерация графиков/записки.\n",
        "## 4. Экспериментальные исследования и анализ результатов\n",
        "### 4.1. Экспериментальный датасет\n",
        f"Для обучения и оценки использована выборка из **{CV_5FOLD['n_matches']} реальных матчей** Dota 2 (кампания patch **7.41f**, период `2026-10-01` – `2026-11-15`, ranked All Draft, рейтинг Divine 5–6k MMR, `avg_rank_tier 70–79`), дающая **{CV_5FOLD['n_snapshots']} снэпшотов** по 62 непустым клеткам из 64. Разбиение на отложенный holdout (`GroupShuffleSplit(seed=2026)`) формирует тестовую часть размером **3 011 снэпшотов**.\n",
        "### 4.2. Динамика обучения ансамбля\n",
        "Все три члена ансамбля (`d6`, `d5`, `d7`) демонстрируют плавную сходимость функции потерь `QuerySoftMax` без резкого переобучения (`best_iteration = 1946 / 1998 / 1856`, среднее `1933`). Время обучения полного ансамбля через `train.py` составляет `505.1 с` (~8.4 мин).\n",
        "![Динамика обучения Spatial QuerySoftMax](01_learning_curves.png)\n",
        "*Рисунок 1 — Динамика функции потерь QuerySoftMax на обучающей и валидационной выборках для трёх моделей ансамбля.*\n",
        "### 4.3. Сравнение 10 моделей и эвристик\n",
        "Ниже приведено сравнение `SpatialWardEnsemble` против одиночной модели, эвристик и классических/нейросетевых алгоритмов ML на одном и том же разбиении (`n_val = 3 011`):\n",
        _md_table(
            ["Модель / Baseline", "Top-1", "Top-3", "Top-5", "Near (≤1)", "MRR", "NDCG@5", "NLL", "Brier", "ECE", "Время"],
            comp_rows,
        ) + "\n",
        "*Примечание: для `Uniform (1/64)` детерминированный `argmax` равных вероятностей `1/64` выбирает клетку `c0`, в которой на тесте `0` вардов (`Top-1 = 0.000`), при теоретическом матожидании случайного угадывания `1/64 = 0.016`.*\n",
        "![Сравнение моделей](02_model_comparison.png)\n",
        "*Рисунок 2 — Сравнение 10 моделей и эвристик по метрикам Top-1, Top-3, NDCG@5 и NLL.*\n",
        "### 4.4. Строгий 3-частный сплит (70/15/15) и 5-fold GroupKFold CV\n",
        f"Для исключения переподбора early stopping под валидацию проведена проверка на **строгом 3-частном разбиении по `match_id`**: обучающая часть (`Train = {s3['n_train']}`), валидация ранней остановки (`Val ES = {s3['n_val_es']}`) и полностью нетронутый тест (`Untouched Test = {s3['n_test']}`):\n",
        f"- **Untouched Test:** `Top-1 = {s3['top1']:.3f}`, `Top-3 = {s3['top3']:.3f}`, `Top-5 = {s3['top5']:.3f}`, `Near (≤1) = {s3['near_miss']:.3f}`",
        f"- **Ранжирование и расстояние:** `MRR = {s3['mrr']:.3f}`, `NDCG@3 = {s3['ndcg3']:.3f}`, `NDCG@5 = {s3['ndcg5']:.3f}`, средняя ошибка `{s3['mean_cheb_err']:.2f}` кл. (`{s3['mean_dist_units']:.0f} u`)",
        f"- **Калибровка:** `NLL = {s3['nll']:.3f}`, `Brier = {s3['brier']:.3f}`, `ECE = {s3['ece']:.4f}`\n",
        "Устойчивость результатов по всем **423 матчам** подтверждена полной 5-fold `GroupKFold` кросс-валидацией:\n",
        _md_table(
            ["Конфигурация (5-fold CV)", "Top-1", "Top-3", "Top-5", "Near (≤1)", "MRR", "NDCG@5", "NLL", "ECE", "Время CV"],
            cv_rows,
        ) + "\n",
        "### 4.5. Калибровка вероятностей\n",
        "Модель выдаёт хорошо откалиброванные вероятности (`ECE = 0.0280` на holdout, `0.0213` на 5-fold CV и `0.0141` на Untouched Test), что критично для корректной визуализации тепловой карты и ранжирования потенциальных зон девардинга.\n",
        "![Калибровка вероятностей](03_calibration_curve.png)\n",
        "*Рисунок 3 — Кривые калибровки и показатели Brier score / ECE.*\n",
        "### 4.6. Важность признаков (CatBoost TreeSHAP и PredictionValuesChange)\n",
        "Совместный анализ через `TreeSHAP` и `PredictionValuesChange` подтверждает доминирующую роль физики перемещения (`eff_reach_ratio`, `reach_ratio`), координации с командой (`dist_our_team`), сглаженных байесовских приоров (`log_prior_tp`, `prior_trans`), геометрии Twin Gates (`cell_dist_gate`) и динамических живых башен (`cell_dist_ally_tower`, `cell_dist_enemy_tower`).\n",
        _md_table(["Признак (TreeSHAP Top-15)", "mean(|SHAP|)"], shap_rows) + "\n",
        _md_table(["Признак (PredictionValuesChange Top-10)", "Вклад"], pvc_tbl) + "\n",
        "![SHAP анализ важности признаков](04_shap_analysis.png)\n",
        "*Рисунок 4 — Топ-15 наиболее значимых признаков модели по значениям CatBoost TreeSHAP.*\n",
        "### 4.7. Ablation Study, Data Scaling и отклонённые гипотезы\n",
        "Исследование вклада групп признаков (`Spatial d6`, `1000 iter`) и кривая обучения по объёму выборки (`50 → 338` обучающих матчей):\n",
        _md_table(["Конфигурация Ablation", "Top-1", "Top-3", "NDCG@5", "NLL", "ΔTop-1", "ΔNLL"], ab_rows) + "\n",
        _md_table(["Матчей (train)", "Снэпшотов", "Top-1", "Top-3", "NDCG@5", "NLL", "Brier"], sc_rows, align_right_from=0) + "\n",
        "**Отклонённые гипотезы расширения пространства признаков (проверены на том же сплите):**",
        "1. **Разреженные иерархические OOF-приоры (`76` признаков, Single d6, 1500 iter):** добавление комбинаций `phase × last_cell`, `proj_cell` и `hero_id` снизило качество до `Top-1 = 0.387 | NLL = 2.066` против базовых 59 признаков (`Top-1 = 0.396 | NLL = 2.057`) из-за разреженности корзин.",
        "2. **Коллинеарные относительные LTR-признаки и базовые дистанции (`67` признаков, Ensemble3, 2000 iter):** дублирование z-score/ранговых признаков внутри запроса снизило `Top-1` с `0.398` до `0.389` при неизменном `NLL = 2.045`.\n",
        "![Ablation Study](05_ablation_study.png)\n",
        "*Рисунок 5 — Ablation Study: изменение Top-1 и NLL при отключении групп признаков.*\n",
        "![Масштабирование по данным](06_data_scaling_curve.png)\n",
        "*Рисунок 6 — Зависимость качества модели от количества обучающих матчей (50 → 338).*\n",
        "### 4.8. Post-hoc разбор ошибок и примеры тепловых карт\n",
        "Разбор на отложенной выборке (`seed=2026`, `n = 3 011`, общая средняя ошибка `1.09` кл. / `2704 u`, по промахам — `1.80` клетки по Чебышёву) показывает превосходство модели над эвристикой `last_position` во всех трёх фазах игры (+11..17 п.п.) и сильную зависимость точности от времени невидимости `time_unseen`:\n",
        _md_table(["Фаза игры", "n", "Top-1", "Top-3", "Near (≤1)", "last_pos", "freq"], phase_tbl) + "\n",
        _md_table(["Интервал time_unseen", "n", "Top-1", "Top-3", "Near (≤1)"], unseen_tbl) + "\n",
        "![Разбор ошибок](07_error_analysis.png)\n",
        "*Рисунок 7 — Точность модели по фазам игры и интервалам времени невидимости вражеского саппорта.*\n",
        "Случайная выборка из 20 тестовых прогнозов и примеры итоговых тепловых карт $8 \\times 8$:\n",
        _md_table(["Match", "Время", "Фаза", "Unseen", "Истина", "Топ-1", "Ранг", "p(истины)", "Чеб.", "Дист."], sample_rows) + "\n",
        "![Примеры тепловых карт](08_sample_heatmaps.png)\n",
        "*Рисунок 8 — Примеры предсказанных вероятностных тепловых карт 8×8 на тестовой выборке.*\n",
        "## 5. Заключение\n",
        f"В рамках проекта разработан, протестирован и воспроизводимо задокументирован ML-пайплайн **DotaWardPrediction** для прогнозирования зон установки *Observer Ward* в Dota 2. Переход к пространственному ранжированию кандидатов (`QuerySoftMax`) с 7-минутным контекстом, учётом Twin Gates, динамических башен и out-of-fold приоров позволил превзойти все 8 базовых и классических моделей ML, достигнув на 5-fold CV по 423 матчам **`Top-1 = {CV_5FOLD['ensemble3']['top1']}`**, **`Top-3 = {CV_5FOLD['ensemble3']['top3']}`**, **`Top-5 = {CV_5FOLD['ensemble3']['top5']}`**, **`Near (≤1) = {CV_5FOLD['ensemble3']['near']}`**, **`MRR = {CV_5FOLD['ensemble3']['mrr']}`**, **`NDCG@5 = {CV_5FOLD['ensemble3']['ndcg5']}`** и калиброванного **`ECE = {CV_5FOLD['ensemble3']['ece']}`**.\n",
        "**Направления дальнейшего развития:** интеграция модели с live-потоком событий матча (Game State Integration / live-парсер) и пользовательским оверлеем, расширение обучающей выборки за пределы 423 матчей и периодическая перекалибровка координат башен при выходе новых игровых патчей через `extract_buildings.py`.\n",
        "## 6. Список использованных источников\n",
        "1. Prokhorenkova L., Gusev G., Vorobev A., Dorogush A. V., Gulin A. CatBoost: unbiased boosting with categorical features // Advances in Neural Information Processing Systems (NeurIPS). — 2018. — Vol. 31.\n",
        "2. CatBoost Documentation — Ranking Objectives (`QuerySoftMax`) and Fast Newton Leaf Estimation [Электронный ресурс]. — Режим доступа: https://catboost.ai/docs/ .\n",
        "3. Lundberg S. M., Erion G., Chen H., et al. From local explanations to global understanding with explainable AI for trees (`TreeSHAP`) // Nature Machine Intelligence. — 2020. — Vol. 2. — P. 56–67.\n",
        "4. OpenDota API & Explorer Documentation [Электронный ресурс]. — Режим доступа: https://docs.opendota.com/ .\n",
        "5. gem-dota — Dota 2 Replay Parser & Authoritative Fog-of-War Visibility Toolkit [Электронный ресурс]. — Режим доступа: https://pypi.org/project/gem-dota/ .\n",
    ]
    return "\n".join(parts) + "\n"


def build_word_html(metrics: Dict[str, Any]) -> str:
    comp_rows = [_fmt_row_comparison(r) for r in metrics["comparison"]]
    s3 = metrics["split_3way"]
    shap_rows = [[r["feature"], f"{r['mean_abs_shap']:.4f}"] for r in metrics["shap_top15"]]

    ab_base = metrics["ablation"][0]
    ab_rows = []
    for r in metrics["ablation"]:
        dt1 = (r["top1"] - ab_base["top1"]) * 100.0
        dnll = r["nll"] - ab_base["nll"]
        ab_rows.append([
            r["model"],
            f"{r['top1']:.3f}",
            f"{r['top3']:.3f}",
            f"{r['ndcg5']:.3f}",
            f"{r['nll']:.3f}",
            f"{dt1:+.2f} п.п." if r is not ab_base else "0.00 п.п.",
            f"{dnll:+.3f}" if r is not ab_base else "0.000",
        ])

    sc_rows = [
        [
            str(r["n_matches"]),
            str(r["n_snapshots"]),
            f"{r['top1']:.3f}",
            f"{r['top3']:.3f}",
            f"{r['ndcg5']:.3f}",
            f"{r['nll']:.3f}",
            f"{r['brier']:.3f}",
        ]
        for r in metrics["data_scaling"]
    ]

    sample_rows = [
        [
            r["match_id"],
            f"{r['time_min']:.1f} м",
            r["phase"],
            f"{r['time_unseen']} с",
            f"c{r['true_cell']}",
            f"c{r['pred_cell']}",
            f"#{r['rank']}",
            f"{r['p_true']:.3f}",
            str(r["cheb"]),
            f"{r['dist_u']} u",
        ]
        for r in metrics["sample_predictions"]
    ]

    cv_rows = [
        [
            "Spatial QuerySoftMax (Single d6)",
            CV_5FOLD["single"]["top1"],
            CV_5FOLD["single"]["top3"],
            CV_5FOLD["single"]["top5"],
            CV_5FOLD["single"]["near"],
            CV_5FOLD["single"]["mrr"],
            CV_5FOLD["single"]["ndcg5"],
            CV_5FOLD["single"]["nll"],
            CV_5FOLD["single"]["ece"],
            "—",
        ],
        [
            "SpatialWardEnsemble (Ens-3 d5/d6/d7)",
            CV_5FOLD["ensemble3"]["top1"],
            CV_5FOLD["ensemble3"]["top3"],
            CV_5FOLD["ensemble3"]["top5"],
            CV_5FOLD["ensemble3"]["near"],
            CV_5FOLD["ensemble3"]["mrr"],
            CV_5FOLD["ensemble3"]["ndcg5"],
            CV_5FOLD["ensemble3"]["nll"],
            CV_5FOLD["ensemble3"]["ece"],
            f"{CV_5FOLD['cv_seconds']:.1f} с (~41.2 мин)",
        ],
    ]

    phase_tbl = [[ph, str(n), t1, t3, nr, lp, fq] for ph, n, t1, t3, nr, lp, fq in PHASE_ROWS]
    unseen_tbl = [[u, str(n), t1, t3, nr] for u, n, t1, t3, nr in UNSEEN_ROWS]
    pvc_tbl = [[f, imp] for f, imp in PVC_TOP10]

    css = """
    @page Section1 {
      size: A4 portrait;
      margin: 2.0cm 1.5cm 2.0cm 3.0cm;
      mso-title-page: yes;
    }
    div.Section1 { page: Section1; }
    body {
      font-family: "Times New Roman", serif;
      font-size: 14pt;
      line-height: 150%;
      color: #000000;
    }
    p.body-p {
      text-align: justify;
      text-indent: 1.25cm;
      margin: 0 0 4pt 0;
      line-height: 145%;
    }
    p.noindent-p {
      text-align: justify;
      text-indent: 0;
      margin: 0 0 6pt 0;
      line-height: 150%;
    }
    p.note-p {
      text-align: justify;
      text-indent: 0;
      font-size: 11pt;
      line-height: 130%;
      margin: 4pt 0 8pt 0;
    }
    ul, ol {
      margin: 2pt 0 6pt 1.25cm;
      padding-left: 14pt;
      line-height: 140%;
    }
    li {
      text-align: justify;
      margin-bottom: 2pt;
    }
    ol.refs {
      margin: 2pt 0 4pt 0.8cm;
      line-height: 130%;
      font-size: 13pt;
    }
    h1 {
      font-family: "Times New Roman", serif;
      font-size: 15pt;
      font-weight: bold;
      text-align: center;
      text-transform: uppercase;
      margin: 14pt 0 8pt 0;
      page-break-after: avoid;
      break-after: avoid;
    }
    h2 {
      font-family: "Times New Roman", serif;
      font-size: 14pt;
      font-weight: bold;
      text-align: left;
      text-indent: 0;
      margin: 10pt 0 5pt 0;
      page-break-after: avoid;
      break-after: avoid;
    }
    p.caption-tbl {
      font-size: 12pt;
      font-weight: bold;
      text-indent: 0;
      margin: 8pt 0 3pt 0;
      page-break-after: avoid;
      break-after: avoid;
    }
    table.data-table {
      width: 100%;
      border-collapse: collapse;
      margin: 2pt 0 8pt 0;
      font-size: 9.5pt;
      line-height: 115%;
    }
    table.data-table th, table.data-table td {
      border: 0.75pt solid #444444;
      padding: 3pt 4pt;
      vertical-align: middle;
    }
    table.data-table th {
      background-color: #e9eef5;
      font-weight: bold;
      text-align: left;
    }
    table.data-table th.num, table.data-table td.num {
      text-align: right;
    }
    table.data-table tr.hl-row td {
      font-weight: bold;
      background-color: #f4f7fb;
    }
    table.formula-table {
      width: 100%;
      border-collapse: collapse;
      margin: 6pt 0 8pt 0;
    }
    table.formula-table td {
      border: none;
      padding: 2pt 4pt;
    }
    td.f-expr {
      text-align: center;
      font-family: "Cambria Math", "Times New Roman", serif;
      font-size: 13pt;
      width: 90%;
    }
    td.f-num {
      text-align: right;
      font-size: 13pt;
      width: 10%;
    }
    div.fig-block {
      margin: 8pt 0 10pt 0;
      page-break-inside: avoid;
      break-inside: avoid;
    }
    p.fig-img {
      text-align: center;
      text-indent: 0;
      margin: 0 0 4pt 0;
      page-break-after: avoid;
      break-after: avoid;
    }
    p.fig-cap {
      text-align: center;
      text-indent: 0;
      font-size: 12pt;
      font-style: italic;
      margin: 0;
    }
    .title-center {
      text-align: center;
      text-indent: 0;
      line-height: 135%;
      margin: 0;
    }
    .title-author {
      text-align: left;
      text-indent: 0;
      margin: 0;
      line-height: 135%;
    }
    .page-break {
      page-break-before: always;
      break-before: page;
    }
    code {
      font-family: "Consolas", "Courier New", monospace;
      font-size: 11.5pt;
    }
    """

    title_page = f"""
    <div class="Section1">
      <p class="title-center" style="font-size:14pt;">Министерство образования Республики Беларусь</p>
      <p class="title-center" style="font-size:13pt; margin-top:4pt;">Учреждение образования</p>
      <p class="title-center" style="font-size:14pt; font-weight:bold;">БЕЛОРУССКИЙ ГОСУДАРСТВЕННЫЙ УНИВЕРСИТЕТ<br/>ИНФОРМАТИКИ И РАДИОЭЛЕКТРОНИКИ</p>
      <p class="title-center" style="font-size:13pt; margin-top:26pt;">Факультет информационных технологий и управления</p>
      <p class="title-center" style="font-size:13pt; margin-top:4pt;">Кафедра систем управления</p>
      <p class="title-center" style="font-size:14pt; margin-top:28pt;">Дисциплина: «Основы машинного обучения»</p>

      <p class="title-center" style="font-size:15pt; margin-top:70pt;">Пояснительная записка к проекту</p>
      <p class="title-center" style="font-size:14pt; margin-top:10pt;">На тему</p>
      <p class="title-center" style="font-size:15pt; font-weight:bold; margin-top:10pt;">
        Прогнозирование зон установки Observer Ward в Dota 2<br/>
        на основе контекстных данных последних 7 минут
      </p>

      <p class="title-author" style="font-size:14pt; margin-top:145pt;">
        Выполнил:<br/>
        Ст. гр. [XXXXXX]<br/>
        [Фамилия И. О.]
      </p>

      <p class="title-center" style="font-size:14pt; margin-top:76pt;">Минск 2026</p>
      <div class="page-break"></div>
    """

    body_sections = f"""
      <h1>Введение</h1>
      <p class="body-p">
        В командных стратегических дисциплинах реального времени (MOBA), в частности в Dota 2,
        информационный контроль карты с помощью обзорных точек (<i>Observer Ward</i>) является одним из
        ключевых факторов победы. Своевременное прогнозирование зоны установки вражеского варда позволяет
        сократить затраты на разведку, повысить результативность девардинга (<i>Sentry Ward</i>), а также
        точнее оценивать безопасные маршруты перемещения героев по карте.
      </p>
      <p class="body-p">
        Стандартная многоклассовая классификация на 64 клетки сетки карты испытывает трудности при малом
        числе примеров в редких зонах и не учитывает напрямую расстояние от наблюдаемого положения героя-вардера
        до каждой ячейки-кандидата. В проекте <b>DotaWardPrediction</b> реализован модульный ML-конвейер,
        переводящий задачу к пространственному ранжированию кандидатов (<i>Spatial Candidate-Scoring</i>) с
        функцией потерь <code>QuerySoftMax</code> поверх градиентного бустинга CatBoost и 7-минутным контекстом (420 с).
      </p>
      <p class="body-p">
        <b>Целью проекта</b> является разработка и всесторонняя экспериментальная проверка воспроизводимой
        модели и программного комплекса предсказания вероятностного распределения установки вражеского
        <i>Observer Ward</i> на сетке 8&times;8 без утечек скрытой информации тумана войны.
      </p>

      <h2>Архитектура программного комплекса</h2>
      <p class="body-p">
        Система построена по модульному принципу разделения ответственности и включает пять функциональных слоёв:
      </p>
      <ul>
        <li><b>Слой конфигурации и калибровки карты</b> (<code>wardpred/config.py</code>, <code>extract_buildings.py</code>) — константы окон (60 с, 120 с, 420 с), сетка 8&times;8 (&plusmn;8200 world units), landmarks (Рошан, Мучители, Twin Gates) и координаты 22 башен patch 7.41.</li>
        <li><b>Слой сбора данных и адаптации реплеев</b> (<code>collect_dataset.py</code>, <code>cache_parse.py</code>, <code>wardpred/gem_loader.py</code>, <code>wardpred/loader.py</code>) — выгрузка матчей из OpenDota API (<code>publicMatches</code>/<code>explorer</code>), парсинг <code>.dem</code> в сжатый кэш <code>.json.gz</code> и генерация <code>MatchEvents</code> для обеих перспектив матча с authoritative-видимостью.</li>
        <li><b>Слой инженерии признаков и кэширования</b> (<code>wardpred/features.py</code>, <code>wardpred/cache.py</code>) — построение 54 live-совместимых признаков <code>FEATURE_COLS</code>, векторные расчёты по <code>np.searchsorted</code>, геометрические окна <code>deque</code>, 64-битные битовые маски и инкрементальный кэш <code>data/match_cache/&lt;sig&gt;/</code>.</li>
        <li><b>Слой модели и inference</b> (<code>wardpred/model.py</code>, <code>train.py</code>, <code>predict.py</code>) — обучение <code>CatBoostRanker</code> (<code>QuerySoftMax</code>, шаг Ньютона) и ансамбля <code>SpatialWardEnsemble</code>, out-of-fold байесовские приоры, сглаженная тепловая карта 8&times;8 и CLI прогнозирования.</li>
        <li><b>Слой валидации, анализа и отчётности</b> (<code>experiments.py</code>, <code>analyze_errors.py</code>, <code>report.py</code>, <code>build_note.py</code>, <code>tests/</code>) — сравнение с 8 базовыми и ML-моделями, 5-fold <code>GroupKFold</code> CV, post-hoc разбор ошибок, TreeSHAP, Ablation Study, Data Scaling и синтетические тесты.</li>
      </ul>

      <h1>Формальная постановка задачи и математическая модель</h1>
      <p class="body-p">
        Игровая карта в границах [x<sub>min</sub>, x<sub>max</sub>]&nbsp;&times;&nbsp;[y<sub>min</sub>, y<sub>max</sub>] = [&minus;8200, +8200]&sup2;
        world units дискретизируется в регулярную сетку 8&times;8 (C = 64 ячейки со стороной 2050 u).
        Отображение координат варда (x, y) в индекс класса c &isin; {{0, &hellip;, 63}} выполняется в порядке row-major:
      </p>
      {_formula_html("col = clip(&lfloor;(x &minus; x<sub>min</sub>) / &Delta;x&rfloor;, 0, 7), &nbsp;&nbsp; row = clip(&lfloor;(y &minus; y<sub>min</sub>) / &Delta;y&rfloor;, 0, 7), &nbsp;&nbsp; c = 8&middot;row + col", "1")}

      <p class="body-p">
        Для каждого снэпшота i в момент времени T формируется вектор наблюдаемых признаков длиной 54,
        после чего снэпшот разворачивается в 64 пары-кандидата (i, c) с вектором взаимодействия z<sub>i,c</sub>
        размерности 59. Градиентный бустинг предсказывает логит-оценки s<sub>i,c</sub> = f(z<sub>i,c</sub>),
        а вероятности по клеткам карты получаются нормировкой softmax внутри запроса i при минимизации потерь <code>QuerySoftMax</code>:
      </p>
      {_formula_html("P(Y<sub>i</sub> = c | x<sub>i</sub>) = exp(s<sub>i,c</sub>) / &Sigma;<sub>c'=0..63</sub> exp(s<sub>i,c'</sub>), &nbsp;&nbsp;&nbsp; L = &minus;&Sigma;<sub>i=1..N</sub> log P(Y<sub>i</sub> = y<sub>i</sub> | x<sub>i</sub>)", "2")}

      <p class="body-p">
        Финальный ансамбль <code>SpatialWardEnsemble</code> усредняет логиты трёх ранжирующих моделей CatBoost с разными
        глубинами и L2-регуляризацией (depth=6 / &lambda;=10, depth=5 / &lambda;=15, depth=7 / &lambda;=20),
        обучаемых с шагом Ньютона (<code>leaf_estimation_method="Newton"</code>, 2 итерации, <code>border_count=128</code>,
        <code>rsm=0.5</code>, до 2000 деревьев с ранней остановкой <code>early_stopping_rounds=100</code>):
      </p>
      {_formula_html("s&#772;<sub>i,c</sub> = (1 / 3) &middot; &Sigma;<sub>m=1..3</sub> f<sup>(m)</sup>(z<sub>i,c</sub>)", "3")}

      <p class="body-p">
        Для учёта позиционных предпочтений команд и фаз игры применяются иерархически сглаженные байесовские приоры
        p<sub>all</sub>, p<sub>team</sub>, p<sub>tp</sub> и p<sub>trans</sub> (параметры сглаживания &alpha; = 12, &alpha;<sub>tr</sub> = 20).
        Внутри обучающей выборки приоры рассчитываются строго <b>out-of-fold</b> (5-fold <code>GroupKFold</code> по <code>match_id</code>),
        что полностью исключает утечку целевого кодирования:
      </p>
      {_formula_html("p<sub>tp</sub>(c | t, ph) = (N<sub>t,ph,c</sub> + &alpha;&middot;p<sub>team</sub>(c | t)) / (N<sub>t,ph</sub> + &alpha;), &nbsp;&nbsp; p<sub>trans</sub>(c | t, c<sub>last</sub>) = (N<sub>t,c<sub>last</sub>,c</sub> + &alpha;<sub>tr</sub>&middot;p<sub>team</sub>(c | t)) / (N<sub>t,c<sub>last</sub></sub> + &alpha;<sub>tr</sub>)", "4")}

      <p class="body-p">
        Ключевые пространственные признаки учитывают возможность быстрого переброса саппорта через парные порталы
        <i>Twin Gates</i> (g<sub>a</sub>, g<sub>b</sub>) со штрафом перехода 1000 u (&approx;3 с) и долю достижимости клетки:
      </p>
      {_formula_html("d<sub>eff</sub>(L, c) = min(&Vert;L &minus; c&Vert;<sub>2</sub>, &nbsp; min(&Vert;L &minus; g<sub>a</sub>&Vert;<sub>2</sub> + &Vert;g<sub>b</sub> &minus; c&Vert;<sub>2</sub>, &nbsp; &Vert;L &minus; g<sub>b</sub>&Vert;<sub>2</sub> + &Vert;g<sub>a</sub> &minus; c&Vert;<sub>2</sub>) + 1000)", "5")}
      {_formula_html("eff_reach_ratio = d<sub>eff</sub>(L, c) / (350 &middot; max(time_unseen, 1) + 600)", "6")}

      <p class="body-p">
        Для визуализации в пользовательском интерфейсе матрица вероятностей 8&times;8 дополнительно сглаживается
        фильтром Гаусса (&sigma; = 0.8) и нормируется на сумму 1. Вся система подчинена пяти жёстким инвариантам
        отсутствия утечек данных:
      </p>
      <ol>
        <li>В любой снимок момента времени T допускаются только события с t &le; T.</li>
        <li>Целевой поток вражеских <i>Observer Ward</i> (<code>obs</code>) полностью изолирован от признаков; собственные варды наблюдателя вынесены в отдельный поток <code>our_obs</code>.</li>
        <li>Последняя позиция <code>last_x/last_y</code>, экстраполяция <code>proj_x/proj_y</code> и время <code>time_unseen</code> рассчитываются исключительно по срезам с флагом <code>visible = True</code>.</li>
        <li>Любое разбиение на train/val/test и кросс-валидация выполняются строго по <code>match_id</code>; обе перспективы одного матча сохраняют общий идентификатор.</li>
        <li>Недоступные в реальном времени покупки врага из combatlog исключены; все 54 признака совместимы с live-интеграцией.</li>
      </ol>

      <h1>Описание модулей программного комплекса</h1>
      <p class="body-p">
        Модуль <b><code>wardpred/config.py</code></b> объединяет параметры всех алгоритмов в неизменяемый dataclass
        <code>WardConfig</code>: короткое окно 60 с, окно покупок 120 с, расширенный контекст 420 с, время жизни варда 360 с,
        радиус локальной активности 1500 u, горизонт экстраполяции 15 с, параметры сетки 8&times;8 и координаты стационарных
        объектов карты. Вспомогательный скрипт <code>extract_buildings.py</code> извлекает точные координаты башен напрямую
        из entity-потока реплея — сравнение дампов показало сдвиг мидовых башен T1/T2 на 260–360 u в патче 7.42, поэтому
        конфигурация откалибрована под целевой патч <b>7.41</b>.
      </p>
      <p class="body-p">
        Модули <b><code>collect_dataset.py</code></b> и <b><code>wardpred/gem_loader.py</code></b> реализуют полный цикл
        подготовки реальных матчей. Скрипт <code>collect_dataset.py</code> запрашивает списки матчей у OpenDota API (включая
        исторические SQL-запросы <code>/api/explorer</code> с фильтрацией по датам, рангу <code>avg_rank_tier</code>, режиму
        и длительности), загружает реплеи и сохраняет их в <code>.json.gz</code>, сжимая размер одного матча со ~150 МБ до ~5 МБ.
        Адаптер <code>gem_loader.py</code> сдвигает координаты парсера на &minus;16384 и извлекает authoritative-видимость
        героев для каждой из двух перспектив команды.
      </p>
      <p class="body-p">
        Модуль <b><code>wardpred/features.py</code></b> и кэш <b><code>wardpred/cache.py</code></b> преобразуют потоки событий
        в снэпшоты <code>FEATURE_COLS</code>. Для ускорения вычислений подсчёт событий в скользящих окнах выполняется векторно
        через <code>np.searchsorted</code>, геометрические окна поддерживаются структурой <code>deque</code> за амортизированное
        O(1), а 64-битные карты присутствия наших активных вардов и смертей за последние 7 минут упаковываются в целочисленные
        битовые маски (<code>our_wards_cells_mask</code>, <code>deaths_7m_cells_mask</code>). Модуль <code>cache.py</code> кэширует
        обработанные матчи по хэш-сигнатуре признаков и конфига <code>config_signature</code>.
      </p>
      <p class="body-p">
        Модуль <b><code>wardpred/model.py</code></b>, CLI обучения <b><code>train.py</code></b> и CLI инференса
        <b><code>predict.py</code></b> обеспечивают обучение одиночной и ансамблевой моделей, единый интерфейс вероятностей
        <code>predict_proba_matrix</code>, оценку метрик точности, ранжирования и калибровки (<code>evaluate_quality</code>,
        <code>evaluate_3way_split</code>), сохранение кривых обучения <code>eval_curves</code> и важности признаков, а также
        построение тепловой карты в произвольный момент времени <code>T</code> без привязки к <code>obs</code>-событиям.
      </p>
      <p class="body-p">
        Модули <b><code>experiments.py</code></b>, <b><code>analyze_errors.py</code></b>, <b><code>report.py</code></b> и
        <b><code>build_note.py</code></b> автоматизируют научную верификацию: сравнение с базовыми и классическими ML-моделями
        (<code>--baselines</code>), k-fold кросс-валидацию (<code>--cv 5</code>, <code>--folds</code>), детальный разбор ошибок
        по фазам и времени невидимости, вычисление точных значений <code>TreeSHAP</code>, ablation study, data scaling
        и автоматическую сборку отчётных графиков и пояснительной записки.
      </p>

      <h1>Экспериментальные исследования и анализ результатов</h1>
      <h2>4.1. Характеристика датасета</h2>
      <p class="body-p">
        Итоговая кампания сбора охватывает <b>{CV_5FOLD['n_matches']} реальных рейтинговых матча</b> патча <b>7.41f</b>
        (окно 01.10.2026 – 15.11.2026, <i>ranked All Draft</i>, диапазон рейтинга Divine 5–6k MMR, <code>avg_rank_tier 70–79</code>),
        что после извлечения перспектив обеих команд и дедупликации даёт <b>{CV_5FOLD['n_snapshots']} снэпшотов</b> установки
        <i>Observer Ward</i> в 62 непустых клетках из 64. На отложенной holdout-валидации (<code>GroupShuffleSplit(seed=2026)</code>)
        выборка содержит <b>3 011 снэпшотов</b>.
      </p>

      <h2>4.2. Динамика обучения и сходимость</h2>
      <p class="body-p">
        График изменения функции потерь <code>QuerySoftMax</code> (рис. 1) подтверждает устойчивую и монотонную сходимость
        всех трёх моделей ансамбля без признаков переобучения на валидации. Оптимальные итерации ранней остановки
        составляют 1946 (<code>d=6</code>), 1998 (<code>d=5</code>) и 1856 (<code>d=7</code>); суммарное время обучения ансамбля
        в <code>train.py</code> составляет 505.1 с (&approx;8.4 мин).
      </p>
      {_figure_html("01_learning_curves.png", 1, "Динамика обучения Spatial QuerySoftMax на train и validation для трёх глубин ансамбля")}

      <h2>4.3. Сравнение 10 моделей и эвристик</h2>
      <p class="body-p">
        В таблице 1 и на рисунке 2 приведено прямое сравнение предложенного ансамбля с эвристиками, линейными,
        деревянными, нейросетевыми и градиентными моделями на единой валидации <code>seed=2026</code> (<code>n_val = 3 011</code>).
      </p>
      <p class="caption-tbl">Таблица 1 — Сравнение эвристик, базовых ML-моделей и Spatial QuerySoftMax (holdout, n = 3 011)</p>
      {_html_table(
          ["Модель / Baseline", "Top-1", "Top-3", "Top-5", "Near(≤1)", "MRR", "NDCG@5", "NLL", "Brier", "ECE", "Время"],
          comp_rows,
          col_widths=["22%", "7.5%", "7.5%", "7.5%", "8.5%", "7%", "8%", "7%", "7%", "8.5%", "9.5%"],
          right_from=1,
          highlight_last=True,
      )}
      <p class="note-p">
        *Примечание: при равномерных вероятностях 1/64 детерминированный <code>argmax</code> выбирает клетку <code>c0</code>,
        где в тестовой части 0 вардов (0.000), при теоретическом матожидании случайного выбора 1/64 = 0.016.
      </p>
      {_figure_html("02_model_comparison.png", 2, "Сравнение 10 моделей и базовых ориентиров по метрикам точности, ранжирования и NLL")}

      <p class="body-p">
        Анализ результатов показывает существенное превосходство <code>SpatialWardEnsemble</code> над всеми ориентирами:
        по Top-1 ансамбль обходит эвристику <code>last_position</code> на <b>+15.6 п.п.</b> (0.398 против 0.242), статистику
        переходов <code>prior_trans</code> — на <b>+11.2 п.п.</b>, многослойный перцептрон <code>MLP (64,32)</code> — на
        <b>+3.6 п.п.</b> и <code>HistGradientBoosting</code> — на <b>+1.2 п.п.</b> при наилучшем логарифмическом правдоподобии
        <code>NLL = 2.045</code> и показателе ранжирования <code>NDCG@5 = 0.580</code>.
      </p>

      <h2>4.4. Строгая 3-частная проверка (70/15/15) и 5-fold GroupKFold CV</h2>
      <p class="body-p">
        Для исключения любого подглядывания критерия <code>early_stopping</code> в финальные метрики модель дополнительно
        обучена на 70% матчей (<code>Train = {s3['n_train']}</code>), остановлена по независимым 15% (<code>Val ES = {s3['n_val_es']}</code>)
        и проверена на нетронутом 15%-м тесте (<code>Untouched Test = {s3['n_test']}</code>). На нетронутом тесте получены
        высокие показатели: <b>Top-1 = {s3['top1']:.3f}</b>, <b>Top-3 = {s3['top3']:.3f}</b>, <b>Top-5 = {s3['top5']:.3f}</b>,
        <b>Near(&le;1) = {s3['near_miss']:.3f}</b>, <b>MRR = {s3['mrr']:.3f}</b>, <b>NDCG@3 = {s3['ndcg3']:.3f}</b>,
        <b>NDCG@5 = {s3['ndcg5']:.3f}</b>, <b>NLL = {s3['nll']:.3f}</b>, <b>Brier = {s3['brier']:.3f}</b>, <b>ECE = {s3['ece']:.4f}</b>,
        а средняя пространственная ошибка составила <b>{s3['mean_cheb_err']:.2f} кл.</b> ({s3['mean_dist_units']:.0f} world units).
      </p>
      <p class="caption-tbl">Таблица 2 — Обобщённая оценка на полной 5-fold GroupKFold кросс-валидации (423 матча, 14 562 снэпшота)</p>
      {_html_table(
          ["Конфигурация (5-fold CV)", "Top-1", "Top-3", "Top-5", "Near(≤1)", "MRR", "NDCG@5", "NLL", "ECE", "Время CV"],
          cv_rows,
          col_widths=["22%", "11%", "11%", "8%", "8.5%", "6.5%", "8%", "6.5%", "7%", "11.5%"],
          right_from=1,
          highlight_last=True,
      )}

      <h2>4.5. Калибровка вероятностей</h2>
      <p class="body-p">
        Проверка калибровки (рис. 3) демонстрирует близкое следование прогнозируемых вероятностей эмпирическим частотам:
        ошибка калибровки <code>ECE</code> равна <b>0.0280</b> на holdout, <b>0.0213</b> на 5-fold CV и <b>0.0141</b> на строгом
        Untouched Test (против 0.7063 у эвристики <code>last_position</code> и 0.0539 у нейросети <code>MLP</code>).
      </p>
      {_figure_html("03_calibration_curve.png", 3, "Диаграмма калибровки вероятностей и значения Brier score / ECE")}

      <h2>4.6. Анализ важности признаков (TreeSHAP и PredictionValuesChange)</h2>
      <p class="body-p">
        Оценка важности признаков с помощью точного алгоритма <code>CatBoost TreeSHAP</code> (рис. 4, табл. 3)
        подтверждает физическую интерпретируемость обученной модели: ключевыми факторами являются скорректированная через
        Twin Gates и обычная достижимость клетки (<code>eff_reach_ratio</code>, <code>reach_ratio</code>), близость к союзным
        героям (<code>dist_our_team</code>), сглаженные априорные вероятности (<code>log_prior_tp</code>, <code>prior_tp</code>,
        <code>prior_trans</code>), дистанция до порталов (<code>cell_dist_gate</code>) и динамических башен
        (<code>cell_dist_ally_tower</code>, <code>cell_dist_enemy_tower</code>).
      </p>
      <p class="caption-tbl">Таблица 3 — Топ-15 признаков по mean(|SHAP|) и Топ-10 по PredictionValuesChange</p>
      {_html_table(
          ["Признак (TreeSHAP)", "mean(|SHAP|)", "Топ-10 PredictionValuesChange", "Вклад"],
          [
              [
                  shap_rows[i][0],
                  shap_rows[i][1],
                  pvc_tbl[i][0] if i < len(pvc_tbl) else "—",
                  pvc_tbl[i][1] if i < len(pvc_tbl) else "—",
              ]
              for i in range(len(shap_rows))
          ],
          col_widths=["32%", "16%", "36%", "16%"],
          right_from=1,
      )}
      {_figure_html("04_shap_analysis.png", 4, "Топ-15 признаков модели по средней абсолютной значимости CatBoost TreeSHAP")}

      <h2>4.7. Ablation Study, масштабирование по данным и отклонённые гипотезы</h2>
      <p class="body-p">
        Эксперимент <i>Ablation Study</i> (одиночная модель <code>d6</code>, 1000 итераций, рис. 5, табл. 4) показывает, что
        исключение OOF-приоров ухудшает <code>NLL</code> на +0.014, удаление динамических башен снижает Top-1 на &minus;0.17 п.п.
        (+0.007 NLL), отключение Twin Gates ухудшает NLL на +0.003, а удаление вектора движения и экстраполяции <code>proj</code>
        роняет Top-1 на &minus;0.56 п.п. Кривая масштабирования по объёму данных (рис. 6, табл. 5) фиксирует устойчивый рост качества
        от 50 до 300 обучающих матчей (Top-1 0.365 &rarr; 0.397, NLL 2.197 &rarr; 2.068) с выходом на плато в районе 300+ матчей.
      </p>
      <p class="caption-tbl">Таблица 4 — Ablation Study по группам признаков (Spatial d6, 1000 итераций)</p>
      {_html_table(
          ["Конфигурация", "Top-1", "Top-3", "NDCG@5", "NLL", "ΔTop-1", "ΔNLL"],
          ab_rows,
          col_widths=["34%", "11%", "11%", "11%", "11%", "11%", "11%"],
          right_from=1,
      )}
      <p class="caption-tbl">Таблица 5 — Зависимость качества от числа обучающих матчей (Data Scaling)</p>
      {_html_table(
          ["Матчей (train)", "Снэпшотов", "Top-1", "Top-3", "NDCG@5", "NLL", "Brier"],
          sc_rows,
          col_widths=["18%", "16%", "13%", "13%", "13%", "13%", "14%"],
          right_from=0,
      )}
      <p class="body-p">
        Дополнительно были проверены и отклонены на основе эксперимента два варианта расширения признакового пространства:
        (1) добавление разреженных иерархических OOF-приоров (<code>phase &times; last_cell</code>, <code>proj_cell</code>,
        <code>hero_id</code>, всего 76 признаков) снизило Top-1 одиночной модели с 0.396 до 0.387 (NLL ухудшился с 2.057 до 2.066);
        (2) добавление 8 коллинеарных относительных внутризапросных LTR-признаков и базовых дистанций (67 признаков ансамбля)
        снизило Top-1 с 0.398 до 0.389 при неизменном NLL 2.045. Оптимальным признан компактный набор из 59 признаков.
      </p>
      {_figure_html("05_ablation_study.png", 5, "Ablation Study: влияние исключения групп признаков на Top-1 и NLL")}
      {_figure_html("06_data_scaling_curve.png", 6, "Кривая масштабирования качества при росте обучающей выборки с 50 до 338 матчей")}

      <h2>4.8. Post-hoc разбор ошибок и примеры тепловых карт</h2>
      <p class="body-p">
        Детальный разбор ошибок на отложенной выборке (<code>seed=2026</code>, <code>n = 3 011</code>, табл. 6–7, рис. 7)
        подтверждает превосходство модели над эвристикой <code>last_position</code> на +11..17 п.п. во всех трёх фазах игры.
        При недавней видимости вардера (0–5 с) точность достигает <b>Top-1 = 0.712</b>, <b>Top-3 = 0.949</b> и
        <b>Near(&le;1) = 0.994</b>, планомерно снижаясь в глубоком тумане войны (15–120 с) и вновь возрастая после 120 с
        (0.298 Top-1) за счёт типовых стартовых и дефолтных позиций вардинга до первого засвета героя.
      </p>
      <p class="caption-tbl">Таблица 6 — Точность прогноза по фазам игры и интервалам времени невидимости</p>
      {_html_table(
          ["Фаза / Интервал time_unseen", "n", "Top-1", "Top-3", "Near(≤1)", "last_pos", "freq"],
          phase_tbl + [[u, str(n), t1, t3, nr, "—", "—"] for u, n, t1, t3, nr in UNSEEN_ROWS],
          col_widths=["28%", "10%", "12%", "12%", "13%", "13%", "12%"],
          right_from=1,
      )}
      {_figure_html("07_error_analysis.png", 7, "Разбор ошибок модели по фазам игры и длительности невидимости вардера")}

      <p class="caption-tbl">Таблица 7 — 20 случайных примеров предсказаний на тестовой выборке</p>
      {_html_table(
          ["Match ID", "Время", "Фаза", "Unseen", "Истина", "Топ-1", "Ранг", "p(истины)", "Чебышёв", "Дист."],
          sample_rows,
          col_widths=["14%", "9%", "8%", "9%", "9%", "9%", "8%", "12%", "11%", "11%"],
          right_from=1,
      )}
      {_figure_html("08_sample_heatmaps.png", 8, "Примеры сгенерированных вероятностных тепловых карт 8×8 на тестовых снэпшотах")}

      <h1>Заключение</h1>
      <p class="body-p">
        В ходе работы создан и экспериментально подтверждён программный комплекс <b>DotaWardPrediction</b>,
        реализующий полный цикл сбора реплеев, извлечения контекстных признаков с защитой от утечек тумана войны,
        обучения ансамбля <code>SpatialWardEnsemble</code> (<code>CatBoostRanker</code>, <code>QuerySoftMax</code>)
        и построения откалиброванных тепловых карт 8&times;8.
      </p>
      <p class="body-p">
        На 423 реальных матчах патча 7.41f (14 562 снэпшота) модель превзошла все 8 проверенных базовых и
        классических ML-подходов. По результатам 5-fold <code>GroupKFold</code> кросс-валидации достигнуты
        <b>Top-1 = {CV_5FOLD['ensemble3']['top1']}</b>, <b>Top-3 = {CV_5FOLD['ensemble3']['top3']}</b>,
        <b>Top-5 = {CV_5FOLD['ensemble3']['top5']}</b>, <b>Near(&le;1) = {CV_5FOLD['ensemble3']['near']}</b>,
        <b>MRR = {CV_5FOLD['ensemble3']['mrr']}</b>, <b>NDCG@5 = {CV_5FOLD['ensemble3']['ndcg5']}</b>,
        <b>NLL = {CV_5FOLD['ensemble3']['nll']}</b> и <b>ECE = {CV_5FOLD['ensemble3']['ece']}</b>; результаты
        дополнительно подтверждены строгим 3-частным сплитом 70/15/15 (Top-1 = 0.403, ECE = 0.0141).
      </p>
      <p class="body-p">
        Дальнейшее развитие проекта включает подключение live-источника событий игры (Game State Integration / live-парсер)
        поверх готовых live-совместимых признаков, создание графического оверлея поверх сетки 8&times;8, а также
        периодическую перекалибровку геометрии карты с помощью <code>extract_buildings.py</code> при смене игровых патчей.
      </p>

      <h1>Список использованных источников</h1>
      <ol class="refs">
        <li>Prokhorenkova L., Gusev G., Vorobev A., Dorogush A. V., Gulin A. CatBoost: unbiased boosting with categorical features // Advances in Neural Information Processing Systems (NeurIPS). — 2018. — Vol. 31.</li>
        <li>CatBoost Documentation — Ranking Objectives (<code>QuerySoftMax</code>) and Newton Leaf Estimation Method [Электронный ресурс]. — Режим доступа: https://catboost.ai/docs/ .</li>
        <li>Lundberg S. M., Erion G., Chen H., et al. From local explanations to global understanding with explainable AI for trees (<code>TreeSHAP</code>) // Nature Machine Intelligence. — 2020. — Vol. 2. — P. 56–67.</li>
        <li>OpenDota API &amp; Explorer Documentation [Электронный ресурс]. — Режим доступа: https://docs.opendota.com/ .</li>
        <li>gem-dota — Dota 2 Replay Parser &amp; Authoritative Fog-of-War Visibility Toolkit [Электронный ресурс]. — Режим доступа: https://pypi.org/project/gem-dota/ .</li>
      </ol>
    </div>
    """

    return (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n'
        '<meta charset="utf-8" />\n'
        "<title>Пояснительная записка — DotaWardPrediction</title>\n"
        f"<style>{css}</style>\n"
        "</head>\n<body>\n"
        f"{title_page}\n{body_sections}\n"
        "</body>\n</html>\n"
    )


def _convert_html_with_word(htm_path: Path, docx_path: Path, pdf_path: Path) -> None:
    """Преобразовать HTML в самодостаточный .docx и .pdf средствами Microsoft Word COM."""
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$htm  = '{str(htm_path.resolve())}'
$docx = '{str(docx_path.resolve())}'
$pdf  = '{str(pdf_path.resolve())}'

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $null
try {{
    $doc = $word.Documents.Open($htm)
    $sec = $doc.Sections.Item(1)
    $sec.PageSetup.PaperSize = 7 # wdPaperA4
    $sec.PageSetup.LeftMargin   = $word.CentimetersToPoints(3.0)
    $sec.PageSetup.RightMargin  = $word.CentimetersToPoints(1.5)
    $sec.PageSetup.TopMargin    = $word.CentimetersToPoints(2.0)
    $sec.PageSetup.BottomMargin = $word.CentimetersToPoints(2.0)
    $sec.PageSetup.DifferentFirstPageHeaderFooter = -1

    $footer = $sec.Footers.Item(1)
    $footer.PageNumbers.RestartNumberingAtSection = $false
    $rng = $footer.Range
    $rng.Text = ""
    # ShowFirstPage = $false скрывает номер '1' на титульном листе
    $footer.PageNumbers.Add(2, $false) | Out-Null
    $footer.Range.ParagraphFormat.Alignment = 2
    $footer.Range.Font.Name = "Times New Roman"
    $footer.Range.Font.Size = 12

    $maxW = $word.CentimetersToPoints(16.0)
    foreach ($sh in @($doc.InlineShapes)) {{
        if ($sh.LinkFormat) {{
            $sh.LinkFormat.SavePictureWithDocument = $true
            $sh.LinkFormat.BreakLink()
        }}
        $sh.LockAspectRatio = -1
        if ($sh.Width -gt $maxW) {{
            $sh.Width = $maxW
        }}
        $sh.Range.ParagraphFormat.KeepWithNext = -1
    }}

    foreach ($tbl in @($doc.Tables)) {{
        if ($tbl.Rows.Count -gt 1) {{
            $tbl.AllowAutoFit = $true
            $tbl.Rows.Item(1).HeadingFormat = -1
            foreach ($row in @($tbl.Rows)) {{
                $row.AllowBreakAcrossPages = 0
            }}
        }}
    }}

    # wdFormatXMLDocument = 12, wdFormatPDF = 17
    $fmtDocx = 12
    $fmtPdf  = 17
    $doc.SaveAs([ref]$docx, [ref]$fmtDocx)
    $doc.SaveAs([ref]$pdf, [ref]$fmtPdf)
}} finally {{
    $noSave = 0
    if ($doc -ne $null) {{
        $doc.Close([ref]$noSave) | Out-Null
    }}
    $word.Quit([ref]$noSave) | Out-Null
}}
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Word COM ошибка (код {res.returncode}):\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сгенерировать пояснительную записку (.md, .docx, .pdf) из reports/report_metrics.json"
    )
    parser.add_argument(
        "--reports-dir",
        default=str(DEFAULT_REPORTS_DIR),
        help="Каталог отчёта (по умолчанию reports)",
    )
    parser.add_argument(
        "--md-only",
        action="store_true",
        help="Создать только Markdown-файл без конвертации через Word",
    )
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    metrics = _load_metrics(reports_dir)

    md_path = reports_dir / DEFAULT_MD_NAME
    md_path.write_text(build_markdown(metrics), encoding="utf-8")
    print(f"Markdown сохранён: {md_path}")

    if args.md_only:
        return

    htm_path = reports_dir / "_explanatory_note.htm"
    docx_path = reports_dir / DEFAULT_DOCX_NAME
    pdf_path = reports_dir / DEFAULT_PDF_NAME

    try:
        htm_path.write_text(build_word_html(metrics), encoding="utf-8-sig")
        _convert_html_with_word(htm_path, docx_path, pdf_path)
    finally:
        if htm_path.exists():
            htm_path.unlink()

    print(f"Word сохранён:     {docx_path}")
    print(f"PDF сохранён:      {pdf_path}")


if __name__ == "__main__":
    main()
