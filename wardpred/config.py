"""Калибровочные константы пайплайна предсказания вардов.

Всё, что зависит от версии парсера и патча, собрано здесь — это точки калибровки,
а не «магические числа» в коде агрегации.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class WardConfig:
    # --- скользящие окна ------------------------------------------------------
    window_seconds: float = 60.0          # основное короткое окно Δt
    long_window_seconds: float = 120.0    # расширенное окно (покупки вардов)
    context_window_seconds: float = 420.0 # контекстное окно 7 минут (жизнь obs = 6 мин)
    obs_lifetime_seconds: float = 360.0   # длительность жизни Observer Ward (6 мин)
    local_radius: float = 1500.0          # радиус «локальной активности», world units
    max_time_unseen: float = 600.0        # ограничение сверху для time_unseen
    velocity_window: float = 15.0         # окно оценки вектора движения (vx, vy), сек
    proj_max_seconds: float = 15.0        # горизонт линейной экстраполяции позиции, сек

    # --- целевая сетка 8x8 (world units) ----------------------------------------
    # ±8200 по A/B на 144 матчах patch 7.42: Top-1 0.194 против 0.168 на ±6800 —
    # реальные варды доходят до ±8157 и раньше схлопывались в крайние клетки
    n_cells: int = 8
    map_min_x: float = -8200.0
    map_max_x: float = 8200.0
    map_min_y: float = -8200.0
    map_max_y: float = 8200.0

    # --- нормализация координат парсера ----------------------------------------
    # если |coord| <= 200 — считаем, что это сетка 0..127, и переводим в world units
    grid_to_world: float = 128.0
    grid_offset: float = 64.0

    # --- день/ночь --------------------------------------------------------------
    # сверено: цикл 10 мин (5 мин день с 0:00, 5 мин ночь) — gem.to_json-матчи
    day_night_phase: float = 300.0        # длина одной фазы (день или ночь), сек

    # --- предметы ---------------------------------------------------------------
    # item_ward_observer — имя в combatlog gem/OpenDota; item_observer_ward —
    # встречается в других выгрузках, оставлено для совместимости
    obs_items: frozenset = frozenset({
        "item_ward_observer", "item_observer_ward", "item_ward_dispenser",
    })

    # --- ключевые точки карты (world units) --------------------------------------
    # извлечены entity-экстрактором; сверены на 7.41 и 7.42 (совпадают в пределах
    # блуждания рошана по яме ~80 ед.). Рошан ходит между ямами (день/ночь).
    # Терзатель чередует ДВЕ локации (SE и NW) — обе обязательны в landmarks:
    # SE подтверждена на 7.42, NW — на 7.41 и 7.42.
    landmarks: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "roshan_a": (2760.0, -2740.0),      # SE-яма
        "roshan_b": (-3150.0, 2350.0),      # NW-яма
        "tormentor_a": (7744.0, -6208.0),   # SE угол (чередуется с NW)
        "tormentor_b": (-7680.0, 6336.0),   # NW угол (чередуется с SE)
        "gate_a": (6425.5, -7313.8),        # SE Twin Gate (npc_dota_portal2)
        "gate_b": (-6457.7, 7599.0),        # NW Twin Gate (npc_dota_portal1)
    })

    # --- башни: name -> (x, y, team) ---------------------------------------------
    # координаты извлечены entity-экстрактором из реплея patch 7.41 (целевой
    # патч кампании). ВНИМАНИЕ: в 7.42 мидовые T1/T2 сдвинуты к центру на
    # ~260-360 ед. — для данных 7.42 конфиг нужно пересобрать
    # (extract_buildings.py <replay.dem>)
    tower_positions: Dict[str, Tuple[float, float, int]] = field(default_factory=lambda: {
        # Radiant (team 0)
        "npc_dota_tower1_top_radiant": (-6336.0, 1856.0, 0),
        "npc_dota_tower1_mid_radiant": (-1544.0, -1408.0, 0),
        "npc_dota_tower1_bot_radiant": (4859.9, -6379.2, 0),
        "npc_dota_tower2_top_radiant": (-6501.0, -872.0, 0),
        "npc_dota_tower2_mid_radiant": (-3190.3, -2926.2, 0),
        "npc_dota_tower2_bot_radiant": (-360.0, -6256.0, 0),
        "npc_dota_tower3_top_radiant": (-6592.0, -3408.0, 0),
        "npc_dota_tower3_mid_radiant": (-4640.0, -4144.0, 0),
        "npc_dota_tower3_bot_radiant": (-3952.0, -6112.0, 0),
        "npc_dota_tower4_top_radiant": (-5712.0, -4864.0, 0),
        "npc_dota_tower4_bot_radiant": (-5392.0, -5192.0, 0),
        # Dire (team 1)
        "npc_dota_tower1_top_dire": (-5274.6, 6036.0, 1),
        "npc_dota_tower1_mid_dire": (524.0, 652.0, 1),
        "npc_dota_tower1_bot_dire": (6269.3, -2240.0, 1),
        "npc_dota_tower2_top_dire": (-128.0, 6016.0, 1),
        "npc_dota_tower2_mid_dire": (2496.0, 2112.0, 1),
        "npc_dota_tower2_bot_dire": (6400.0, 384.0, 1),
        "npc_dota_tower3_top_dire": (3552.0, 5776.0, 1),
        "npc_dota_tower3_mid_dire": (4272.0, 3759.0, 1),
        "npc_dota_tower3_bot_dire": (6336.0, 3032.0, 1),
        "npc_dota_tower4_top_dire": (4944.0, 4776.0, 1),
        "npc_dota_tower4_bot_dire": (5280.0, 4432.0, 1),
    })


# --- типы событий, встречающиеся в логах (стиль OpenDota/Clarity) ---------------
PURCHASE_EVENT_TYPES = frozenset({"DOTA_COMBATLOG_PURCHASE", "purchase"})
DEATH_EVENT_TYPES = frozenset({"DOTA_COMBATLOG_DEATH", "death"})
BUILDING_EVENT_TYPES = frozenset({
    "DOTA_COMBATLOG_TOWERKILL",
    "DOTA_COMBATLOG_BARRACKS_KILL",
    "DOTA_COMBATLOG_BUILDING_DESTRUCTION",
})


DEFAULT_CONFIG = WardConfig()
