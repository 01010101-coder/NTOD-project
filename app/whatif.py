"""What-if / шок-тест вкладки «Город» (change ``web-kpi-whatif``).

Короткий детерминированный прогон одного сим-дня поверх обычного ``Engine``
без записи в БД и без артефактов моделей — панель «Город» запускает его через
``POST /api/whatif`` и показывает сводку и разрез по зонам. Параметры
пользователя:

- ``rain`` — дождь весь день (при ``true`` шанс дождя 1.0 и эпизод 00:00–24:00;
  при ``false`` дождь выключен);
- ``shock_zone``/``shock_mult`` — детерминированный множитель спроса выбранной
  зоны (шов ``Engine(..., demand_mult_fn=...)``, rng не тратит);
- ``policy_mode`` — ценовая политика без артефактов: ``none`` (без политики),
  ``reactive`` (реактивный множитель при давлении выше порога) или ``stair``
  (ступени ``policy.stairs``, пороги промасштабированы относительно порога
  пользователя);
- ``policy_threshold`` — порог политики в ``[0, 1]`` по давлению последнего
  закрытого 5-минутного бакета ``1 − free_drivers / max(requests, 1)``.

Прогон изолирован от случайного фона: случайные surge-инъекции и шоки спроса
среды отключены, поэтому разница между запусками объясняется выбранными
параметрами. Политика активируется с первой минуты дня (``world_start``), а не
с ``train_days + 1``, иначе на однодневном прогоне она не сработала бы.
Модуль не зависит от ветки ``e-action``/``ml.action`` и ``action-eval``.
"""

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from common.config import AppConfig
from common.timeutil import from_iso, to_iso
from ml.dataset import deficit_label, world_start
from simulator.city import build_city
from simulator.engine import Engine
from simulator.live import MinuteRecord
from simulator.policy import LiveRowSource, PolicyContour

WHATIF_DAYS = 1
"""Длина прогона what-if: один сим-день."""

WHATIF_PARAM_DEFAULTS = {
    "rain": False,
    "shock_zone": None,
    "shock_mult": 1.0,
    "policy_mode": "none",
    "policy_threshold": 0.5,
}
"""Значения формы по умолчанию (совпадают с полями ``WhatIfParams``)."""


class WhatIfParams(BaseModel):
    """Параметры шок-теста из тела ``POST /api/whatif`` (строгая валидация)."""

    model_config = ConfigDict(extra="forbid")

    rain: bool = False
    shock_zone: int | None = None
    shock_mult: float = Field(default=1.0, ge=0.25, le=4.0)
    policy_mode: Literal["none", "reactive", "stair"] = "none"
    policy_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class WhatIfError(ValueError):
    """Ошибка параметров what-if (неизвестная зона шока и т.п.)."""


class WhatIfPolicyContour(PolicyContour):
    """Артефакт-независимый контур what-if: ``reactive`` или ``stair``.

    Использует общий механизм :class:`simulator.policy.PolicyContour` (кэш на
    бакет, композиция с тарифом мира и потолком, диагностика срабатываний), но
    вместо прогнозиста читает давление последнего закрытого бакета зоны из
    ``LiveRowSource``. Активация — старт сим-дня: на однодневном прогоне окно
    ``train_days + 1`` недостижимо. До первого закрытого бакета (прогрев) и при
    отсутствии строки множитель 1.0.
    """

    def __init__(
        self,
        cfg: AppConfig,
        source: LiveRowSource,
        *,
        mode: str,
        threshold: float,
    ) -> None:
        super().__init__(cfg, None, source, activation=world_start(cfg))
        self._mode = mode
        self._threshold = float(threshold)
        self._reactive_mult = cfg.policy.reactive_mult
        stairs = sorted(cfg.policy.stairs, key=lambda stair: stair.p_min)
        base = min((float(stair.p_min) for stair in stairs), default=1.0)
        scale = self._threshold / base if base > 0.0 else 0.0
        self._steps: list[tuple[float, float]] = [
            (min(1.0, float(stair.p_min) * scale), float(stair.mult)) for stair in stairs
        ]

    def _multiplier(self, zone_id: int, ts: datetime) -> float:
        """Множитель зоны по давлению последнего закрытого бакета."""

        point = self._source.metrics_at(zone_id, ts)
        if point is None:
            return 1.0
        ratio = point.free_drivers / max(point.requests, 1.0)
        pressure = min(max(1.0 - ratio, 0.0), 1.0)
        if self._mode == "reactive":
            if pressure >= self._threshold or point.unfulfilled > 0:
                return self._reactive_mult
            return 1.0
        multiplier = 1.0
        for p_min, step_mult in self._steps:
            if pressure >= p_min and step_mult > multiplier:
                multiplier = step_mult
        return multiplier


class _CollectWriter:
    """In-memory ``TripWriter`` what-if: копит строки ``trips`` и метрик."""

    def __init__(self) -> None:
        self.trips: list[dict[str, Any]] = []
        self.metrics: list[dict[str, Any]] = []

    def write_trips(self, rows: list[dict]) -> None:
        """Принять батч терминальных заказов."""

        self.trips.extend(rows)

    def write_metrics(self, rows: list[dict]) -> None:
        """Принять батч закрытых 5-минутных окон."""

        self.metrics.extend(rows)


def _whatif_config(cfg: AppConfig, params: WhatIfParams) -> AppConfig:
    """Копия конфига прогона с переопределением среды (исходный конфиг не мутирует).

    Дождь форсируется на весь день или выключается; случайные surge-инъекции и
    шоки спроса среды отключаются, чтобы результат определяли только
    выбранные параметры what-if.
    """

    if params.rain:
        weather_update: dict[str, Any] = {
            "rain_day_chance": 1.0,
            "episode_start_h": [0, 0],
            "episode_duration_h": [24, 24],
        }
    else:
        weather_update = {
            "rain_day_chance": 0.0,
            "episode_start_h": [0, 0],
            "episode_duration_h": [1, 1],
        }
    weather = cfg.weather.model_copy(update=weather_update)
    surge = cfg.pricing.surge_injection.model_copy(update={"day_chance": 0.0})
    pricing = cfg.pricing.model_copy(update={"surge_injection": surge})
    shocks = cfg.demand.shocks.model_copy(update={"enabled": False})
    demand = cfg.demand.model_copy(update={"shocks": shocks})
    return cfg.model_copy(update={"weather": weather, "pricing": pricing, "demand": demand})


def _trip_revenue(trip: Mapping[str, Any], cfg: AppConfig, path_min: Any) -> float:
    """Выручка завершённого заказа по формуле §10.15 M2 (как в ``app.compare``)."""

    origin = int(trip["origin_zone"])
    dest = int(trip["dest_zone"])
    price = cfg.pricing.base_boarding + cfg.pricing.per_min_rub * float(path_min[origin, dest])
    return price * float(trip["price_multiplier"])


def run_whatif(
    cfg: AppConfig,
    params: WhatIfParams,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Выполнить однодневный what-if и вернуть сводку и разрез по зонам.

    Неизвестная зона шока — :class:`WhatIfError` (сервер переводит в 422).
    Прогон использует ``seed`` (по умолчанию ``cfg.seed``), пишет только в
    память и не трогает БД/артефакты. Ответ: ``window`` (начала/конец дня),
    ``params`` (эхо параметров), ``summary`` (итоги дня: завершённые,
    невыполненные, отменённые, необслуженные, доли, среднее ожидание подачи,
    доля дефицита, выручка, доля срабатываний политики) и ``zones`` (то же по
    зонам города в порядке ``zone_id``).
    """

    zone_names = {int(zone.id): zone.name for zone in cfg.city.zones}
    if params.shock_zone is not None and params.shock_zone not in zone_names:
        raise WhatIfError(
            f"неизвестная зона шока {params.shock_zone}; допустимы {sorted(zone_names)}"
        )
    run_cfg = _whatif_config(cfg, params)
    start = world_start(run_cfg)
    run_seed = run_cfg.seed if seed is None else seed
    writer = _CollectWriter()

    contour: WhatIfPolicyContour | None = None
    price_fn = None
    on_minute = None
    on_metrics_row = None
    if params.policy_mode != "none":
        source = LiveRowSource(agg_step_min=run_cfg.engine.agg_step_min)
        contour = WhatIfPolicyContour(
            run_cfg,
            source,
            mode=params.policy_mode,
            threshold=params.policy_threshold,
        )
        price_fn = contour.price

        def on_minute_hook(record: MinuteRecord) -> None:
            assert contour is not None
            contour.on_minute(record)

        def on_metrics_hook(row: Mapping[str, Any]) -> None:
            assert contour is not None
            contour.on_metrics_row(row)

        on_minute = on_minute_hook
        on_metrics_row = on_metrics_hook

    demand_mult_fn = None
    if params.shock_zone is not None and abs(params.shock_mult - 1.0) > 1e-12:
        target = int(params.shock_zone)
        mult = float(params.shock_mult)

        def demand_mult_fn(zone_id: int, _t: datetime) -> float:
            return mult if zone_id == target else 1.0

    engine = Engine(
        run_cfg,
        seed=run_seed,
        price_fn=price_fn,
        demand_mult_fn=demand_mult_fn,
    )
    if contour is not None:
        contour.bind(engine)
    engine.run(
        WHATIF_DAYS,
        writer,
        on_minute=on_minute,
        on_metrics_row=on_metrics_row,
    )

    path_min = build_city(run_cfg).path_min
    completed = unfulfilled = cancelled = 0
    revenue = 0.0
    wait_sum = 0.0
    wait_count = 0
    per_zone: dict[int, dict[str, float]] = {
        zone_id: {
            "completed": 0,
            "unfulfilled": 0,
            "cancelled": 0,
            "unserved": 0,
            "revenue": 0.0,
            "wait_sum": 0.0,
            "wait_count": 0,
        }
        for zone_id in zone_names
    }
    for trip in writer.trips:
        origin = int(trip["origin_zone"])
        bucket = per_zone.setdefault(
            origin,
            {
                "completed": 0,
                "unfulfilled": 0,
                "cancelled": 0,
                "unserved": 0,
                "revenue": 0.0,
                "wait_sum": 0.0,
                "wait_count": 0,
            },
        )
        status = trip["status"]
        if status == "completed":
            completed += 1
            bucket["completed"] += 1
            trip_revenue = _trip_revenue(trip, run_cfg, path_min)
            revenue += trip_revenue
            bucket["revenue"] += trip_revenue
            if trip["pickup_at"] is not None:
                created = from_iso(trip["created_at"])
                wait = (from_iso(trip["pickup_at"]) - created).total_seconds() / 60.0
                wait_sum += wait
                wait_count += 1
                bucket["wait_sum"] += wait
                bucket["wait_count"] += 1
        elif status == "unfulfilled":
            unfulfilled += 1
            bucket["unfulfilled"] += 1
            bucket["unserved"] += 1
        elif status == "cancelled":
            cancelled += 1
            bucket["cancelled"] += 1
            bucket["unserved"] += 1

    metric_counts: dict[int, list[int]] = {zone_id: [0, 0] for zone_id in zone_names}
    for row in writer.metrics:
        zone_id = int(row["zone_id"])
        counts = metric_counts.setdefault(zone_id, [0, 0])
        counts[0] += 1
        if deficit_label(row["requests"], row["free_drivers"], row["unfulfilled"]):
            counts[1] += 1
    total_rows = sum(counts[0] for counts in metric_counts.values())
    total_deficit = sum(counts[1] for counts in metric_counts.values())

    trips_total = completed + unfulfilled + cancelled
    unserved = unfulfilled + cancelled
    zones: list[dict[str, Any]] = []
    for zone_id in sorted(zone_names):
        bucket = per_zone[zone_id]
        counts = metric_counts.get(zone_id, [0, 0])
        zones.append(
            {
                "zone_id": zone_id,
                "name": zone_names[zone_id],
                "completed": int(bucket["completed"]),
                "unfulfilled": int(bucket["unfulfilled"]),
                "cancelled": int(bucket["cancelled"]),
                "unserved": int(bucket["unserved"]),
                "avg_wait_min": (
                    bucket["wait_sum"] / bucket["wait_count"] if bucket["wait_count"] else None
                ),
                "deficit_share": (counts[1] / counts[0]) if counts[0] else None,
                "revenue": float(bucket["revenue"]),
            }
        )

    echo_params = params.model_dump()
    if params.shock_zone is None:
        echo_params["shock_mult"] = 1.0
    return {
        "window": {
            "start": to_iso(start),
            "end": to_iso(start + timedelta(days=WHATIF_DAYS)),
        },
        "params": echo_params,
        "summary": {
            "seed": int(run_seed),
            "trips_total": trips_total,
            "completed": completed,
            "unfulfilled": unfulfilled,
            "cancelled": cancelled,
            "unserved": unserved,
            "unfulfilled_share": (unfulfilled / trips_total) if trips_total else 0.0,
            "cancelled_share": (cancelled / trips_total) if trips_total else 0.0,
            "unserved_share": (unserved / trips_total) if trips_total else 0.0,
            "avg_wait_min": (wait_sum / wait_count) if wait_count else None,
            "deficit_share": (total_deficit / total_rows) if total_rows else None,
            "revenue": revenue,
            "policy_fire_rate": contour.fire_rate if contour is not None else None,
        },
        "zones": zones,
    }


__all__ = [
    "WHATIF_DAYS",
    "WHATIF_PARAM_DEFAULTS",
    "WhatIfError",
    "WhatIfParams",
    "WhatIfPolicyContour",
    "run_whatif",
]
