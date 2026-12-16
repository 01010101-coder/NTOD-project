"""Эпоха исследования: случайные эпизоды тарифа и сигнал как у ветки E.

CLI ``python -m simulator.exploration`` гоняет мир на ``ml.train_days +
ml.test_days`` суток. Цена зоны — эпизод исследования (ступень из ``mults``
держится 15–60 минут) либо тариф мира / реактивное правило вне эпизода.
Розыгрыш идёт своим генератором на пару (зона, бакет) и не тратит потоки
движка, поэтому дождь и шоки совпадают с ``a-base``. Рядом с БД пишутся
перечень эпизодов и сводка.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np

from common.config import AppConfig, load_config
from common.timeutil import add_minutes, to_iso
from ml.dataset import bucket_index, from_bucket_index, world_start
from ml.planning import latest_planning_artifact_dir
from simulator.engine import Engine
from simulator.policy import (
    LiveRowSource,
    PlanningSignalContour,
    ReactiveContour,
    compose_tariff,
)
from simulator.writers import GUARD_MESSAGE, SqliteTripWriter, print_progress, print_summary
from storage.db import connect
from storage.schema import init_db

EXPLORE_SALT = 901_407
"""Соль генератора эпизодов: отделяет розыгрыш от потоков мира."""


def duration_choices(duration_min: list[int], step_min: int) -> list[int]:
    """Длины эпизода в минутах: кратные шагу значения отрезка ``[min, max]``."""

    low, high = duration_min
    return list(range(low, high + 1, step_min))


def start_probability(coverage: float, mean_buckets: float) -> float:
    """Вероятность старта эпизода в свободном бакете при целевой доле ``coverage``.

    Доля занятых бакетов процесса восстановления ≈ ``q·L / (1 + q·L)``,
    отсюда ``q = coverage / ((1 − coverage) · L)``.
    """

    return coverage / ((1.0 - coverage) * mean_buckets)


class ExplorationPricer:
    """Тариф эпохи исследования: эпизод или основа (мир / реактивная ветка B).

    На границе бакета, если эпизод в зоне не идёт, он стартует с вероятностью
    ``q``. Генератор ``[seed, EXPLORE_SALT, zone, bucket]`` не зависит от
    порядка опроса зон и не расходует rng движка. Журнал пополняется при
    решении бакета, в том числе когда :meth:`finalize` доигрывает зоны, которые
    цена ни разу не спросила.
    """

    def __init__(self, cfg: AppConfig, seed: int) -> None:
        """Собрать прайсер и, при ``base: reactive``, реактивный контур с первого бакета."""

        action = cfg.ml.action
        step = cfg.engine.agg_step_min
        choices = duration_choices(action.explore.duration_min, step)
        mean_buckets = float(np.mean(np.array(choices, dtype=float))) / step
        self._seed = seed
        self._step = step
        self._q = start_probability(action.explore.coverage, mean_buckets)
        self._durations = np.array(choices, dtype=int)
        self._mults = np.array(action.mults, dtype=float)
        self._probs = np.array(action.explore.probs, dtype=float)
        self._cap = cfg.policy.total_cap
        self._origin = bucket_index(world_start(cfg), step)
        self._cursor: dict[int, int] = {}
        self._until: dict[int, int] = {}
        self._held: dict[int, float] = {}
        self._open: dict[tuple[int, int], float | None] = {}
        self.episodes: list[tuple[int, datetime, datetime, float]] = []
        self._world_tariff = None
        self._reactive: ReactiveContour | None = None
        if action.explore.base == "reactive":
            self._reactive = ReactiveContour(
                cfg,
                LiveRowSource(agg_step_min=step),
                activation=world_start(cfg),
            )

    def bind(self, engine: Engine) -> None:
        """Запомнить тариф мира; реактивная основа получает ту же привязку."""

        self._world_tariff = engine.world_tariff
        if self._reactive is not None:
            self._reactive.bind(engine)

    def on_minute(self, record) -> None:
        """Наблюдатель минут: нужен реактивной основе для истории высадок."""

        if self._reactive is not None:
            self._reactive.on_minute(record)

    def on_metrics_row(self, row) -> None:
        """Наблюдатель закрытых бакетов: питание реактивной основы."""

        if self._reactive is not None:
            self._reactive.on_metrics_row(row)

    def price(self, zone_id: int, t: datetime) -> float:
        """Тариф зоны: эпизод перекрывает основу, ×1.0 в эпизоде — тариф мира."""

        mult = self._mult_at(zone_id, bucket_index(t, self._step))
        world = self._world_tariff(zone_id, t)
        if mult is not None:
            return compose_tariff(world, mult, self._cap)
        if self._reactive is not None:
            return self._reactive.price(zone_id, t)
        return world

    def finalize(self, zone_ids: list[int], last_bucket: int) -> None:
        """Дорешать все бакеты каждой зоны, чтобы журнал и доля не зависели от спроса."""

        for zone_id in zone_ids:
            self._roll(zone_id, last_bucket)

    def _mult_at(self, zone_id: int, bucket: int) -> float | None:
        """Ступень эпизода в бакете или ``None``, если эпизода нет."""

        self._roll(zone_id, bucket)
        return self._open[(zone_id, bucket)]

    def _roll(self, zone_id: int, bucket: int) -> None:
        """Довести решения зоны до ``bucket`` включительно."""

        cursor = self._cursor.get(zone_id, self._origin)
        while cursor <= bucket:
            self._decide(zone_id, cursor)
            cursor += 1
        self._cursor[zone_id] = cursor

    def _decide(self, zone_id: int, bucket: int) -> None:
        """Один бакет: продолжение эпизода или независимый розыгрыш старта."""

        until = self._until.get(zone_id)
        if until is not None and bucket < until:
            self._open[(zone_id, bucket)] = self._held[zone_id]
            return
        rng = np.random.default_rng([self._seed, EXPLORE_SALT, zone_id, bucket])
        if float(rng.random()) >= self._q:
            self._open[(zone_id, bucket)] = None
            return
        duration_min = int(rng.choice(self._durations))
        mult = float(rng.choice(self._mults, p=self._probs))
        length = duration_min // self._step
        self._until[zone_id] = bucket + length
        self._held[zone_id] = mult
        self._open[(zone_id, bucket)] = mult
        self.episodes.append(
            (
                zone_id,
                from_bucket_index(bucket, self._step),
                from_bucket_index(bucket + length, self._step),
                mult,
            )
        )


def episodes_path(db_path: str) -> str:
    """Путь перечня эпизодов рядом с БД: ``<имя без .db>.episodes.csv``."""

    root, _ext = os.path.splitext(db_path)
    return root + ".episodes.csv"


def meta_path(db_path: str) -> str:
    """Путь сводки эпохи рядом с БД: ``<имя без .db>.meta.json``."""

    root, _ext = os.path.splitext(db_path)
    return root + ".meta.json"


def signal_threshold(cfg: AppConfig) -> float:
    """Порог сигнала эпохи и ветки E: свой, либо порог семейства ``mlp``."""

    custom = cfg.policy.action.signal_threshold
    if custom is None:
        return cfg.policy.signal.threshold["mlp"]
    return custom


def _write_episodes(path: str, episodes: list[tuple[int, datetime, datetime, float]]) -> None:
    """Записать перечень эпизодов в порядке (старт, зона) — повтор побайтово стабилен."""

    ordered = sorted(episodes, key=_episode_sort_key)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["zone_id", "start_ts", "end_ts", "mult"])
        for zone_id, start, end, mult in ordered:
            writer.writerow([zone_id, to_iso(start), to_iso(end), f"{mult:.2f}"])


def _episode_sort_key(episode: tuple[int, datetime, datetime, float]) -> tuple[datetime, int]:
    """Ключ стабильной сортировки перечня: начало интервала, затем зона."""

    return episode[1], episode[0]


def _episode_share(
    episodes: list[tuple[int, datetime, datetime, float]],
    *,
    n_zones: int,
    origin: int,
    last_bucket: int,
    step: int,
) -> float:
    """Доля бакет-зон, попавших в какой-либо эпизод."""

    occupied = 0
    for _zone_id, start, end, _mult in episodes:
        occupied += bucket_index(end, step) - bucket_index(start, step)
    total = n_zones * (last_bucket - origin + 1)
    return occupied / total if total else 0.0


def _episodes_by_mult(
    episodes: list[tuple[int, datetime, datetime, float]], mults: list[float]
) -> dict[str, int]:
    """Число эпизодов каждой ступени ``mults``."""

    counts = {f"{mult:.2f}": 0 for mult in mults}
    for _zone_id, _start, _end, mult in episodes:
        counts[f"{mult:.2f}"] += 1
    return counts


def _test_week_outcomes(conn, cfg: AppConfig) -> tuple[int, float]:
    """Необслуженные заказы и среднее ожидание подачи за окно тест-недели."""

    start = add_minutes(world_start(cfg), cfg.ml.train_days * 1440)
    end = add_minutes(start, cfg.ml.test_days * 1440)
    unfulfilled = conn.execute(
        "SELECT COUNT(*) FROM trips WHERE status = 'unfulfilled'"
        " AND created_at >= ? AND created_at < ?",
        (to_iso(start), to_iso(end)),
    ).fetchone()[0]
    wait = conn.execute(
        "SELECT AVG((julianday(pickup_at) - julianday(created_at)) * 1440.0)"
        " FROM trips WHERE status = 'completed' AND created_at >= ? AND created_at < ?",
        (to_iso(start), to_iso(end)),
    ).fetchone()[0]
    return int(unfulfilled), 0.0 if wait is None else float(wait)


def run_exploration(cfg: AppConfig, *, seed: int, db_path: str) -> int:
    """Прогнать эпоху и записать БД, перечень и сводку. Ошибки guard — exit 2."""

    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = connect(db_path)
    init_db(conn)
    if conn.execute("SELECT COUNT(*) FROM trips").fetchone()[0] > 0:
        print(GUARD_MESSAGE, file=sys.stderr)
        return 2

    channel = cfg.policy.channel
    needs_signal = channel in ("heatmap", "both")
    if needs_signal:
        try:
            latest_planning_artifact_dir(cfg.ml.planning.artifacts_root, "mlp")
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    days = cfg.ml.train_days + cfg.ml.test_days
    pricer = ExplorationPricer(cfg, seed)
    signal: PlanningSignalContour | None = None
    if needs_signal:
        signal = PlanningSignalContour(
            cfg,
            LiveRowSource(agg_step_min=cfg.engine.agg_step_min),
            family="mlp",
            threshold=signal_threshold(cfg),
            activation=world_start(cfg),
        )
    engine = Engine(
        cfg,
        seed=seed,
        price_fn=pricer.price,
        driver_signal_fn=None if signal is None else signal.price,
    )
    pricer.bind(engine)
    if signal is not None:
        signal.bind(engine)
    summary = engine.run(
        days,
        SqliteTripWriter(conn),
        progress=print_progress,
        on_minute=_chain_minute(pricer, signal),
        on_metrics_row=_chain_metrics(pricer, signal),
    )
    last_bucket = bucket_index(
        add_minutes(world_start(cfg), days * 1440 - 1), cfg.engine.agg_step_min
    )
    zone_ids = [zone.id for zone in cfg.city.zones]
    pricer.finalize(zone_ids, last_bucket)
    _write_episodes(episodes_path(db_path), pricer.episodes)
    unfulfilled, avg_wait = _test_week_outcomes(conn, cfg)
    payload = {
        "seed": seed,
        "days": days,
        "channel": channel,
        "explore_base": cfg.ml.action.explore.base,
        "episode_share": _episode_share(
            pricer.episodes,
            n_zones=len(zone_ids),
            origin=bucket_index(world_start(cfg), cfg.engine.agg_step_min),
            last_bucket=last_bucket,
            step=cfg.engine.agg_step_min,
        ),
        "episodes_by_mult": _episodes_by_mult(pricer.episodes, cfg.ml.action.mults),
        "signal_fire_rate": None if signal is None else signal.fire_rate,
        "test_unfulfilled": unfulfilled,
        "test_avg_wait_min": avg_wait,
    }
    with open(meta_path(db_path), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print_summary(summary, db_path, cancel_enabled=cfg.drivers.dispatch.cancel_prob_per_min > 0.0)
    print(
        f"explore: episodes={len(pricer.episodes)} share={payload['episode_share']:.3f}"
        f" base={payload['explore_base']}"
    )
    return 0


def _chain_minute(pricer: ExplorationPricer, signal: PlanningSignalContour | None):
    """Наблюдатель минут прайсера и, если есть, контура сигнала."""

    def on_minute(record) -> None:
        pricer.on_minute(record)
        if signal is not None:
            signal.on_minute(record)

    return on_minute


def _chain_metrics(pricer: ExplorationPricer, signal: PlanningSignalContour | None):
    """Наблюдатель метрик прайсера и, если есть, контура сигнала."""

    def on_metrics_row(row) -> None:
        pricer.on_metrics_row(row)
        if signal is not None:
            signal.on_metrics_row(row)

    return on_metrics_row


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Аргументы CLI эпохи исследования."""

    parser = argparse.ArgumentParser(
        prog="simulator.exploration",
        description="Эпоха исследования: случайные эпизоды тарифа для сети действия.",
    )
    parser.add_argument("--config", default="config.yaml", help="путь к конфигу YAML")
    parser.add_argument("--seed", type=int, default=None, help="seed (по умолчанию из конфига)")
    parser.add_argument("--db", default=None, help="путь БД (по умолчанию ml.action.db)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Точка входа: guard непустой ``trips`` и артефакта планирования — exit 2."""

    args = _parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg.seed if args.seed is None else args.seed
    db_path = cfg.ml.action.db if args.db is None else args.db
    return run_exploration(cfg, seed=seed, db_path=db_path)


if __name__ == "__main__":
    raise SystemExit(main())
