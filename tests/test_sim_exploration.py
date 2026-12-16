"""Эпоха исследования: эпизоды тарифа, основа, сигнал, детерминизм."""

import json
import sqlite3
from pathlib import Path

import pytest

from common.config import AppConfig
from common.timeutil import add_minutes
from ml.dataset import world_start
from simulator.branches import generate_branch
from simulator.exploration import ExplorationPricer, main, run_exploration
from storage.csv_export import export_table
from storage.db import connect
from storage.schema import init_db


def _world(*, explore_base: str = "none") -> AppConfig:
    """Короткий мир без дождя и инъекций: тариф мира равен 1."""

    payload: dict = {
        "seed": 3,
        "city": {
            "zones": [
                {
                    "id": 0,
                    "name": "a",
                    "archetype": "residential",
                    "attract_origin": 1.0,
                    "attract_dest": 1.0,
                    "map": {"x": 0.0, "y": 0.0},
                },
                {
                    "id": 1,
                    "name": "b",
                    "archetype": "business",
                    "attract_origin": 1.2,
                    "attract_dest": 1.4,
                    "map": {"x": 10.0, "y": 0.0},
                },
            ],
            "roads": [{"from_zone": 0, "to_zone": 1, "minutes": 8.0}],
        },
        "population": {"scale": 1.0},
        "drivers": {"count": 3, "wait_limit_min": 8},
        "demand": {"base_rate": 1.5},
        "weather": {
            "rain_day_chance": 0.4,
            "episode_start_h": [0, 0],
            "episode_duration_h": [2, 2],
        },
        "pricing": {"surge_injection": {"day_chance": 0.0}},
        "ml": {
            "train_days": 2,
            "val_days": 1,
            "test_days": 1,
            "action": {"explore": {"base": explore_base}},
        },
    }
    return AppConfig.model_validate(payload)


def _bind(pricer: ExplorationPricer) -> None:
    """Тариф мира — константа 1, без движка."""

    def world_tariff(zone_id: int, t) -> float:
        return 1.0

    pricer._world_tariff = world_tariff


def test_episode_draw_ignores_zone_order() -> None:
    """Розыгрыш одной пары (зона, бакет) не зависит от того, какую зону спросили раньше."""

    cfg = _world()
    start = world_start(cfg)
    forward = ExplorationPricer(cfg, cfg.seed)
    backward = ExplorationPricer(cfg, cfg.seed)
    _bind(forward)
    _bind(backward)
    for step in range(40):
        moment = add_minutes(start, step * 5)
        for zone_id in (0, 1):
            forward.price(zone_id, moment)
        for zone_id in (1, 0):
            backward.price(zone_id, moment)
    assert forward.episodes == backward.episodes


def test_episode_tariff_and_base_none(tmp_path: Path) -> None:
    """Эпизод ×1.30 держит тариф; вне эпизодов даже дефицит не поднимает цену."""

    cfg = _world()
    db = tmp_path / "epoch.db"
    assert run_exploration(cfg, seed=cfg.seed, db_path=str(db)) == 0
    meta = json.loads((tmp_path / "epoch.meta.json").read_text(encoding="utf-8"))
    episodes = (tmp_path / "epoch.episodes.csv").read_text(encoding="utf-8").splitlines()[1:]
    target = next(line for line in episodes if line.endswith(",1.30"))
    zone_id, start, end, _mult = target.split(",")
    conn = sqlite3.connect(db)
    try:
        inside = conn.execute(
            "SELECT price_multiplier FROM zone_metrics_5min"
            " WHERE zone_id = ? AND ts >= ? AND ts < ?",
            (int(zone_id), start, end),
        ).fetchall()
        assert inside
        assert all(abs(row[0] - 1.30) < 1e-6 for row in inside)
        outside = conn.execute(
            "SELECT ts, zone_id, requests, free_drivers, unfulfilled, price_multiplier"
            " FROM zone_metrics_5min"
        ).fetchall()
    finally:
        conn.close()
    covered = {
        (int(line.split(",")[0]), line.split(",")[1], line.split(",")[2]) for line in episodes
    }

    def in_episode(zone: int, ts: str) -> bool:
        return any(zone == item[0] and item[1] <= ts < item[2] for item in covered)

    deficit_outside = [
        row
        for row in outside
        if not in_episode(row[1], row[0]) and (row[3] / max(row[2], 1) < 0.5 or row[4] > 0)
    ]
    assert deficit_outside
    assert all(abs(row[5] - 1.0) < 1e-9 for row in deficit_outside)
    assert meta["explore_base"] == "none"
    raised = [row for row in outside if row[5] > 1.0 + 1e-9]
    assert raised
    assert all(in_episode(row[1], row[0]) for row in raised)


def test_reactive_base_suppressed_by_flat_episode(tmp_path: Path) -> None:
    """Эпизод ×1.0 гасит реактивную надбавку, вне эпизода дефицит её включает."""

    cfg = _world(explore_base="reactive")
    db = tmp_path / "reactive.db"
    assert run_exploration(cfg, seed=cfg.seed, db_path=str(db)) == 0
    episodes = (tmp_path / "reactive.episodes.csv").read_text(encoding="utf-8").splitlines()[1:]
    flat = next(line for line in episodes if line.endswith(",1.00"))
    zone_id, start, end, _mult = flat.split(",")
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT ts, zone_id, requests, free_drivers, unfulfilled, price_multiplier"
            " FROM zone_metrics_5min WHERE zone_id = ?",
            (int(zone_id),),
        ).fetchall()
    finally:
        conn.close()
    inside = [row for row in rows if start <= row[0] < end]
    deficit_inside = [row for row in inside if row[3] / max(row[2], 1) < 0.5 or row[4] > 0]
    assert deficit_inside
    assert all(abs(row[5] - 1.0) < 1e-9 for row in deficit_inside)
    outside = [row for row in rows if not (start <= row[0] < end)]
    deficit_outside = [row for row in outside if row[3] / max(row[2], 1) < 0.5 or row[4] > 0]
    assert any(abs(row[5] - 1.30) < 1e-6 for row in deficit_outside)


def test_coverage_and_repeat_and_weather(tmp_path: Path) -> None:
    """7 суток: доля 0.18±0.03, все ступени, повтор побайтово равен, погода как у a-base."""

    cfg = _world()
    cfg = cfg.model_copy(
        update={"ml": cfg.ml.model_copy(update={"train_days": 5, "val_days": 1, "test_days": 2})}
    )
    first = tmp_path / "a.db"
    second = tmp_path / "b.db"
    assert run_exploration(cfg, seed=cfg.seed, db_path=str(first)) == 0
    assert run_exploration(cfg, seed=cfg.seed, db_path=str(second)) == 0
    meta = json.loads((tmp_path / "a.meta.json").read_text(encoding="utf-8"))
    assert abs(meta["episode_share"] - 0.18) <= 0.03
    assert all(count > 0 for count in meta["episodes_by_mult"].values())
    for table in ("trips", "zone_metrics_5min"):
        left = tmp_path / f"left-{table}.csv"
        right = tmp_path / f"right-{table}.csv"
        export_table(sqlite3.connect(first), table, str(left))
        export_table(sqlite3.connect(second), table, str(right))
        assert left.read_bytes() == right.read_bytes()
    assert (tmp_path / "a.episodes.csv").read_bytes() == (tmp_path / "b.episodes.csv").read_bytes()

    base = tmp_path / "base.db"
    assert (
        generate_branch("a-base", cfg, seed=cfg.seed, days=7, db_path=str(base), shadow=False)
        is not None
    )
    conn_e = sqlite3.connect(first)
    conn_a = sqlite3.connect(base)
    try:
        rain_e = conn_e.execute(
            "SELECT ts, zone_id, is_rain, event FROM zone_metrics_5min ORDER BY ts, zone_id"
        ).fetchall()
        rain_a = conn_a.execute(
            "SELECT ts, zone_id, is_rain, event FROM zone_metrics_5min ORDER BY ts, zone_id"
        ).fetchall()
    finally:
        conn_e.close()
        conn_a.close()
    assert rain_e == rain_a


def test_signal_like_branch_e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Канал both: доля сигнала > 0 при стабе; без каталога mlp прогон не начинается."""

    planning = tmp_path / "planning"
    (planning / "mlp-v1-stub").mkdir(parents=True)
    cfg = _world()
    cfg = cfg.model_copy(
        update={
            "ml": cfg.ml.model_copy(
                update={
                    "planning": cfg.ml.planning.model_copy(update={"artifacts_root": str(planning)})
                }
            ),
            "policy": cfg.policy.model_copy(update={"channel": "both"}),
        }
    )

    class StubPlanning:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return

        def predict(self, zone_id: int, ts) -> float:
            return 0.99

    monkeypatch.setattr("simulator.policy.PlanningPredictor", StubPlanning)
    db = tmp_path / "signal.db"
    assert run_exploration(cfg, seed=cfg.seed, db_path=str(db)) == 0
    meta = json.loads((tmp_path / "signal.meta.json").read_text(encoding="utf-8"))
    assert meta["signal_fire_rate"] > 0

    empty = _world()
    empty = empty.model_copy(
        update={
            "ml": empty.ml.model_copy(
                update={
                    "planning": empty.ml.planning.model_copy(
                        update={"artifacts_root": str(tmp_path / "missing")}
                    )
                }
            ),
            "policy": empty.policy.model_copy(update={"channel": "both"}),
        }
    )
    blocked = tmp_path / "blocked.db"
    assert run_exploration(empty, seed=empty.seed, db_path=str(blocked)) == 2
    conn = connect(str(blocked))
    init_db(conn)
    assert conn.execute("SELECT COUNT(*) FROM trips").fetchone()[0] == 0
    assert not (tmp_path / "blocked.episodes.csv").exists()


def test_nonempty_trips_guard(tmp_path: Path) -> None:
    """Непустая trips: exit 2, перечень не перезаписывается."""

    cfg = _world()
    db = tmp_path / "busy.db"
    conn = connect(str(db))
    init_db(conn)
    conn.execute(
        "INSERT INTO trips (created_at, origin_zone, dest_zone, status, price_multiplier)"
        " VALUES ('2026-11-02 00:00:00', 0, 1, 'completed', 1.0)"
    )
    conn.commit()
    marker = tmp_path / "busy.episodes.csv"
    marker.write_text("keep\n", encoding="utf-8")
    assert main(["--config", _dump(tmp_path, cfg), "--db", str(db)]) == 2
    assert marker.read_text(encoding="utf-8") == "keep\n"


def _dump(tmp_path: Path, cfg: AppConfig) -> str:
    """Записать конфиг и вернуть путь."""

    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True),
        encoding="utf-8",
    )
    return str(path)
