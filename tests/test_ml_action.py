"""Сеть действия: примеры, обучение, оценка, живой прогноз."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from common.config import AppConfig
from common.timeutil import add_minutes
from ml.__main__ import main
from ml.action import (
    ActionNet,
    ActionPredictor,
    collect_action_examples,
    masked_window,
    train_action_model,
)
from ml.dataset import FEATURE_MANIFEST, SqliteRowSource, build_window, world_start
from ml.model import MLPTrunk
from simulator.policy import LiveRowSource
from storage.db import connect
from storage.schema import init_db

PRICE = FEATURE_MANIFEST.index("price_multiplier")
START = datetime(2026, 11, 2)


def _cfg(**ml: object) -> AppConfig:
    """Мини-конфиг: окно 1 час, удержание 30 минут, маленькая MLP."""

    base = {
        "seed": 1,
        "city": {
            "zones": [
                {
                    "id": 0,
                    "name": "a",
                    "archetype": "residential",
                    "attract_origin": 1.0,
                    "attract_dest": 1.0,
                    "map": {"x": 0.0, "y": 0.0},
                }
            ],
            "roads": [],
        },
        "ml": {
            "train_days": 2,
            "val_days": 1,
            "test_days": 1,
            "window_hours": 1,
            "mlp_hidden": [16, 128],
            "dropout": 0.0,
            "max_epochs": 2,
            "patience": 2,
            "batch_size": 64,
            "zone_embed_dim": 4,
        },
    }
    base["ml"].update(ml)
    return AppConfig.model_validate(base)


def _insert(
    conn, ts: datetime, *, requests: int, unfulfilled: int, price: float, event: str = ""
) -> None:
    """Одна строка метрик зоны 0."""

    conn.execute(
        "INSERT INTO zone_metrics_5min (ts, zone_id, requests, completed, unfulfilled,"
        " free_drivers, busy_drivers, avg_wait_min, supply_demand_ratio, is_rain, event,"
        " price_multiplier) VALUES (?, 0, ?, ?, ?, 4, 1, 1.0, 1.0, 0, ?, ?)",
        (
            ts.strftime("%Y-%m-%d %H:%M:%S"),
            requests,
            requests - unfulfilled,
            unfulfilled,
            event,
            price,
        ),
    )


def _fill(conn, start: datetime, count: int, price: float = 1.0) -> None:
    """Ровная история: 10 заказов, без вреда."""

    for index in range(count):
        _insert(conn, add_minutes(start, index * 5), requests=10, unfulfilled=0, price=price)


def _db(path: Path, rows: list[tuple[datetime, int, int, float, str]]) -> None:
    """БД из явных строк (requests, unfulfilled, price, event)."""

    conn = connect(str(path))
    init_db(conn)
    for ts, requests, unfulfilled, price, event in rows:
        _insert(conn, ts, requests=requests, unfulfilled=unfulfilled, price=price, event=event)
    conn.commit()
    conn.close()


def test_varying_tariff_excluded(tmp_path: Path) -> None:
    """Непостоянные 6 бакетов не дают пример; постоянный хвост — даёт."""

    cfg = _cfg()
    start = world_start(cfg)
    rows = []
    for index in range(20):
        moment = add_minutes(start, index * 5)
        if index < 12:
            price = 1.0
        elif index < 14:
            price = 1.0
        else:
            price = 1.3
        rows.append((moment, 10, 0, price, ""))
    # бакеты 12..17: 1, 1, 1.3, 1.3, 1.3, 1.3 — не постоянны
    # бакеты 14..19: все 1.3 — постоянны, если хватает строк
    for index in range(20, 26):
        rows.append((add_minutes(start, index * 5), 10, 0, 1.3, ""))
    db = tmp_path / "mini.db"
    _db(db, rows)
    episodes = tmp_path / "mini.episodes.csv"
    episodes.write_text("zone_id,start_ts,end_ts,mult\n", encoding="utf-8")
    data = collect_action_examples(db, episodes, cfg)
    closed = data.roles["train"].closed_ts
    decision_b = add_minutes(start, 12 * 5)
    decision_later = add_minutes(start, 14 * 5)
    assert add_minutes(decision_b, -5) not in closed
    assert add_minutes(decision_later, -5) in closed


def test_targets_are_sums(tmp_path: Path) -> None:
    """harm и requests — суммы шести бакетов горизонта."""

    cfg = _cfg()
    start = world_start(cfg)
    rows = []
    for index in range(12):
        rows.append((add_minutes(start, index * 5), 10, 0, 1.0, ""))
    harm_seq = [0, 1, 0, 2, 0, 0]
    for offset, harm in enumerate(harm_seq):
        rows.append((add_minutes(start, (12 + offset) * 5), 10, harm, 1.0, ""))
    db = tmp_path / "sums.db"
    _db(db, rows)
    episodes = tmp_path / "sums.episodes.csv"
    episodes.write_text("zone_id,start_ts,end_ts,mult\n", encoding="utf-8")
    data = collect_action_examples(db, episodes, cfg)
    closed = add_minutes(start, 11 * 5)
    position = data.roles["train"].closed_ts.index(closed)
    assert data.roles["train"].harm[position] == pytest.approx(3)
    assert data.roles["train"].requests[position] == pytest.approx(60)


def test_price_history_masked(tmp_path: Path) -> None:
    """Канал тарифа обнулён до нормализации, остальные признаки совпадают с окном M3."""

    cfg = _cfg()
    start = world_start(cfg)
    rows = []
    for index in range(18):
        price = 1.3 if index < 12 else 1.0
        rows.append((add_minutes(start, index * 5), 10, 0, price, ""))
    db = tmp_path / "mask.db"
    _db(db, rows)
    episodes = tmp_path / "mask.episodes.csv"
    episodes.write_text("zone_id,start_ts,end_ts,mult\n", encoding="utf-8")
    data = collect_action_examples(db, episodes, cfg)
    closed = add_minutes(start, 11 * 5)
    position = data.roles["train"].closed_ts.index(closed)
    raw = data.roles["train"].raw_windows[position]
    assert np.all(raw[:, PRICE] == 0.0)
    source = SqliteRowSource(db)
    plain = build_window(source, 0, closed, window_hours=1)
    assert plain is not None
    other = [index for index in range(plain.shape[1]) if index != PRICE]
    assert np.allclose(raw[:, other], plain[:, other])


def test_future_does_not_change_features(tmp_path: Path) -> None:
    """Правка метрик после бакета b меняет только цели."""

    cfg = _cfg()
    start = world_start(cfg)
    rows = [(add_minutes(start, index * 5), 10, 0, 1.0, "") for index in range(20)]
    db = tmp_path / "leak.db"
    _db(db, rows)
    episodes = tmp_path / "leak.episodes.csv"
    episodes.write_text("zone_id,start_ts,end_ts,mult\n", encoding="utf-8")
    before = collect_action_examples(db, episodes, cfg)
    closed = add_minutes(start, 11 * 5)
    position = before.roles["train"].closed_ts.index(closed)
    window_before = before.roles["train"].raw_windows[position].copy()
    harm_before = float(before.roles["train"].harm[position])
    conn = connect(str(db))
    conn.execute(
        "UPDATE zone_metrics_5min SET unfulfilled = 4, requests = 3 WHERE ts >= ?",
        ((add_minutes(start, 12 * 5)).strftime("%Y-%m-%d %H:%M:%S"),),
    )
    conn.commit()
    conn.close()
    after = collect_action_examples(db, episodes, cfg)
    position_after = after.roles["train"].closed_ts.index(closed)
    assert np.allclose(window_before, after.roles["train"].raw_windows[position_after])
    assert after.roles["train"].harm[position_after] != pytest.approx(harm_before)


def test_training_is_deterministic(tmp_path: Path) -> None:
    """Два обучения на одной эпохе с одним seed дают одни веса."""

    cfg = _cfg()
    db = tmp_path / "train.db"
    conn = connect(str(db))
    init_db(conn)
    _fill(conn, world_start(cfg), 2 * 288, price=1.0)
    conn.commit()
    conn.close()
    episodes = tmp_path / "train.episodes.csv"
    episodes.write_text("zone_id,start_ts,end_ts,mult\n", encoding="utf-8")
    data = collect_action_examples(db, episodes, cfg)
    first = train_action_model(data, cfg.ml)
    second = train_action_model(data, cfg.ml)
    for left, right in zip(
        first.model.state_dict().values(),
        second.model.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(left, right)
    assert first.history == second.history


def test_output_shape_nonnegative() -> None:
    """Батч из n окон даёт две неотрицательные интенсивности длины n."""

    cfg = _cfg()
    model = ActionNet(MLPTrunk(cfg.ml, n_zones=1), n_mults=4)
    windows = torch.zeros(5, 12, 17)
    zones = torch.zeros(5, dtype=torch.long)
    action = torch.zeros(5, dtype=torch.long)
    logs = torch.zeros(5)
    model.eval()
    with torch.no_grad():
        rates = torch.exp(model(windows, zones, action, logs))
    assert rates.shape == (5, 2)
    assert torch.all(rates >= 0)


def test_cli_eval_and_guards(tmp_path: Path) -> None:
    """action-train и action-eval на мини-эпохе; без эпохи и без артефакта — exit 2."""

    cfg = _cfg()
    root = tmp_path / "art"
    db = tmp_path / "epoch.db"
    conn = connect(str(db))
    init_db(conn)
    _fill(conn, world_start(cfg), 4 * 288, price=1.0)
    # Один эпизод ×1.30 на тест-дне, чтобы в кривой была вторая ступень.
    test_start = add_minutes(world_start(cfg), 3 * 1440)
    for index in range(12):
        conn.execute(
            "UPDATE zone_metrics_5min SET price_multiplier = 1.30 WHERE ts = ?",
            (add_minutes(test_start, (20 + index) * 5).strftime("%Y-%m-%d %H:%M:%S"),),
        )
    conn.commit()
    conn.close()
    episodes = db.with_name("epoch.episodes.csv")
    episodes.write_text(
        "zone_id,start_ts,end_ts,mult\n"
        f"0,{add_minutes(test_start, 20 * 5).strftime('%Y-%m-%d %H:%M:%S')},"
        f"{add_minutes(test_start, 32 * 5).strftime('%Y-%m-%d %H:%M:%S')},1.30\n",
        encoding="utf-8",
    )
    cfg = cfg.model_copy(
        update={
            "ml": cfg.ml.model_copy(
                update={
                    "db": str(db),
                    "artifacts_root": str(root),
                    "train_days": 3,
                    "val_days": 1,
                    "test_days": 1,
                    "action": cfg.ml.action.model_copy(update={"db": str(db)}),
                }
            )
        }
    )
    config = tmp_path / "config.yaml"
    import yaml

    config.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True),
        encoding="utf-8",
    )
    assert main(["action-train", "--config", str(config)]) == 0
    assert main(["action-eval", "--config", str(config)]) == 0
    payload = json.loads(next((root / "action").glob("eval-*.json")).read_text(encoding="utf-8"))
    assert set(payload) == {"counts", "effect_curve", "danger_top10", "monotonicity"}
    mults = [row["mult"] for row in payload["effect_curve"]]
    assert mults == pytest.approx([1.0, 1.15, 1.30, 1.50])
    missing = tmp_path / "no-db.yaml"
    broken = cfg.model_copy(
        update={
            "ml": cfg.ml.model_copy(
                update={
                    "action": cfg.ml.action.model_copy(update={"db": str(tmp_path / "absent.db")})
                }
            )
        }
    )
    missing.write_text(
        yaml.safe_dump(broken.model_dump(mode="json"), allow_unicode=True),
        encoding="utf-8",
    )
    assert main(["action-train", "--config", str(missing)]) == 2
    empty = cfg.model_copy(
        update={"ml": cfg.ml.model_copy(update={"artifacts_root": str(tmp_path / "empty-art")})}
    )
    empty_path = tmp_path / "empty.yaml"
    empty_path.write_text(
        yaml.safe_dump(empty.model_dump(mode="json"), allow_unicode=True), encoding="utf-8"
    )
    assert main(["action-eval", "--config", str(empty_path)]) == 2
    assert not (tmp_path / "empty-art").exists()


def test_live_predictor_matches_offline_and_warmup(tmp_path: Path) -> None:
    """Живой прогноз совпадает с офлайном; до 12 закрытых бакетов прогноза нет."""

    cfg = _cfg(max_epochs=1)
    db = tmp_path / "live.db"
    conn = connect(str(db))
    init_db(conn)
    _fill(conn, world_start(cfg), 2 * 288)
    conn.commit()
    conn.close()
    episodes = tmp_path / "live.episodes.csv"
    episodes.write_text("zone_id,start_ts,end_ts,mult\n", encoding="utf-8")
    cfg = cfg.model_copy(
        update={
            "ml": cfg.ml.model_copy(
                update={
                    "artifacts_root": str(tmp_path / "art"),
                    "action": cfg.ml.action.model_copy(update={"db": str(db)}),
                }
            )
        }
    )
    data = collect_action_examples(db, episodes, cfg)
    result = train_action_model(data, cfg.ml)
    from ml.action import save_action_artifact

    save_action_artifact(
        tmp_path / "art" / "action" / "mlp-v1-2026-01-01",
        model=result.model,
        data=data,
        result=result,
        ml_cfg=cfg.ml,
        force=False,
    )
    closed = data.roles["train"].closed_ts[0]
    offline = masked_window(
        SqliteRowSource(db), 0, closed, window_hours=cfg.ml.window_hours, agg_step_min=5
    )
    assert offline is not None
    from ml.action import forecast_rates

    expected = forecast_rates(result.model, data.scalers, offline, 0, data.mults)
    source = SqliteRowSource(db)
    predictor = ActionPredictor(source, cfg, artifacts_root=tmp_path / "art")
    live = predictor.predict(0, closed)
    assert live is not None
    for mult in data.mults:
        assert live[mult][0] == pytest.approx(expected[mult][0], abs=1e-6)
        assert live[mult][1] == pytest.approx(expected[mult][1], abs=1e-6)
    cold = LiveRowSource()
    cold_predictor = ActionPredictor(cold, cfg, artifacts_root=tmp_path / "art")
    assert cold_predictor.predict(0, world_start(cfg)) is None
