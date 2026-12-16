"""Тесты δ-калибровки честности (change ``m6-worlds``, задачи 1.1–1.5).

Чистые функции (задача 1.1): доля срабатываний ``fire_fraction`` на рукописных
массивах — монотонность по δ, сохранение исходной частоты при δ = 0; подбор
``fit_delta`` — вывод частоты 0.30 к цели 0.10 в допуске ±1 п.п. и честный
признак недостижения на вырожденном распределении (все p равны, риск §8.4).

Сбор val-примеров (задача 1.2): ключи val-роли лежат в валидационных днях
(границы ``train_days``/``val_days`` из снимка артефакта), наборы пар одинаковы
у обоих семейств — одна машина сбора.

Процедура и артефакты (задача 1.3): json создан, частоты обоих семейств после
калибровки в ``target ± 1 п.п.``, повторный вызов даёт побайтово тот же json;
нет каталога семейства — исключение до записи, json не создан.

Правка конфига (задача 1.4): diff ограничен строкой ``shift:``, round-trip
``load_config`` даёт сдвиги из json; строка не найдена — исключение, файл не
тронут.

CLI (задача 1.5): argv-вызов на мини-артефактах — exit 0, json и конфиг
обновлены; отсутствие артефактов — exit 2, stderr непуст, артефакты не созданы.

Мини-эпоха и артефакты — приём ``tests/test_ml_infer.py``: 3 дня × 288 бакетов
(данные в зонах 0/1), гиперпараметры сходятся за секунды; реальная эпоха не
трогается.
"""

import json
import math
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from common.config import AppConfig, MlCfg, PolicyCfg, load_config
from ml.dataset import SqliteRowSource
from ml.infer import collect_role_examples, load_model_artifact
from ml.planning import prepare_planning_data, save_planning_artifacts, train_planning
from ml.train import model_version_for, prepare_training_data, save_model_artifacts, train_model
from simulator.policy import LiveRowSource, PlanningSignalContour
from simulator.policy_calibration import (
    TOLERANCE,
    calibrate_live,
    calibrate_shifts,
    calibrate_signal,
    fire_fraction,
    fit_delta,
    fit_live,
    fit_threshold,
    main,
    threshold_fire_fraction,
    update_config_hybrid_threshold,
    update_config_shift,
    update_config_threshold,
)
from storage.db import connect
from storage.repo import insert_zone_metrics
from storage.schema import init_db

SIM_START = datetime(2026, 11, 2)
"""Старт мира мини-БД (дефолт engine.sim_start конфига, понедельник)."""

CITY_ZONES = tuple(range(6))
"""Зоны города конфига по умолчанию; данные паттерна есть только в 0/1."""

STAIRS = PolicyCfg().stairs
"""Ступени прил. А — дефолты модели конфига (эталон = дефолты)."""

REFERENCE_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
"""Эталонный конфиг репозитория — источник копий для тестов правки."""

NEW_SHIFT = {"mlp": 0.123, "lstm": -0.082}
"""Подобранные δ для тестов правки конфига (не нули — видно саму замену)."""


# ---------------------------------------------------------------------------
# Фабрика мини-эпохи и артефактов (приём tests/test_ml_infer.py)
# ---------------------------------------------------------------------------


def _ml_cfg() -> MlCfg:
    """Тестовые гиперпараметры: роли 2/1/1 дня, окно 1 ч, малая сеть."""

    return MlCfg(
        train_days=2,
        val_days=1,
        test_days=1,
        window_hours=1,
        mlp_hidden=[16, 128],
        lstm_hidden=8,
        dropout=0.0,
        lr=0.01,
        batch_size=128,
        max_epochs=4,
        patience=4,
        seed=42,
    )


def _fill_pattern_db(db_path: Path) -> None:
    """Мини-эпоха с закономерностью: 3 дня × 288 бакетов, зоны 0/1."""

    conn = connect(str(db_path))
    init_db(conn)
    rows: list[dict] = []
    t = SIM_START
    end = SIM_START + timedelta(days=3) - timedelta(minutes=5)
    while t <= end:
        j = int((t - SIM_START).total_seconds()) // 300
        for zone_id in (0, 1):
            requests = 3 + int(round(3.0 * np.sin(2.0 * np.pi * (j % 96) / 96.0))) + zone_id
            free_drivers = 4 + (j % 3) + zone_id
            unfulfilled = 1 if requests >= 6 else 0
            rows.append(
                {
                    "ts": t,
                    "zone_id": zone_id,
                    "requests": requests,
                    "completed": requests - unfulfilled,
                    "unfulfilled": unfulfilled,
                    "free_drivers": free_drivers,
                    "busy_drivers": j % 4,
                    "avg_wait_min": (j % 5) * 0.5,
                    "supply_demand_ratio": free_drivers / max(requests, 1),
                    "is_rain": 1 if j % 29 == 0 else 0,
                    "event": "",
                    "price_multiplier": 1.0,
                }
            )
        t = t + timedelta(minutes=5)
    insert_zone_metrics(conn, rows)
    conn.close()


@pytest.fixture
def pattern_db(tmp_path: Path) -> Path:
    """Мини-эпоха с закономерностью: 3 дня, зоны 0/1."""

    path = tmp_path / "pattern.db"
    _fill_pattern_db(path)
    return path


def _train_and_save(artifacts_root: Path, db_path: Path, arch: str) -> Path:
    """Обучить архитектуру на мини-эпохе и записать каталог артефакта."""

    ml_cfg = _ml_cfg()
    data = prepare_training_data(db_path, ml_cfg, zones=list(CITY_ZONES), start=SIM_START)
    result = train_model(arch, data, ml_cfg)
    version = model_version_for(arch, today=date(2026, 1, 1))
    model_dir = artifacts_root / version
    save_model_artifacts(
        model_dir,
        model_version=version,
        arch=arch,
        model=result.model,
        data=data,
        result=result,
        ml_cfg=ml_cfg,
    )
    return model_dir


@pytest.fixture
def artifacts_root(pattern_db: Path, tmp_path: Path) -> Path:
    """Корень артефактов с каталогами обоих семейств."""

    root = tmp_path / "artifacts"
    root.mkdir()
    _train_and_save(root, pattern_db, "mlp")
    _train_and_save(root, pattern_db, "lstm")
    return root


# ---------------------------------------------------------------------------
# 1.1 Чистая функция доли и подбор δ
# ---------------------------------------------------------------------------


def test_fire_fraction_delta_zero_preserves_rate() -> None:
    """δ = 0 сохраняет исходную частоту: доля p ≥ min(p_min) считается вручную."""

    probs = np.array([0.10, 0.39, 0.40, 0.55, 0.80, 0.95])
    # Порог включается: 0.40/0.55/0.80/0.95 из шести срабатывают (4/6 ≈ 0.667).
    manual = float(np.mean(probs >= min(stair.p_min for stair in STAIRS)))
    assert manual == pytest.approx(4 / 6)
    assert fire_fraction(probs, 0.0, STAIRS) == pytest.approx(manual)


def test_fire_fraction_monotone_in_delta() -> None:
    """Доля срабатываний не убывает по δ — основание бинарного поиска."""

    probs = np.linspace(0.05, 0.55, 1000)
    fractions = [fire_fraction(probs, delta, STAIRS) for delta in np.linspace(-1.0, 1.0, 41)]
    assert all(b >= a for a, b in zip(fractions, fractions[1:]))
    assert fractions[0] == pytest.approx(0.0)  # δ = −1 гасит все ступени
    assert fractions[-1] == pytest.approx(1.0)  # δ = +1 зажигает все


def test_fit_delta_brings_030_to_010() -> None:
    """Частота 0.30 выводится к цели 0.10: δ < 0, итог в допуске ±1 п.п. и не 0.30.

    Равномерная сетка на [0.05, 0.55]: при δ = 0 ступень ≥ 0.40 активна в ~30 %,
    шаг доли 1/1000 ≪ допуска — цель достижима.
    """

    probs = np.linspace(0.05, 0.55, 1000)
    assert fire_fraction(probs, 0.0, STAIRS) == pytest.approx(0.30, abs=0.01)

    fit = fit_delta(probs, target=0.10, stairs=STAIRS, tolerance=TOLERANCE)

    assert fit.target_reached is True
    assert fit.delta < 0.0
    assert abs(fit.fire_rate - 0.10) <= TOLERANCE
    assert fit.fire_rate != pytest.approx(0.30)


def test_fit_delta_degenerate_reports_not_reached() -> None:
    """Вырожденное распределение (все p равны): признак недостижения и наилучший δ.

    Все p = 0.5: доля при любом δ равна 0 или 1 — допуск ±0.01 от цели 0.10
    недостижим; фиксируется наилучшая достигнутая частота (0.0) без исключений.
    """

    probs = np.full(10, 0.5)

    fit = fit_delta(probs, target=0.10, stairs=STAIRS, tolerance=TOLERANCE)

    assert fit.target_reached is False
    assert fit.fire_rate == 0.0  # наилучшее из достижимых: гасить все ступени
    assert -1.0 <= fit.delta < min(stair.p_min for stair in STAIRS) - 0.5


# ---------------------------------------------------------------------------
# 1.2 Публичный сбор val-примеров
# ---------------------------------------------------------------------------


def test_collect_val_examples_in_val_days(pattern_db: Path, artifacts_root: Path) -> None:
    """Ключи val-роли лежат в валидационных днях — хвосте train-эпохи
    (для мини-снимка 2/1 — день 2; для эталона 30/2 это дни 29–30)."""

    artifact_mlp_dir = next(iter(artifacts_root.glob("mlp-v1-*")))

    artifact = load_model_artifact(artifact_mlp_dir, n_zones=len(CITY_ZONES))
    examples = collect_role_examples(
        SqliteRowSource(pattern_db),
        artifact.ml_cfg,
        zones=list(CITY_ZONES),
        start=SIM_START,
        role="val",
    )

    first_day, last_day = (
        artifact.ml_cfg.train_days - artifact.ml_cfg.val_days,
        (artifact.ml_cfg.train_days),
    )
    lo = SIM_START + timedelta(days=first_day)
    hi = SIM_START + timedelta(days=last_day)
    assert len(examples.keys) > 0
    assert all(lo <= ts < hi for _, ts in examples.keys)


def test_collect_val_examples_same_pairs_both_families(
    pattern_db: Path, artifacts_root: Path
) -> None:
    """Наборы пар val-роли одинаковы у обоих семейств: снимки согласованы, сборщик один."""

    examples: dict[str, set[tuple[int, datetime]]] = {}
    for family in ("mlp", "lstm"):
        artifact_dir = next(iter(artifacts_root.glob(f"{family}-v1-*")))
        artifact = load_model_artifact(artifact_dir, n_zones=len(CITY_ZONES))
        got = collect_role_examples(
            SqliteRowSource(pattern_db),
            artifact.ml_cfg,
            zones=list(CITY_ZONES),
            start=SIM_START,
            role="val",
        )
        examples[family] = set(got.keys)
    assert examples["mlp"] == examples["lstm"]
    assert len(examples["mlp"]) > 0


def test_collect_role_examples_rejects_unknown_role(pattern_db: Path) -> None:
    """Неизвестная роль — ValueError (роли фиксированы сборщиком датасета)."""

    with pytest.raises(ValueError, match="роль"):
        collect_role_examples(
            SqliteRowSource(pattern_db),
            _ml_cfg(),
            zones=list(CITY_ZONES),
            start=SIM_START,
            role="holdout",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 1.3 Процедура калибровки и json-артефакт
# ---------------------------------------------------------------------------


def test_calibrate_shifts_writes_json(pattern_db: Path, artifacts_root: Path) -> None:
    """json создан: δ обоих семейств, частоты после калибровки в target ± 1 п.п.,
    факт достижения, имена каталогов, границы окна (дни 2–2 мини-снимка), горизонт."""

    cfg = AppConfig(ml=_ml_cfg())

    payload, json_path = calibrate_shifts(cfg, db_path=pattern_db, artifacts_root=artifacts_root)

    assert json_path == artifacts_root / "policy-calibration.json"
    assert json_path.is_file()
    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert stored == payload
    assert payload["target_fire_rate"] == pytest.approx(0.10)
    assert payload["tolerance"] == pytest.approx(TOLERANCE)
    assert payload["window_days"] == {"first_day": 2, "last_day": 2}
    assert payload["horizon_min"] == cfg.policy.horizon_min
    for family in ("mlp", "lstm"):
        entry = payload["families"][family]
        assert entry["target_reached"] is True
        assert abs(entry["fire_rate_after"] - payload["target_fire_rate"]) <= TOLERANCE
        assert entry["artifact_dir"] == f"{family}-v1-2026-01-01"
    assert payload["shift"]["mlp"] == payload["families"]["mlp"]["delta"]
    assert payload["shift"]["lstm"] == payload["families"]["lstm"]["delta"]
    # Частота до калибровки (δ = 0) — исходная, существенно выше цели.
    assert payload["families"]["mlp"]["fire_rate_before"] > payload["target_fire_rate"]
    assert payload["families"]["lstm"]["fire_rate_before"] > payload["target_fire_rate"]


def test_calibrate_shifts_is_deterministic(pattern_db: Path, artifacts_root: Path) -> None:
    """Повторный вызов даёт побайтово тот же json."""

    cfg = AppConfig(ml=_ml_cfg())
    calibrate_shifts(cfg, db_path=pattern_db, artifacts_root=artifacts_root)
    first = (artifacts_root / "policy-calibration.json").read_bytes()

    calibrate_shifts(cfg, db_path=pattern_db, artifacts_root=artifacts_root)
    second = (artifacts_root / "policy-calibration.json").read_bytes()

    assert first == second


def test_calibrate_shifts_missing_artifact_guard(pattern_db: Path, tmp_path: Path) -> None:
    """Нет каталога семейства lstm — FileNotFoundError до записи, json не создан."""

    root = tmp_path / "artifacts"
    root.mkdir()
    _train_and_save(root, pattern_db, "mlp")  # lstm отсутствует

    cfg = AppConfig(ml=_ml_cfg())
    with pytest.raises(FileNotFoundError, match="lstm"):
        calibrate_shifts(cfg, db_path=pattern_db, artifacts_root=root)
    assert not (root / "policy-calibration.json").exists()


# ---------------------------------------------------------------------------
# 1.4 Точечная правка policy.shift в config.yaml
# ---------------------------------------------------------------------------


def test_update_config_shift_touches_only_shift_line(tmp_path: Path) -> None:
    """Правка меняет ровно строку ``shift:`` (комментарий строки и прочий файл
    сохраняются); round-trip: ``load_config`` даёт записанные сдвиги."""

    config_path = tmp_path / "config.yaml"
    shutil.copy(REFERENCE_CONFIG, config_path)
    before = config_path.read_text(encoding="utf-8").splitlines()

    update_config_shift(config_path, NEW_SHIFT)

    after = config_path.read_text(encoding="utf-8").splitlines()
    assert len(after) == len(before)
    changed = [i for i, (old, new) in enumerate(zip(before, after)) if old != new]
    assert changed == [
        before.index(next(line for line in before if line.lstrip().startswith("shift:")))
    ]
    assert "shift: {mlp: 0.123, lstm: -0.082}" in after[changed[0]]
    assert "# δ-калибровка частоты срабатываний" in after[changed[0]]  # комментарий жив

    loaded = load_config(config_path)
    assert loaded.policy.shift["mlp"] == pytest.approx(NEW_SHIFT["mlp"])
    assert loaded.policy.shift["lstm"] == pytest.approx(NEW_SHIFT["lstm"])


def test_update_config_shift_missing_line_no_write(tmp_path: Path) -> None:
    """Конфиг без строки ``shift:`` в секции policy — исключение, файл не тронут."""

    config_path = tmp_path / "config.yaml"
    config_path.write_text("policy:\n  target_fire_rate: 0.10\n", encoding="utf-8")
    original = config_path.read_bytes()

    with pytest.raises(ValueError, match="shift"):
        update_config_shift(config_path, NEW_SHIFT)

    assert config_path.read_bytes() == original


def test_update_config_shift_missing_section_no_write(tmp_path: Path) -> None:
    """Секции policy нет вовсе — тот же отказ без записи."""

    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 42\n", encoding="utf-8")
    original = config_path.read_bytes()

    with pytest.raises(ValueError, match="shift"):
        update_config_shift(config_path, NEW_SHIFT)

    assert config_path.read_bytes() == original


# ---------------------------------------------------------------------------
# 1.5 CLI python -m simulator.policy_calibration
# ---------------------------------------------------------------------------


def _write_cli_config(path: Path, db_path: Path) -> Path:
    """Конфиг CLI: мини-гиперпараметры ml и policy со строкой shift в flow-формате
    (как в эталоне — правка рассчитана на эту строку)."""

    ml = {
        "db": str(db_path),
        "train_days": 2,
        "val_days": 1,
        "test_days": 1,
        "window_hours": 1,
        "mlp_hidden": [16, 128],
        "lstm_hidden": 8,
        "dropout": 0.0,
        "lr": 0.01,
        "batch_size": 128,
        "max_epochs": 4,
        "patience": 4,
        "seed": 42,
    }
    lines = [
        "ml:",
        *[f"  {key}: {json.dumps(value)}" for key, value in ml.items()],
        "policy:",
        "  shift: {mlp: 0.0, lstm: 0.0}  # δ-калибровка частоты срабатываний",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_cli_calibrates(pattern_db: Path, artifacts_root: Path, tmp_path: Path, capsys) -> None:
    """argv-вызов на мини-артефактах: exit 0, json и конфиг обновлены, печать δ."""

    config_path = _write_cli_config(tmp_path / "config.yaml", pattern_db)

    rc = main(
        [
            "--config",
            str(config_path),
            "--db",
            str(pattern_db),
            "--artifacts-root",
            str(artifacts_root),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "family=mlp delta=" in captured.out
    assert "family=lstm delta=" in captured.out

    payload = json.loads((artifacts_root / "policy-calibration.json").read_text(encoding="utf-8"))
    loaded = load_config(config_path)
    assert loaded.policy.shift["mlp"] == pytest.approx(payload["shift"]["mlp"])
    assert loaded.policy.shift["lstm"] == pytest.approx(payload["shift"]["lstm"])
    assert "delta=0.000" not in captured.out  # δ подобраны, а не стартовые нули


def test_cli_missing_artifacts_exit_2(pattern_db: Path, tmp_path: Path, capsys) -> None:
    """Нет каталогов артефактов: exit 2, stderr непуст, json и конфиг не созданы/не тронуты."""

    config_path = _write_cli_config(tmp_path / "config.yaml", pattern_db)
    original = config_path.read_bytes()
    empty_root = tmp_path / "empty-artifacts"
    empty_root.mkdir()

    rc = main(
        [
            "--config",
            str(config_path),
            "--db",
            str(pattern_db),
            "--artifacts-root",
            str(empty_root),
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.err.strip() != ""
    assert not (empty_root / "policy-calibration.json").exists()
    assert config_path.read_bytes() == original


# ---------------------------------------------------------------------------
# change policy-driver-signal: порог сигнала водителям
# ---------------------------------------------------------------------------


def test_fit_threshold_brings_030_to_015() -> None:
    """Сценарий «Порог выводит долю к цели»: 0.30 при 0.5 → 0.15 ± 1 п.п.

    Распределение: 700 пар с вероятностью 0.2 и 300 равномерно в [0.5, 1.0] —
    при пороге 0.5 срабатывает ровно 30 %; цель 0.15 достижима сдвигом порога
    вверх (шаг доли 0.001 ≪ допуска).
    """

    probs = np.concatenate([np.full(700, 0.2), np.linspace(0.5, 1.0, 300)])
    assert threshold_fire_fraction(probs, 0.5) == pytest.approx(0.30)

    fit = fit_threshold(probs, 0.15)

    assert fit.target_reached is True
    assert fit.threshold > 0.5
    assert abs(fit.fire_rate - 0.15) <= TOLERANCE
    assert fit.fire_rate != pytest.approx(0.30)


def test_fit_threshold_degenerate_reports_not_reached() -> None:
    """Вырожденное распределение (все p равны) — признак недостижения без исключений."""

    fit = fit_threshold(np.full(10, 0.7), 0.15)

    assert fit.target_reached is False
    assert 0.0 <= fit.threshold <= 1.0


@pytest.fixture
def planning_artifacts_root(pattern_db: Path, tmp_path: Path) -> Path:
    """Корень артефактов планирования с каталогами обоих семейств (мини-эпоха)."""

    root = tmp_path / "planning-artifacts"
    root.mkdir()
    ml_cfg = _ml_cfg()
    data = prepare_planning_data(pattern_db, ml_cfg, zones=list(CITY_ZONES), start=SIM_START)
    for arch in ("mlp", "lstm"):
        result = train_planning(arch, data, ml_cfg)
        out = root / f"{arch}-v1-2026-01-01"
        save_planning_artifacts(
            out,
            model_version=out.name,
            family=arch,
            model=result.model,
            data=data,
            result=result,
            ml_cfg=ml_cfg,
        )
    return root


def test_calibrate_signal_writes_json(
    pattern_db: Path, planning_artifacts_root: Path, tmp_path: Path
) -> None:
    """json создан: пороги, доли, цель, допуск, окно, горизонт, каталоги (спека)."""

    cfg = AppConfig(ml=_ml_cfg())
    json_root = tmp_path / "artifacts"

    payload, json_path = calibrate_signal(
        cfg,
        db_path=pattern_db,
        planning_artifacts_root=planning_artifacts_root,
        artifacts_root=json_root,
    )

    assert json_path == json_root / "signal-calibration.json"
    assert json_path.is_file()
    assert json.loads(json_path.read_text(encoding="utf-8")) == payload
    assert payload["target_fire_rate"] == pytest.approx(0.15)
    assert payload["tolerance"] == pytest.approx(TOLERANCE)
    assert payload["horizon_min"] == cfg.policy.signal.horizon_min == 60
    assert payload["window_days"] == {"first_day": 2, "last_day": 2}
    assert set(payload["threshold"]) == {"mlp", "lstm"}
    assert payload["hybrid_threshold"] == payload["threshold"]
    for family in ("mlp", "lstm"):
        entry = payload["families"][family]
        assert 0.0 <= entry["threshold"] <= 1.0
        assert entry["artifact_dir"] == f"{family}-v1-2026-01-01"
        # Факт достижения согласован с записанной долей и целью.
        assert entry["target_reached"] == (
            abs(entry["fire_rate"] - payload["target_fire_rate"]) <= TOLERANCE
        )
        assert payload["threshold"][family] == entry["threshold"]


def test_calibrate_signal_is_deterministic(
    pattern_db: Path, planning_artifacts_root: Path, tmp_path: Path
) -> None:
    """Повторный вызов даёт побайтово тот же json."""

    cfg = AppConfig(ml=_ml_cfg())
    json_root = tmp_path / "artifacts"
    calibrate_signal(
        cfg,
        db_path=pattern_db,
        planning_artifacts_root=planning_artifacts_root,
        artifacts_root=json_root,
    )
    first = (json_root / "signal-calibration.json").read_bytes()

    calibrate_signal(
        cfg,
        db_path=pattern_db,
        planning_artifacts_root=planning_artifacts_root,
        artifacts_root=json_root,
    )
    second = (json_root / "signal-calibration.json").read_bytes()

    assert first == second


def test_calibrate_signal_missing_artifact_guard(pattern_db: Path, tmp_path: Path) -> None:
    """Нет каталога семейства планирования — FileNotFoundError до записи, json не создан."""

    root = tmp_path / "planning-artifacts"
    root.mkdir()  # пусто: ни mlp, ни lstm
    json_root = tmp_path / "artifacts"

    cfg = AppConfig(ml=_ml_cfg())
    with pytest.raises(FileNotFoundError, match="mlp"):
        calibrate_signal(
            cfg,
            db_path=pattern_db,
            planning_artifacts_root=root,
            artifacts_root=json_root,
        )
    assert not (json_root / "signal-calibration.json").exists()


def test_update_config_threshold_touches_only_threshold_line(tmp_path: Path) -> None:
    """Правка меняет ровно строку ``threshold:``; round-trip даёт пороги из json."""

    config_path = tmp_path / "config.yaml"
    shutil.copy(REFERENCE_CONFIG, config_path)
    before = config_path.read_text(encoding="utf-8").splitlines()
    new_thresholds = {"mlp": 0.123, "lstm": 0.456}

    update_config_threshold(config_path, new_thresholds)

    after = config_path.read_text(encoding="utf-8").splitlines()
    assert len(after) == len(before)
    changed = [i for i, (old, new) in enumerate(zip(before, after)) if old != new]
    assert changed == [
        before.index(next(line for line in before if line.lstrip().startswith("threshold:")))
    ]
    assert "threshold: {mlp: 0.123, lstm: 0.456}" in after[changed[0]]
    assert "# порог вероятности вреда по семействам" in after[changed[0]]

    loaded = load_config(config_path)
    assert loaded.policy.signal.threshold["mlp"] == pytest.approx(new_thresholds["mlp"])
    assert loaded.policy.signal.threshold["lstm"] == pytest.approx(new_thresholds["lstm"])


def test_update_config_threshold_missing_line_no_write(tmp_path: Path) -> None:
    """Конфиг без строки ``threshold:`` — исключение, файл не тронут."""

    config_path = tmp_path / "config.yaml"
    config_path.write_text("policy:\n  target_fire_rate: 0.15\n", encoding="utf-8")
    original = config_path.read_bytes()

    with pytest.raises(ValueError, match="threshold"):
        update_config_threshold(config_path, {"mlp": 0.5, "lstm": 0.5})

    assert config_path.read_bytes() == original


def test_update_config_hybrid_threshold_touches_only_hybrid_line(tmp_path: Path) -> None:
    """Правка меняет ровно строку ``threshold:`` подсекции ``policy.hybrid``."""

    config_path = tmp_path / "config.yaml"
    shutil.copy(REFERENCE_CONFIG, config_path)
    before = config_path.read_text(encoding="utf-8").splitlines()
    new_thresholds = {"mlp": 0.321, "lstm": 0.654}

    update_config_hybrid_threshold(config_path, new_thresholds)

    after = config_path.read_text(encoding="utf-8").splitlines()
    assert len(after) == len(before)
    changed = [i for i, (old, new) in enumerate(zip(before, after)) if old != new]
    hybrid_start = next(i for i, line in enumerate(before) if line.startswith("  hybrid:"))
    threshold_line = next(
        i for i in range(hybrid_start, len(before)) if before[i].lstrip().startswith("threshold:")
    )
    assert changed == [threshold_line]
    assert "threshold: {mlp: 0.321, lstm: 0.654}" in after[threshold_line]

    loaded = load_config(config_path)
    assert loaded.policy.hybrid.threshold["mlp"] == pytest.approx(0.321)
    assert loaded.policy.hybrid.threshold["lstm"] == pytest.approx(0.654)
    assert loaded.policy.signal.threshold == {"mlp": 0.5, "lstm": 0.5}


def test_update_config_hybrid_threshold_missing_line_no_write(tmp_path: Path) -> None:
    """Нет строки ``threshold:`` подсекции ``hybrid`` — ошибка без записи."""

    config_path = tmp_path / "config.yaml"
    config_path.write_text("policy:\n  signal:\n    threshold: {mlp: 0.5, lstm: 0.5}\n")
    original = config_path.read_bytes()
    with pytest.raises(ValueError, match="policy.hybrid"):
        update_config_hybrid_threshold(config_path, {"mlp": 0.5, "lstm": 0.5})
    assert config_path.read_bytes() == original


def test_cli_signal_calibrates(
    pattern_db: Path,
    planning_artifacts_root: Path,
    tmp_path: Path,
    capsys,
) -> None:
    """CLI ``--signal``: exit 0, json и порог конфига обновлены, печать порогов."""

    config_path = tmp_path / "config.yaml"
    shutil.copy(REFERENCE_CONFIG, config_path)
    json_root = tmp_path / "artifacts"
    args = [
        "--signal",
        "--config",
        str(config_path),
        "--db",
        str(pattern_db),
        "--artifacts-root",
        str(json_root),
        "--planning-artifacts-root",
        str(planning_artifacts_root),
    ]

    rc = main(args)
    assert rc == 0
    captured = capsys.readouterr()
    assert "family=mlp threshold=" in captured.out
    assert "family=lstm threshold=" in captured.out

    payload = json.loads((json_root / "signal-calibration.json").read_text(encoding="utf-8"))
    loaded = load_config(config_path)
    assert loaded.policy.signal.threshold["mlp"] == pytest.approx(payload["threshold"]["mlp"])
    assert loaded.policy.signal.threshold["lstm"] == pytest.approx(payload["threshold"]["lstm"])
    assert loaded.policy.hybrid.threshold["mlp"] == pytest.approx(
        payload["hybrid_threshold"]["mlp"]
    )
    assert loaded.policy.hybrid.threshold["lstm"] == pytest.approx(
        payload["hybrid_threshold"]["lstm"]
    )

    first = (json_root / "signal-calibration.json").read_bytes()
    assert main(args) == 0
    assert (json_root / "signal-calibration.json").read_bytes() == first  # детерминизм


def test_cli_signal_missing_artifacts_exit_2(pattern_db: Path, tmp_path: Path, capsys) -> None:
    """Нет артефактов планирования: exit 2, json не создан, конфиг не тронут."""

    config_path = tmp_path / "config.yaml"
    shutil.copy(REFERENCE_CONFIG, config_path)
    original = config_path.read_bytes()
    empty_root = tmp_path / "empty-planning"
    empty_root.mkdir()
    json_root = tmp_path / "artifacts"

    rc = main(
        [
            "--signal",
            "--config",
            str(config_path),
            "--db",
            str(pattern_db),
            "--artifacts-root",
            str(json_root),
            "--planning-artifacts-root",
            str(empty_root),
        ]
    )

    assert rc == 2
    captured = capsys.readouterr()
    assert captured.err.strip() != ""
    assert not (json_root / "signal-calibration.json").exists()
    assert config_path.read_bytes() == original


def test_planning_signal_contour_horizon_outside_snapshot(
    pattern_db: Path, planning_artifacts_root: Path
) -> None:
    """Горизонт сигнала вне снимка артефакта — ошибка до прогона (спека)."""

    cfg = AppConfig.model_validate({"policy": {"signal": {"horizon_min": 30}}})
    with pytest.raises(ValueError, match="horizon_min=30"):
        PlanningSignalContour(
            cfg,
            LiveRowSource(),
            family="mlp",
            artifacts_root=planning_artifacts_root,
        )


# ---------------------------------------------------------------------------
# change policy-live-calibration: живой поиск и оркестрация
# ---------------------------------------------------------------------------


def test_fit_live_smooth_converges_in_five() -> None:
    """Монотонная гладкая доля сходится к цели за ≤ 5 вызовов."""

    calls: list[float] = []

    def logistic(x: float) -> float:
        calls.append(x)
        return 1.0 / (1.0 + math.exp(-12.0 * (x - 0.25)))

    fit = fit_live(
        logistic,
        lo=-1.0,
        hi=1.0,
        start=0.0,
        target=0.5,
        tolerance=0.01,
        max_iter=8,
        increasing=True,
    )
    assert fit.target_reached is True
    assert abs(fit.fire_rate - 0.5) <= 0.01
    assert len(fit.trace) <= 5
    assert len(calls) == len(fit.trace)


def test_fit_live_step_returns_best_not_reached() -> None:
    """Ступенчатая доля: лучшая точка и признак недостижения."""

    def step(x: float) -> float:
        return 0.0 if x < 0.4 else 0.8

    fit = fit_live(
        step,
        lo=-1.0,
        hi=1.0,
        start=0.0,
        target=0.3,
        tolerance=0.01,
        max_iter=8,
        increasing=True,
    )
    assert fit.target_reached is False
    assert fit.fire_rate == pytest.approx(0.0)


def test_fit_live_decreasing_threshold() -> None:
    """Убывающая по ручке доля (порог) выводится к цели."""

    def decreasing(x: float) -> float:
        return 1.0 - x

    fit = fit_live(
        decreasing,
        lo=0.0,
        hi=1.0,
        start=0.5,
        target=0.3,
        tolerance=0.01,
        max_iter=8,
        increasing=False,
    )
    assert fit.target_reached is True
    assert abs(fit.fire_rate - 0.3) <= 0.01
    assert abs(fit.value - 0.7) <= 0.05


def test_fit_live_deterministic() -> None:
    """Повторный вызов на той же функции даёт ту же трассу и точку."""

    def smooth(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-8.0 * (x - 0.1)))

    first = fit_live(smooth, -1.0, 1.0, 0.0, 0.4, 0.01, 8, True)
    second = fit_live(smooth, -1.0, 1.0, 0.0, 0.4, 0.01, 8, True)
    assert first == second


def _graded_predictor() -> type:
    """Стаб-прогнозист: p = (zone + bucket) % 10 / 10 — доля монотонна по δ и порогу."""

    class GradedPredictor:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return

        def predict(self, zone_id: int, ts: datetime) -> float:
            bucket = (ts.hour * 60 + ts.minute) // 5
            return ((zone_id + bucket) % 10) / 10.0

    return GradedPredictor


def _live_world_config(
    tmp_path: Path,
    *,
    target: str | float,
    channel: str,
    window_days: int | None = None,
) -> AppConfig:
    """Короткий мир со стаб-артефактами (пустые каталоги — guard, не загрузка)."""

    artifacts = tmp_path / "artifacts"
    planning = tmp_path / "planning"
    for family in ("mlp", "lstm"):
        (artifacts / f"{family}-v1-stub").mkdir(parents=True, exist_ok=True)
        (planning / f"{family}-v1-stub").mkdir(parents=True, exist_ok=True)
    live: dict = {
        "target": target,
        "tolerance": 0.04,
        "max_iter": 5,
        "max_rounds": 1,
    }
    if window_days is not None:
        live["window_days"] = window_days
    return AppConfig.model_validate(
        {
            "seed": 7,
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
                        "attract_origin": 1.0,
                        "attract_dest": 1.0,
                        "map": {"x": 10.0, "y": 0.0},
                    },
                ],
                "roads": [{"from_zone": 0, "to_zone": 1, "minutes": 30.0}],
            },
            "population": {"scale": 2.0},
            "drivers": {"count": 4, "wait_limit_min": 6},
            "weather": {
                "rain_day_chance": 0.0,
                "episode_start_h": [0, 0],
                "episode_duration_h": [1, 1],
            },
            "pricing": {"surge_injection": {"day_chance": 0.0}},
            "ml": {
                "artifacts_root": str(artifacts),
                "train_days": 2,
                "val_days": 1,
                "test_days": 1,
                "planning": {"artifacts_root": str(planning)},
            },
            "policy": {
                "channel": channel,
                "shift": {"mlp": 0.0, "lstm": 0.0},
                "signal": {"threshold": {"mlp": 0.5, "lstm": 0.5}},
                "live_calibration": live,
            },
        }
    )


def _patch_live_predictors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Подменить сетевые прогнозисты стабом с монотонной долей."""

    stub = _graded_predictor()
    monkeypatch.setattr("simulator.branches.NetworkPredictor", stub)
    monkeypatch.setattr("simulator.policy.PlanningPredictor", stub)


def test_calibrate_live_numeric_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Числовая цель 0.20 достигается в допуске; json mode=live, трасса ≤ max_iter."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target=0.20, channel="price")
    policy_payload, _signal_payload = calibrate_live(cfg)
    assert policy_payload["mode"] == "live"
    assert policy_payload["target_source"] == pytest.approx(0.20)
    for family in ("mlp", "lstm"):
        entry = policy_payload["families"][family]
        assert abs(entry["fire_rate"] - 0.20) <= cfg.policy.live_calibration.tolerance
        assert entry["target_reached"] is True
        family_trace = [row for row in policy_payload["trace"] if row["family"] == family]
        assert 1 <= len(family_trace) <= cfg.policy.live_calibration.max_iter


def test_calibrate_live_reactive_writes_b_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``target: reactive`` записывает доли B как цели обоих каналов."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target="reactive", channel="both")
    policy_payload, signal_payload = calibrate_live(cfg)
    assert policy_payload["target_source"] == "reactive"
    assert signal_payload["target_source"] == "reactive"
    assert policy_payload["reactive_fire_rate"] == pytest.approx(policy_payload["target_fire_rate"])
    assert signal_payload["reactive_fire_rate"] == pytest.approx(signal_payload["target_fire_rate"])
    assert 0.0 <= policy_payload["target_fire_rate"] <= 1.0
    assert 0.0 <= signal_payload["target_fire_rate"] <= 1.0


def test_calibrate_live_price_channel_keeps_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Канал ``price`` не трогает порог сигнала."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target=0.20, channel="price")
    before = dict(cfg.policy.signal.threshold)
    _policy_payload, signal_payload = calibrate_live(cfg)
    assert signal_payload["threshold"] == before
    assert cfg.policy.signal.threshold == before


def test_calibrate_live_missing_planning_before_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Нет артефактов планирования — FileNotFoundError до первого прогона."""

    cfg = _live_world_config(tmp_path, target=0.20, channel="both")
    for family in ("mlp", "lstm"):
        path = Path(cfg.ml.planning.artifacts_root) / f"{family}-v1-stub"
        path.rmdir()

    def _boom(*args: object, **kwargs: object) -> dict:
        raise AssertionError("прогон не должен начинаться")

    monkeypatch.setattr("simulator.policy_calibration.run_branch_live", _boom)
    with pytest.raises(FileNotFoundError):
        calibrate_live(cfg)


def _write_live_cli_config(path: Path, cfg: AppConfig) -> None:
    """YAML короткого мира с flow-строками ``shift``/``threshold`` для точечной правки."""

    dumped = json.loads(cfg.model_dump_json())
    text = yaml.safe_dump(dumped, allow_unicode=True, sort_keys=False)
    patched: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("shift:"):
            patched.append("  shift: {mlp: 0.000, lstm: 0.000}  # δ")
            continue
        if stripped.startswith("threshold:") and "mlp" in stripped or stripped == "threshold:":
            patched.append("    threshold: {mlp: 0.500, lstm: 0.500}  # порог")
            continue
        if stripped in {"mlp: 0.0", "lstm: 0.0", "mlp: 0.5", "lstm: 0.5"}:
            continue
        patched.append(line)
    path.write_text("\n".join(patched) + "\n", encoding="utf-8")


def test_calibrate_live_hybrid_thresholds_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Живая калибровка подбирает пороги гибридного сигнала к тому же бюджету."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target=0.20, channel="price")
    _policy_payload, signal_payload = calibrate_live(cfg)
    assert set(signal_payload["hybrid_threshold"]) == {"mlp", "lstm"}
    assert signal_payload["hybrid_target_fire_rate"] == pytest.approx(0.20)
    assert set(signal_payload["hybrid_families"]) == {"mlp", "lstm"}
    for family in ("mlp", "lstm"):
        entry = signal_payload["hybrid_families"][family]
        assert entry["threshold"] == pytest.approx(signal_payload["hybrid_threshold"][family])
        assert abs(entry["fire_rate"] - signal_payload["hybrid_target_fire_rate"]) <= (
            cfg.policy.live_calibration.tolerance
        )
        assert entry["target_reached"] is True
        family_trace = [row for row in signal_payload["hybrid_trace"] if row["family"] == family]
        assert 1 <= len(family_trace) <= cfg.policy.live_calibration.max_iter


def test_calibrate_live_hybrid_target_from_reactive_in_price_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """В канале price цель гибридного сигнала берётся из зонда B в heatmap."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target="reactive", channel="price")
    _policy_payload, signal_payload = calibrate_live(cfg)
    assert signal_payload["target_fire_rate"] is None
    assert signal_payload["reactive_fire_rate"] is None
    assert 0.0 <= signal_payload["hybrid_target_fire_rate"] <= 1.0
    for family in ("mlp", "lstm"):
        entry = signal_payload["hybrid_families"][family]
        assert 0.0 <= entry["fire_rate"] <= 1.0
        assert entry["price_fire_rate"] is not None


def test_cli_live_writes_json_and_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI ``--live``: exit 0, json mode=live, конфиг обновлён точечно, повтор идентичен."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target=0.20, channel="price")
    config_path = tmp_path / "config.yaml"
    _write_live_cli_config(config_path, cfg)
    original = config_path.read_text(encoding="utf-8")

    rc = main(["--config", str(config_path), "--live"])
    assert rc == 0
    policy_path = Path(cfg.ml.artifacts_root) / "policy-calibration.json"
    signal_path = Path(cfg.ml.artifacts_root) / "signal-calibration.json"
    first_policy = json.loads(policy_path.read_text(encoding="utf-8"))
    first_signal = json.loads(signal_path.read_text(encoding="utf-8"))
    assert first_policy["mode"] == "live"
    assert first_signal["mode"] == "live"
    assert "window_covers_train_days" in first_policy
    updated = config_path.read_text(encoding="utf-8")
    assert updated != original
    # Остальной YAML — те же строки: сравниваем без калибруемых строк.
    skipped = ("shift:", "threshold:")
    orig_lines = [line for line in original.splitlines() if not line.strip().startswith(skipped)]
    new_lines = [line for line in updated.splitlines() if not line.strip().startswith(skipped)]
    assert orig_lines == new_lines
    assert set(first_policy["families"]) == {"mlp", "lstm"}
    assert set(first_signal["families"]) == {"mlp", "lstm"}
    assert {row["family"] for row in first_policy["trace"]} == {"mlp", "lstm"}
    assert all(row["family"] != "action" for row in first_policy["trace"] + first_signal["trace"])
    loaded = load_config(config_path)
    assert loaded.policy.hybrid.threshold["mlp"] == pytest.approx(
        first_signal["hybrid_threshold"]["mlp"]
    )
    assert loaded.policy.hybrid.threshold["lstm"] == pytest.approx(
        first_signal["hybrid_threshold"]["lstm"]
    )

    config_path.write_text(original, encoding="utf-8")
    rc_again = main(["--config", str(config_path), "--live"])
    assert rc_again == 0
    second_policy = json.loads(policy_path.read_text(encoding="utf-8"))
    second_signal = json.loads(signal_path.read_text(encoding="utf-8"))
    assert second_policy == first_policy
    assert second_signal == first_signal


def test_cli_live_missing_artifacts_exit_2(tmp_path: Path) -> None:
    """Нет артефактов M3: exit 2, json не созданы, конфиг не изменён."""

    cfg = _live_world_config(tmp_path, target=0.20, channel="price")
    for family in ("mlp", "lstm"):
        (Path(cfg.ml.artifacts_root) / f"{family}-v1-stub").rmdir()
    config_path = tmp_path / "config.yaml"
    _write_live_cli_config(config_path, cfg)
    original = config_path.read_bytes()

    rc = main(["--config", str(config_path), "--live"])
    assert rc == 2
    assert not (Path(cfg.ml.artifacts_root) / "policy-calibration.json").exists()
    assert not (Path(cfg.ml.artifacts_root) / "signal-calibration.json").exists()
    assert config_path.read_bytes() == original


def test_new_calibration_payloads_have_only_two_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Новые результаты живой калибровки содержат только mlp/lstm, без action."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target=0.20, channel="both")
    policy_payload, signal_payload = calibrate_live(cfg)
    assert set(policy_payload["families"]) == {"mlp", "lstm"}
    assert set(signal_payload["families"]) == {"mlp", "lstm"}
    assert set(policy_payload["shift"]) == {"mlp", "lstm"}
    assert set(signal_payload["threshold"]) == {"mlp", "lstm"}
    for payload in (policy_payload, signal_payload):
        assert all(row["family"] in {"mlp", "lstm"} for row in payload["trace"])


def test_historical_calibration_json_with_action_does_not_block_ad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Старые JSON с записью action не мешают A–D и не переписываются неявно."""

    _patch_live_predictors(monkeypatch)
    cfg = _live_world_config(tmp_path, target=0.20, channel="price")
    root = Path(cfg.ml.artifacts_root)
    legacy_policy = {"mode": "live", "families": {"mlp": {}, "lstm": {}, "action": {}}}
    legacy_signal = {"mode": "live", "families": {"mlp": {}, "lstm": {}, "action": {}}}
    policy_path = root / "policy-calibration.json"
    signal_path = root / "signal-calibration.json"
    policy_path.write_text(json.dumps(legacy_policy), encoding="utf-8")
    signal_path.write_text(json.dumps(legacy_signal), encoding="utf-8")
    policy_before = policy_path.read_bytes()
    signal_before = signal_path.read_bytes()

    policy_payload, signal_payload = calibrate_live(cfg)
    assert set(policy_payload["families"]) == {"mlp", "lstm"}
    assert set(signal_payload["families"]) == {"mlp", "lstm"}
    # calibrate_live не пишет файлы — исторические JSON не изменены.
    assert policy_path.read_bytes() == policy_before
    assert signal_path.read_bytes() == signal_before

    config_path = tmp_path / "config.yaml"
    _write_live_cli_config(config_path, cfg)
    assert main(["--config", str(config_path), "--live"]) == 0
    written_policy = json.loads(policy_path.read_text(encoding="utf-8"))
    written_signal = json.loads(signal_path.read_text(encoding="utf-8"))
    assert set(written_policy["families"]) == {"mlp", "lstm"}
    assert set(written_signal["families"]) == {"mlp", "lstm"}
