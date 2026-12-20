"""Тесты ml/gbdt.py: сильный табличный бейзлайн (бустинг) для M3 и планирования.

Ревью: сравнение сетей только с наивными правилами не отвечает на вопрос,
добавляет ли нейросеть что-то к обычному ML. Бустинг получает те же окна
признаков и горизонты и оценивается тем же контрактом ``forecasts`` / той же
таблицей ``plan-eval``. Тесты — на синтетических окнах: форма дизайн-матрицы,
детерминизм seed, диапазон вероятностей, вырожденные метки (один класс),
формат строк walk-forward.
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from ml.dataset import RET_HORIZONS_MIN, Examples
from ml.gbdt import (
    GBDT_VERSION,
    design_matrix,
    fit_forecast_boost,
    fit_planning_boost,
    walk_forward_boost,
)

STEPS = 12
N_FEATURES = 17


def _examples(n: int, n_zones: int, seed: int) -> Examples:
    """Синтетические примеры: окна со скрытым сигналом в последнем шаге."""

    rng = np.random.default_rng(seed)
    windows = rng.normal(size=(n, STEPS, N_FEATURES)).astype(np.float32)
    zones = rng.integers(0, n_zones, size=n).astype(np.int64)
    signal = windows[:, -1, 0]
    requests = np.column_stack([3.0 + 2.0 * (signal > 0), 3.0 - 1.5 * (signal < 0)])
    free = np.column_stack([4.0 + signal, 4.0 + 2.0 * signal])
    deficit = np.column_stack([(signal > 0.3).astype(float), (signal > 0.0).astype(float)])
    start = datetime(2026, 11, 2)
    keys = [(int(zones[i]), start + timedelta(minutes=5 * i)) for i in range(n)]
    return Examples(
        windows=windows,
        requests=requests,
        free_drivers=free,
        deficit=deficit,
        keys=keys,
    )


def test_design_matrix_shape_one_hot_and_validation() -> None:
    """Дизайн-матрица: flatten окна + one-hot зоны; кривые формы — ValueError."""

    windows = np.zeros((4, STEPS, N_FEATURES), dtype=np.float32)
    zones = np.array([0, 2, 1, 0])
    design = design_matrix(windows, zones, n_zones=3)
    assert design.shape == (4, STEPS * N_FEATURES + 3)
    assert np.array_equal(design[:, -3:].sum(axis=1), np.ones(4))
    assert design[1, -1] == 1.0 and design[2, -2] == 1.0
    with pytest.raises(ValueError, match="форму"):
        design_matrix(np.zeros((4, STEPS, 5)), zones, n_zones=3)
    with pytest.raises(ValueError, match="форму"):
        design_matrix(windows, zones[:2], n_zones=3)
    with pytest.raises(ValueError, match="ёмкости"):
        design_matrix(windows, np.array([0, 1, 2, 3]), n_zones=3)


def test_planning_boost_learns_signal_and_is_deterministic() -> None:
    """Бустинг планирования ловит закономерность, вероятности в [0, 1],
    повторное обучение с тем же seed даёт побитово те же прогнозы."""

    base = _examples(500, n_zones=3, seed=1)
    windows = base.windows
    zones = np.array([zone for zone, _ in base.keys], dtype=np.int64)
    labels = np.column_stack(
        [(windows[:, -1, 0] > 0.0).astype(float), (windows[:, -1, 0] > 0.7).astype(float)]
    )
    first = fit_planning_boost(windows, zones, labels, n_zones=3, seed=42)
    second = fit_planning_boost(windows, zones, labels, n_zones=3, seed=42)
    probs = first.predict(windows, zones)
    assert probs.shape == (500, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.array_equal(probs, second.predict(windows, zones))
    assert np.array_equal(probs, first.predict(windows, zones))  # повторный прогноз
    # Сигнал выучен: на положительном классе средняя вероятность заметно выше.
    positive = windows[:, -1, 0] > 0.0
    assert float(probs[positive, 0].mean()) > 0.6
    assert float(probs[~positive, 0].mean()) < 0.4


def test_boost_constant_labels_fallback() -> None:
    """Вырожденные метки (один класс на горизонте) — константная вероятность без падения."""

    base = _examples(60, n_zones=2, seed=3)
    windows = base.windows
    zones = np.array([zone for zone, _ in base.keys], dtype=np.int64)
    zeros = fit_planning_boost(windows, zones, np.zeros((60, 2)), n_zones=2, seed=42)
    ones = fit_planning_boost(windows, zones, np.ones((60, 2)), n_zones=2, seed=42)
    assert np.all(zeros.predict(windows, zones) == 0.0)
    assert np.all(ones.predict(windows, zones) == 1.0)
    mixed = np.column_stack([np.zeros(60), np.ones(60)])
    both = fit_planning_boost(windows, zones, mixed, n_zones=2, seed=42)
    probs = both.predict(windows, zones)
    assert np.all(probs[:, 0] == 0.0) and np.all(probs[:, 1] == 1.0)
    with pytest.raises(ValueError, match="нет примеров"):
        fit_planning_boost(
            np.zeros((0, STEPS, N_FEATURES)),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 2)),
            n_zones=2,
            seed=42,
        )


def test_forecast_boost_predict_and_walk_forward_rows() -> None:
    """Бустинг M3: физические прогнозы (n, 2), вероятность в [0, 1], строки
    walk-forward — по две на пару с ``model_version = gbdt-v1``."""

    train = _examples(300, n_zones=3, seed=5)
    test = _examples(24, n_zones=3, seed=6)
    model = fit_forecast_boost(train, n_zones=3, seed=42)
    requests, free, prob = model.predict(test.windows, np.array([z for z, _ in test.keys]))
    assert requests.shape == free.shape == prob.shape == (24, len(RET_HORIZONS_MIN))
    assert np.all((prob >= 0.0) & (prob <= 1.0))
    # Таргеты train — физические величины (≈ 3–4), прогнозы не улетают в z-баллы.
    assert float(np.abs(requests).max()) < 50.0

    rows = walk_forward_boost(model, test)
    assert len(rows) == 2 * len(test.keys)
    assert {row["model_version"] for row in rows} == {GBDT_VERSION}
    assert all(row["horizon_min"] in RET_HORIZONS_MIN for row in rows)
    assert all(0.0 <= row["deficit_prob"] <= 1.0 for row in rows)
    pairs = {(row["ts"], row["zone_id"]) for row in rows}
    assert pairs == {(ts, zone_id) for zone_id, ts in test.keys}
    assert np.array_equal(
        np.array([[row["pred_requests"] for row in rows[2 * i : 2 * i + 2]] for i in range(24)]),
        requests,
    )
    assert walk_forward_boost(model, _examples(0, 3, 1)) == []
