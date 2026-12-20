"""Тесты ml/calibration.py: Platt-калибровка, сериализация и применение в артефактах.

Ревью: ``pos_weight`` в BCE искажает масштаб сигмоиды, поэтому после обучения на
val-роли подбирается одномерная логистическая поправка ``p = sigmoid(a·z + b)``.
Тесты проверяют восстановление наклона/сдвига на синтетике, вырожденные случаи
(один класс, пустой вход, NaN), детерминизм, round-trip payload и то, что
``predict_windows`` артефакта M3 действительно применяет поправку из ``weights.pt``.
"""

import numpy as np
import pytest
import torch

from common.config import MlCfg
from ml.calibration import (
    apply_platt,
    calibration_from_payload,
    calibration_payload,
    fit_platt,
    fit_platt_matrix,
)
from ml.model import build_model, set_global_seed


def _synthetic(n: int = 6000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Логиты с известной поправкой ``p = sigmoid(0.6·z + 0.3)`` и метки Бернулли."""

    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 2.0, size=n)
    p_true = 1.0 / (1.0 + np.exp(-(0.6 * logits + 0.3)))
    labels = (rng.random(n) < p_true).astype(float)
    return logits, labels


def test_fit_platt_recovers_slope_and_intercept() -> None:
    """На большой выборке Ньютон находит поправку, близкую к породившей метки."""

    logits, labels = _synthetic()
    slope, intercept = fit_platt(logits, labels)
    assert slope == pytest.approx(0.6, abs=0.12)
    assert intercept == pytest.approx(0.3, abs=0.12)
    calibrated = apply_platt(logits, slope, intercept)
    # Калибровка «в среднем»: средняя предсказанная вероятность ≈ доле позитивов.
    assert float(calibrated.mean()) == pytest.approx(float(labels.mean()), abs=0.01)
    # Сырая сигмоида (с pos_weight-перекосом) даёт другую среднюю вероятность.
    raw = apply_platt(logits, 1.0, 0.0)
    assert abs(float(raw.mean()) - float(labels.mean())) > 0.03


def test_fit_platt_deterministic() -> None:
    """Повторный вызов даёт побитово те же коэффициенты."""

    logits, labels = _synthetic()
    assert fit_platt(logits, labels) == fit_platt(logits, labels)


def test_apply_platt_monotone_and_bounded() -> None:
    """Преобразование монотонно и остаётся в [0, 1] — ранжирование не меняется."""

    z = np.linspace(-10.0, 10.0, 41)
    p = apply_platt(z[:, np.newaxis], np.array([0.7, 1.3]), np.array([-0.2, 0.4]))
    assert p.shape == (41, 2)
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert np.all(np.diff(p[:, 0]) > 0.0)
    assert np.all(np.diff(p[:, 1]) > 0.0)


def test_fit_platt_degenerate_returns_identity() -> None:
    """Один класс меток, пустой вход, NaN и несовпадение длин — тождественная поправка."""

    z = np.linspace(-2.0, 2.0, 10)
    assert fit_platt(z, np.zeros(10)) == (1.0, 0.0)
    assert fit_platt(z, np.ones(10)) == (1.0, 0.0)
    assert fit_platt(np.array([]), np.array([])) == (1.0, 0.0)
    bad = z.copy()
    bad[3] = np.nan
    assert fit_platt(bad, np.arange(10) % 2) == (1.0, 0.0)
    assert fit_platt(z, np.arange(5) % 2) == (1.0, 0.0)


def test_fit_platt_matrix_per_horizon() -> None:
    """Колонки-горизонты калибруются независимо; форма результата — (h,)."""

    logits_a, labels_a = _synthetic(seed=1)
    logits_b, labels_b = _synthetic(seed=2)
    fit = fit_platt_matrix(
        np.column_stack([logits_a, logits_b]), np.column_stack([labels_a, labels_b])
    )
    slope, intercept = fit
    assert slope.shape == (2,) and intercept.shape == (2,)
    assert slope[0] == pytest.approx(fit_platt(logits_a, labels_a)[0])
    assert slope[1] == pytest.approx(fit_platt(logits_b, labels_b)[0])
    empty = fit_platt_matrix(np.empty((0, 2)), np.empty((0, 2)))
    assert np.array_equal(empty[0], np.ones(2)) and np.array_equal(empty[1], np.zeros(2))


def test_payload_roundtrip_and_legacy() -> None:
    """payload сериализуется в JSON-совместимые списки и разбирается обратно;
    отсутствие/порча/неверная длина — ``None`` (поведение старых артефактов)."""

    payload = calibration_payload(np.array([0.8, 1.2]), np.array([-0.1, 0.25]))
    assert payload == {"slope": [0.8, 1.2], "intercept": [-0.1, 0.25]}
    parsed = calibration_from_payload(payload, 2)
    assert parsed is not None
    assert np.allclose(parsed[0], [0.8, 1.2]) and np.allclose(parsed[1], [-0.1, 0.25])
    assert calibration_from_payload(None, 2) is None
    assert calibration_from_payload({"slope": [1.0], "intercept": [0.0]}, 2) is None
    assert calibration_from_payload({"slope": "x", "intercept": [0.0, 0.0]}, 2) is None
    assert calibration_from_payload({"slope": [np.nan, 1.0], "intercept": [0.0, 0.0]}, 2) is None


def test_predict_windows_applies_artifact_calibration() -> None:
    """``predict_windows`` применяет Platt-поправку из артефакта к логитам, а не
    сырую сигмоиду; калиброванные вероятности лежат в [0, 1] и монотонны по логиту."""

    from ml.infer import ModelArtifact, predict_windows

    set_global_seed(0)
    cfg = MlCfg(window_hours=1, mlp_hidden=[16, 128], dropout=0.0)
    model = build_model("mlp", cfg, n_zones=2)
    model.eval()

    class _DummyScalers:
        def transform_windows(self, windows: np.ndarray) -> np.ndarray:
            return windows

    windows = np.random.default_rng(0).normal(size=(6, 12, 17))
    zones = np.array([0, 1, 0, 1, 0, 1])
    raw_artifact = ModelArtifact("test-v1", "mlp", cfg, model, _DummyScalers())  # type: ignore[arg-type]
    _r, _f, raw_probs = predict_windows(raw_artifact, windows, zones)

    slope = np.array([2.0, 0.5])
    intercept = np.array([-0.5, 0.25])
    calibrated_artifact = ModelArtifact(
        "test-v1",
        "mlp",
        cfg,
        model,
        _DummyScalers(),
        (slope, intercept),  # type: ignore[arg-type]
    )
    _r2, _f2, cal_probs = predict_windows(calibrated_artifact, windows, zones)

    with torch.no_grad():
        logits = model(
            torch.from_numpy(windows.astype(np.float32)),
            torch.from_numpy(zones.astype(np.int64)),
        ).deficit_logits.numpy()
    assert np.allclose(cal_probs, apply_platt(logits, slope, intercept))
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))
    assert not np.allclose(raw_probs, cal_probs)
    # Без калибровки — ровно сырая сигмоида (поведение старых артефактов).
    assert np.allclose(raw_probs, 1.0 / (1.0 + np.exp(-logits)))
