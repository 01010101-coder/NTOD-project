"""Пост-хок калибровка вероятностей (Platt scaling) для сетей M3 и планирования.

Почему: BCE с ``pos_weight`` (``(1 − p) / p``) на редком классе «вред» искажает
масштаб сигмоиды — сеть становится «мнительной»: выдаёт 0.55 там, где вред
случается примерно в трети случаев. Для ранжирования и порогов это не мешает,
но называть выход «вероятностью» и показывать калибровочную кривую нельзя.
Поэтому после обучения на val-роли (той же, что у ранней остановки) подбирается
одномерная логистическая поправка ``p = sigmoid(a · logit + b)`` (Platt scaling,
малая L2-регуляризация, ньютоновские итерации — детерминированно, без новых
зависимостей). Преобразование строго монотонно: ранжирование, AP/ROC-AUC и
подбор порогов по доле срабатываний не меняют смысла — меняется только шкала,
«0.4» начинает означать ~40 % вреда.

Калибровка хранится в артефакте (``weights.pt`` и ``metrics.json``); у старых
артефактов её нет — тогда применяется тождественное преобразование (сырая
сигмоида), поведение прежнее.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Численно устойчивая логистическая функция для массива любой формы."""

    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def fit_platt(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    l2: float = 1e-4,
    max_iter: int = 100,
) -> tuple[float, float]:
    """Подобрать ``(slope, intercept)`` логистической поправки к логитам.

    Минимизируется среднее BCE от ``sigmoid(a·z + b)`` плюс ``l2·(a² + b²)/2``
    методом Ньютона (2 параметра, шаг — решение системы 2×2). Вырожденные
    случаи (пустой вход, один класс меток, нечисловые логиты, неположительный
    наклон) возвращают тождественную поправку ``(1.0, 0.0)`` — сырую сигмоиду.
    """

    z = np.asarray(logits, dtype=float).ravel()
    y = np.asarray(labels, dtype=float).ravel()
    if z.size == 0 or z.size != y.size:
        return 1.0, 0.0
    if not np.all(np.isfinite(z)) or np.all(y == y[0]):
        return 1.0, 0.0
    design = np.column_stack([z, np.ones_like(z)])
    theta = np.array([1.0, 0.0], dtype=float)
    penalty = l2 * np.eye(2, dtype=float)
    for _ in range(max_iter):
        p = _sigmoid(design @ theta)
        weight = np.maximum(p * (1.0 - p), 1e-12)
        grad = design.T @ (p - y) / z.size + l2 * theta
        hess = (design.T * weight) @ design / z.size + penalty
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return 1.0, 0.0
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    if not np.all(np.isfinite(theta)) or float(theta[0]) <= 0.0:
        return 1.0, 0.0
    return float(theta[0]), float(theta[1])


def fit_platt_matrix(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Поправки по колонкам-горизонтам: ``logits``/``labels`` формы ``(n, h)``.

    Возвращает ``(slope, intercept)`` формы ``(h,)``; пустая матрица или
    несовпадение форм дают тождественные поправки ``(1,…, 0,…)``.
    """

    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if logits.ndim != 2 or labels.shape != logits.shape:
        n_horizons = logits.shape[1] if logits.ndim == 2 else len(np.atleast_1d(labels))
        return np.ones(n_horizons, dtype=float), np.zeros(n_horizons, dtype=float)
    n_horizons = logits.shape[1]
    slope = np.ones(n_horizons, dtype=float)
    intercept = np.zeros(n_horizons, dtype=float)
    for k in range(n_horizons):
        slope[k], intercept[k] = fit_platt(logits[:, k], labels[:, k])
    return slope, intercept


def apply_platt(
    logits: np.ndarray, slope: np.ndarray | float, intercept: np.ndarray | float
) -> np.ndarray:
    """Откалиброванные вероятности ``sigmoid(slope · logit + intercept)``."""

    logits = np.asarray(logits, dtype=float)
    return _sigmoid(logits * np.asarray(slope, dtype=float) + np.asarray(intercept, dtype=float))


def calibration_payload(slope: np.ndarray, intercept: np.ndarray) -> dict[str, list[float]]:
    """Сериализуемое представление поправок для ``weights.pt``/``metrics.json``."""

    return {
        "slope": [float(value) for value in np.asarray(slope, dtype=float).ravel()],
        "intercept": [float(value) for value in np.asarray(intercept, dtype=float).ravel()],
    }


def calibration_from_payload(payload: Any, n_horizons: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Разобрать поправки из артефакта; ``None`` — ключа нет/форма не та (legacy).

    Старые артефакты без калибровки загружаются как раньше — вызывающий
    применяет тождественное преобразование.
    """

    if not isinstance(payload, Mapping):
        return None
    slope_raw = payload.get("slope")
    intercept_raw = payload.get("intercept")
    if not isinstance(slope_raw, list) or not isinstance(intercept_raw, list):
        return None
    if len(slope_raw) != n_horizons or len(intercept_raw) != n_horizons:
        return None
    try:
        slope = np.array([float(value) for value in slope_raw], dtype=float)
        intercept = np.array([float(value) for value in intercept_raw], dtype=float)
    except (TypeError, ValueError):
        return None
    if not (np.all(np.isfinite(slope)) and np.all(np.isfinite(intercept))):
        return None
    return slope, intercept


__all__ = [
    "apply_platt",
    "calibration_from_payload",
    "calibration_payload",
    "fit_platt",
    "fit_platt_matrix",
]
