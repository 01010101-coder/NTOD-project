"""Сильный табличный бейзлайн ревью: градиентный бустинг (scikit-learn).

Зачем: сравнение нейросетей только с наивными правилами («как сейчас», «сутки
назад», календарь, персистентность) не отвечает на вопрос, добавляет ли
нейросеть что-то к обычному ML на табличных признаках. Бустинг получает те же
окна признаков, что и сети (flatten ``steps × 17`` + one-hot зоны), обучается
на train-роли и оценивается тем же контрактом ``forecasts`` / той же таблицей
``plan-eval``.

Два применения:

- **Оперативный прогноз M3** (:data:`GBDT_VERSION` = ``gbdt-v1``): 4 регрессора
  (заказы и свободные водители × горизонты 15/30 минут) и 2 классификатора
  (вред × горизонты). Строки пишутся в ``forecasts`` на тех же test-парах, что
  у сетей и наивов.
- **Планирование** (:data:`PLANNING_BOOST_MODEL` = ``бустинг``): классификатор
  вреда на каждый горизонт ``ml.planning.horizons_min`` — строка в таблице
  ``plan-eval`` рядом с календарём, персистентностью, MLP и LSTM.

Детерминизм: ``random_state = ml.seed``, ``early_stopping=False`` (фиксированное
число итераций, без внутреннего случайного сплита). Признаки не нормализуются —
деревьям масштаб не нужен; таргеты регрессии — в физических величинах.
Вырожденный случай (один класс меток на горизонте) заменяется константным
предиктором доли класса — без падения на синтетических мини-эпохах.
"""

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ml.dataset import N_FEATURES, RET_HORIZONS_MIN, Examples

GBDT_VERSION = "gbdt-v1"
"""``model_version`` бустинга-прогноза M3 в таблице ``forecasts``."""

PLANNING_BOOST_MODEL = "бустинг"
"""Имя строки бустинга в таблице ``plan-eval`` (рядом с «календарь», «mlp», …)."""

GBDT_MAX_ITER = 80
"""Число итераций бустинга (фиксировано — детерминизм без early_stopping)."""

GBDT_MAX_BINS = 128
"""Число бинов гистограмм: в 2 раза быстрее дефолтных 255 при том же качестве."""

GBDT_LEARNING_RATE = 0.08
"""Шаг бустинга."""


class _ConstantProb:
    """Константный предиктор вероятности (вырожденный случай — один класс)."""

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def predict_proba(self, design: np.ndarray) -> np.ndarray:
        """Двухколоночная матрица ``[1 − p, p]`` для любого числа строк."""

        positive = np.full(design.shape[0], self.value, dtype=float)
        return np.column_stack([1.0 - positive, positive])


def design_matrix(windows: np.ndarray, zones: np.ndarray, n_zones: int) -> np.ndarray:
    """Признаки бустинга: flatten окна ``(n, steps, 17)`` + one-hot зоны.

    ``n_zones`` — ёмкость эмбеддинга (``max(zone_id) + 1``), как у сетей;
    зона кодируется one-hot столбцами — аналог обучаемого эмбеддинга сети, но
    без обучения. Формы входа проверяются явно (``ValueError``).
    """

    windows = np.asarray(windows, dtype=np.float32)
    zones = np.asarray(zones, dtype=np.int64)
    if windows.ndim != 3 or windows.shape[2] != N_FEATURES:
        raise ValueError(
            f"окна бустинга обязаны иметь форму (n, steps, {N_FEATURES}), получено {windows.shape}"
        )
    if zones.shape != (windows.shape[0],):
        raise ValueError(
            f"зоны бустинга обязаны иметь форму ({windows.shape[0]},), получено {zones.shape}"
        )
    if n_zones < 1 or int(zones.min(initial=0)) < 0 or int(zones.max(initial=-1)) >= n_zones:
        raise ValueError(f"идентификаторы зон вне ёмкости n_zones={n_zones}: {zones[:8].tolist()}")
    n = windows.shape[0]
    flat = windows.reshape(n, windows.shape[1] * windows.shape[2])
    one_hot = np.zeros((n, n_zones), dtype=np.float32)
    if n:
        one_hot[np.arange(n), zones] = 1.0
    return np.concatenate([flat, one_hot], axis=1)


def _fit_regressor(design: np.ndarray, target: np.ndarray, seed: int) -> Any:
    """Регрессор бустинга на один таргет-горизонт."""

    model = HistGradientBoostingRegressor(
        max_iter=GBDT_MAX_ITER,
        max_bins=GBDT_MAX_BINS,
        learning_rate=GBDT_LEARNING_RATE,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(design, np.asarray(target, dtype=float))
    return model


def _fit_classifier(design: np.ndarray, labels: np.ndarray, seed: int) -> Any:
    """Классификатор бустинга на один горизонт; один класс — константа."""

    labels = np.asarray(labels, dtype=float).ravel()
    if labels.size == 0:
        raise ValueError("нет примеров для обучения бустинга")
    if np.all(labels == labels[0]):
        return _ConstantProb(float(labels[0]))
    model = HistGradientBoostingClassifier(
        max_iter=GBDT_MAX_ITER,
        max_bins=GBDT_MAX_BINS,
        learning_rate=GBDT_LEARNING_RATE,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(design, labels.astype(np.int64))
    return model


def positive_proba(model: Any, design: np.ndarray) -> np.ndarray:
    """Вероятность положительного класса (вред=1) из классификатора бустинга."""

    if isinstance(model, _ConstantProb):
        return np.full(design.shape[0], model.value, dtype=float)
    classes = [int(value) for value in model.classes_]
    probs = model.predict_proba(design)
    if probs.shape[1] == 1:
        return np.full(design.shape[0], 1.0 if classes[0] == 1 else 0.0, dtype=float)
    return np.asarray(probs[:, classes.index(1)], dtype=float)


class ForecastBoostModel:
    """Обученный бустинг-прогноз M3: регрессоры и классификаторы по горизонтам."""

    def __init__(
        self,
        requests: list[Any],
        free_drivers: list[Any],
        deficit: list[Any],
        *,
        n_zones: int,
    ) -> None:
        self._requests = requests
        self._free_drivers = free_drivers
        self._deficit = deficit
        self._n_zones = n_zones

    def predict(
        self, windows: np.ndarray, zones: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Физические прогнозы заказов/свободных и вероятность вреда ``(n, 2)``."""

        design = design_matrix(windows, zones, self._n_zones)
        requests = np.column_stack([model.predict(design) for model in self._requests])
        free = np.column_stack([model.predict(design) for model in self._free_drivers])
        # Заказы и свободные машины — счётчики ≥ 0; линейная по листьям сумма
        # бустинга может дать чуть отрицательный прогноз — клипуем по смыслу.
        requests = np.clip(requests, 0.0, None)
        free = np.clip(free, 0.0, None)
        prob = np.column_stack([positive_proba(model, design) for model in self._deficit])
        return requests, free, np.clip(prob, 0.0, 1.0)


def fit_forecast_boost(examples: Examples, *, n_zones: int, seed: int) -> ForecastBoostModel:
    """Обучить бустинг-прогноз M3 на train-примерах (окна, таргеты, метки)."""

    if examples.windows.shape[0] == 0:
        raise ValueError("нет train-примеров для бустинга M3")
    zones = np.array([zone_id for zone_id, _ in examples.keys], dtype=np.int64)
    design = design_matrix(examples.windows, zones, n_zones)
    n_horizons = len(RET_HORIZONS_MIN)
    requests = [_fit_regressor(design, examples.requests[:, k], seed) for k in range(n_horizons)]
    free_drivers = [
        _fit_regressor(design, examples.free_drivers[:, k], seed) for k in range(n_horizons)
    ]
    deficit = [_fit_classifier(design, examples.deficit[:, k], seed) for k in range(n_horizons)]
    return ForecastBoostModel(requests, free_drivers, deficit, n_zones=n_zones)


def walk_forward_boost(model: ForecastBoostModel, examples: Examples) -> list[dict]:
    """Строки ``forecasts`` бустинга на готовых примерах (те же пары, что у сетей).

    Формат — как у :func:`ml.infer._network_rows`: по две строки (горизонты
    :data:`RET_HORIZONS_MIN`) на пару ``(зона, ts)``, ``model_version =
    gbdt-v1``.
    """

    n = examples.windows.shape[0]
    if n == 0:
        return []
    zones = np.array([zone_id for zone_id, _ in examples.keys], dtype=np.int64)
    requests, free, prob = model.predict(examples.windows, zones)
    rows: list[dict] = []
    for i, (zone_id, ts) in enumerate(examples.keys):
        for k, horizon in enumerate(RET_HORIZONS_MIN):
            rows.append(
                {
                    "ts": ts,
                    "zone_id": zone_id,
                    "horizon_min": horizon,
                    "pred_requests": float(requests[i, k]),
                    "pred_free_drivers": float(free[i, k]),
                    "deficit_prob": float(prob[i, k]),
                    "model_version": GBDT_VERSION,
                }
            )
    return rows


class PlanningBoostModel:
    """Бустинг-прогноз планирования: классификатор вреда на каждый горизонт."""

    def __init__(self, classifiers: list[Any], *, n_zones: int) -> None:
        self._classifiers = classifiers
        self._n_zones = n_zones

    def predict(self, windows: np.ndarray, zones: np.ndarray) -> np.ndarray:
        """Вероятности вреда ``(n, n_horizons)`` в порядке горизонтов обучения."""

        design = design_matrix(windows, zones, self._n_zones)
        return np.clip(
            np.column_stack([positive_proba(model, design) for model in self._classifiers]),
            0.0,
            1.0,
        )


def fit_planning_boost(
    windows: np.ndarray,
    zones: np.ndarray,
    labels: np.ndarray,
    *,
    n_zones: int,
    seed: int,
) -> PlanningBoostModel:
    """Обучить бустинг планирования: окна train-роли, метки ``(n, n_horizons)``."""

    labels = np.asarray(labels, dtype=float)
    if labels.ndim != 2:
        raise ValueError(f"метки планирования обязаны иметь форму (n, h), получено {labels.shape}")
    design = design_matrix(windows, np.asarray(zones, dtype=np.int64), n_zones)
    classifiers = [_fit_classifier(design, labels[:, k], seed) for k in range(labels.shape[1])]
    return PlanningBoostModel(classifiers, n_zones=n_zones)


__all__ = [
    "GBDT_MAX_ITER",
    "GBDT_VERSION",
    "PLANNING_BOOST_MODEL",
    "ForecastBoostModel",
    "PlanningBoostModel",
    "design_matrix",
    "fit_forecast_boost",
    "fit_planning_boost",
    "positive_proba",
    "walk_forward_boost",
]
