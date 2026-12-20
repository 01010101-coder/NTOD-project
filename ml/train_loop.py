"""Общий цикл обучения с ранней остановкой для M3 (``ml/train.py``) и
планирования (``ml/planning.py``).

Вынесен по итогам ревью: обе задачи дублировали разбиение на батчи, перестановки
эпох и логику «лучшая эпоха / patience / восстановление состояния». Модуль не
знает ни про данные, ни про loss: вызывающий передаёт две функции-прохода
(обучающую и валидационную), возвращающие средние компоненты loss по батчам.
"""

import math
import time
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

EpochPass = Callable[[np.ndarray | None], dict[str, float]]
"""Проход по роли: ``order`` — перестановка индексов (``None`` — натуральный
порядок) → средние по батчам компоненты loss; оптимизатор и режим сети
настраивает замыкание вызывающего."""


class FitResult(NamedTuple):
    """Итог цикла: кривая по эпохам, номер и компоненты лучшей val-эпохи, время."""

    history: list[dict[str, object]]
    best_epoch: int
    best_val: dict[str, float]
    wall_sec: float


def batches(n: int, batch_size: int, order: np.ndarray | None) -> list[np.ndarray]:
    """Срезы-батчи по ``order`` (``None`` — натуральный порядок без перемешивания)."""

    seq = np.arange(n) if order is None else order
    return [seq[start : start + batch_size] for start in range(0, n, batch_size)]


def fit_with_early_stopping(
    model: nn.Module,
    *,
    n_train: int,
    primary: str,
    max_epochs: int,
    patience: int,
    seed: int,
    train_epoch: EpochPass,
    val_epoch: Callable[[], dict[str, float]],
    on_epoch: Callable[[int, float, float, int], None] | None = None,
) -> FitResult:
    """Обучить ``model`` с ранней остановкой по ``val[primary]``.

    Детерминизм: перестановки train-батчей — ``np.random.default_rng(seed)``;
    веса инициализирует вызывающий через ``set_global_seed`` до ``build_model``.
    Улучшение строгое; ``patience`` эпох подряд без улучшения — стоп, кап
    ``max_epochs``. В результате сеть — копия состояния лучшей эпохи (даже если
    после были хуже). ``on_epoch(epoch, train_primary, val_primary,
    patience_left)`` — колбэк прогресса CLI. Валидационный проход выполняется
    в ``eval()``-режиме под ``torch.no_grad()``.
    """

    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    history: list[dict[str, object]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_total = math.inf
    best_epoch = 0
    stale = 0

    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n_train)
        model.train()
        train_comps = train_epoch(order)
        model.eval()
        with torch.no_grad():
            val_comps = val_epoch()
        history.append({"epoch": epoch, "train": train_comps, "val": val_comps})

        val_total = val_comps[primary]
        if val_total < best_total:
            best_total, best_epoch, stale = val_total, epoch, 0
            best_state = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }
        else:
            stale += 1
        if on_epoch is not None:
            on_epoch(epoch, train_comps[primary], val_total, patience - stale)
        if stale >= patience:
            break

    if best_state is None:
        # NaN в данных или слишком большой ml.lr: ни одна эпоха не улучшила
        # val-loss (NaN < x всегда ложно) — обучение не состоялось.
        raise ValueError(
            "обучение не состоялось: ни одна эпоха не улучшила val-loss —"
            " проверьте данные на NaN и гиперпараметры ml.lr/ml.max_epochs"
        )
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(
        history=history,
        best_epoch=best_epoch,
        best_val=dict(history[best_epoch - 1]["val"]),
        wall_sec=time.perf_counter() - started,
    )


__all__ = ["FitResult", "batches", "fit_with_early_stopping"]
