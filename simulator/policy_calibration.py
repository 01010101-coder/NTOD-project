"""Калибровка честности политики (changes ``m6-worlds``, ``policy-driver-signal``).

Запуск: ``python -m simulator.policy_calibration [--config config.yaml] [--db …]
[--artifacts-root …]`` — δ-калибровка цены; ``--signal`` — калибровка порога
сигнала водителям (см. ниже).

δ-калибровка. На валидационных днях эпохи M3 (хвост train-роли:
дни ``train_days − val_days + 1 .. train_days``, при эталоне — 29–30) обе сети из
свежайших каталогов артефактов семейств ``mlp``/``lstm`` прогоняются walk-forward
инференсом (тот же сборщик val-примеров, что у M3, без ретрейна и перекалибровки —
§2 плана M5+M6) — получается набор вероятностей ``deficit_prob`` горизонта
``policy.horizon_min`` по парам (зона, момент). Для каждого семейства δ-сдвиг
подбирается чистой функцией :func:`fit_delta` (бинарный поиск по монотонной доле
срабатываний) так, чтобы частота «любая ступень активна» ≈ ``policy.target_fire_rate``
в допуске ±1 п.п.; недостижимая цель (дискретный скачок доли, риск §8.4) фиксируется
честно — наилучшие δ и признак недостижения, без Platt/изотонной калибровки.

Калибровка порога сигнала (change ``policy-driver-signal``). По тем же val-дням
эпохи (роли — из снимка артефактов планирования) сети планирования обоих
семейств дают вероятности вреда на горизонте ``policy.signal.horizon_min`` по
парам (зона, момент). Для каждого семейства порог подбирается чистой функцией
:func:`fit_threshold` так, чтобы доля пар с вероятностью не ниже порога была
≈ ``policy.signal.target_fire_rate`` в допуске ±1 п.п. Результат —
``artifacts/signal-calibration.json`` и точечное обновление строки
``threshold:`` подсекции ``policy.signal`` ``config.yaml``.

Модуль в ``simulator/``, а не ``ml/`` (design решение 1): калибровка потребляет
``policy.stairs``/``target_fire_rate`` — предметную область политики, а ``ml`` не
знает про политику (решение 1 design ``m6-policy``). Направление зависимостей —
simulator импортирует ml публично, не наоборот.

Результат δ-калибровки — ``artifacts/policy-calibration.json`` (δ, частоты до/после,
target, допуск, факт достижения, имена каталогов артефактов, границы окна,
горизонт) и точечное обновление строки ``shift:`` секции ``policy:``
``config.yaml`` (design решение 2: PyYAML не сохраняет комментарии, поэтому
правится текст строки, а не перезаписывается YAML). Guard'ы до всякой записи:
отсутствие каталога любого семейства или строки ``shift:`` в конфиге — ошибка без
создания json и без правки конфига (CLI — exit 2). Процедура детерминирована:
повторный запуск даёт тот же json и те же δ.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np

from common.config import AppConfig, PolicyStairCfg, load_config
from common.timeutil import add_minutes
from ml.dataset import (
    N_FEATURES,
    RET_HORIZONS_MIN,
    SqliteRowSource,
    bucket_index,
    build_window,
    day_role,
    from_bucket_index,
    world_start,
)
from ml.infer import (
    collect_role_examples,
    latest_artifact_dir,
    load_model_artifact,
    predict_windows,
)
from ml.planning import (
    latest_planning_artifact_dir,
    load_planning_artifact,
    planning_targets,
    predict_planning_windows,
)
from simulator.branches import HYBRID_BRANCHES, run_branch_live
from simulator.exploration import signal_threshold
from simulator.policy import effective_prob

TOLERANCE = 0.01
"""Допуск частоты срабатываний: ±1 п.п. от цели (спека)."""

JSON_NAME = "policy-calibration.json"
"""Имя json-артефакта δ-калибровки в корне каталога артефактов."""

SIGNAL_JSON_NAME = "signal-calibration.json"
"""Имя json-артефакта калибровки порога сигнала (спека policy-driver-signal)."""

FAMILIES = ("mlp", "lstm")
"""Семейства моделей калибровки — обе ветки C/D вехи M5+M6."""

_DELTA_BOUND = 1.0
"""Граница поиска δ ∈ [−1, 1]: больший сдвиг бессмыслен (p_eff клипится в [0, 1])."""

_THRESHOLD_BOUND = 1.0
"""Граница поиска порога вероятности ∈ [0, 1]."""

_MAX_ITER = 100
"""Предел итераций бинарного поиска (запас на дискретный скачок доли, риск §8.4)."""

_SECTION_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*):")
"""Верхнеуровневая секция YAML-файла (строка без отступа, оканчивающаяся «:»)."""

_SHIFT_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)shift[ \t]*:[ \t]*\{(?P<body>[^}]*)\}(?P<tail>.*)$"
)
"""Строка ``shift:`` в flow-формате ``{ключ: значение, …}`` с хвостовым комментарием."""

_THRESHOLD_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)threshold[ \t]*:[ \t]*\{(?P<body>[^}]*)\}(?P<tail>.*)$"
)
"""Строка ``threshold:`` подсекции ``policy.signal`` в flow-формате."""

_ACTION_FLOW_RE = re.compile(
    r"^(?P<indent>[ \t]*)action[ \t]*:[ \t]*\{(?P<body>[^}]*)\}(?P<tail>.*)$"
)
"""Строка ``policy.action: {cost, signal_threshold}`` в flow-формате (dump PyYAML)."""

_ACTION_COST_RE = re.compile(r"(cost[ \t]*:[ \t]*)([^,}]+)")
"""Значение ``cost`` внутри flow-отображения ``policy.action``."""

_ACTION_THRESHOLD_RE = re.compile(r"(signal_threshold[ \t]*:[ \t]*)([^,}]+)")
"""Значение ``signal_threshold`` внутри flow-отображения ``policy.action``."""

_SHIFT_KEY_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*)[ \t]*:")
"""Ключ модели внутри flow-отображения строки ``shift:``/``threshold:``."""


class DeltaFit(NamedTuple):
    """Итог подбора δ семейства: сдвиг, частота при нём и факт достижения цели."""

    delta: float
    fire_rate: float
    target_reached: bool


def fire_fraction(
    probs: Sequence[float] | np.ndarray, delta: float, stairs: Sequence[PolicyStairCfg]
) -> float:
    """Доля вероятностей со сработавшей любой ступенью при сдвиге ``delta``.

    Срабатывание — ``effective_prob(p, delta) ≥ min(p_min)`` ступеней (любая
    ступень активна). Чистая функция, монотонная (неубывающая) по ``delta`` —
    основа бинарного поиска :func:`fit_delta`. Частота ступеней выражается
    аналитически по вероятностям — прогон мира на каждый δ не нужен (design
    решение 1).
    """

    if len(probs) == 0:
        raise ValueError("нет вероятностей для расчёта доли срабатываний")
    p_min = min(stair.p_min for stair in stairs)
    p_eff = effective_prob(np.asarray(probs, dtype=float), delta)
    return float(np.mean(p_eff >= p_min))


def fit_delta(
    probs: Sequence[float] | np.ndarray,
    *,
    target: float,
    stairs: Sequence[PolicyStairCfg],
    tolerance: float = TOLERANCE,
) -> DeltaFit:
    """Подобрать δ бинарным поиском в [−1, 1] до входа в допуск от ``target``.

    Доля срабатываний монотонна по δ, поэтому дихотомия сходится; поиск
    останавливается при первом δ, попавшем в допуск ±``tolerance``. Если ни один
    δ не попадает (дискретный скачок доли — риск §8.4), возвращается наилучший
    найденный δ с ``target_reached=False`` — ограничение фиксируется честно, без
    перекалибровки сетей.
    """

    lo, hi = -_DELTA_BOUND, _DELTA_BOUND
    best_delta, best_gap = lo, abs(fire_fraction(probs, lo, stairs) - target)
    for _ in range(_MAX_ITER):
        mid = (lo + hi) / 2.0
        frac = fire_fraction(probs, mid, stairs)
        gap = abs(frac - target)
        if gap < best_gap:
            best_delta, best_gap = mid, gap
        if gap <= tolerance:
            return DeltaFit(mid, frac, True)
        if frac < target:
            lo = mid
        else:
            hi = mid
    return DeltaFit(best_delta, fire_fraction(probs, best_delta, stairs), False)


class ThresholdFit(NamedTuple):
    """Итог подбора порога семейства: порог, доля при нём и факт достижения цели."""

    threshold: float
    fire_rate: float
    target_reached: bool


def threshold_fire_fraction(probs: Sequence[float] | np.ndarray, threshold: float) -> float:
    """Доля вероятностей не ниже порога — доля срабатываний сигнала.

    Срабатывание сигнала — ``p ≥ threshold`` (порог включается, как и ступень
    политики цены). Чистая функция, невозрастающая по ``threshold`` — основа
    бинарного поиска :func:`fit_threshold`.
    """

    if len(probs) == 0:
        raise ValueError("нет вероятностей для расчёта доли срабатываний сигнала")
    return float(np.mean(np.asarray(probs, dtype=float) >= threshold))


def fit_threshold(
    probs: Sequence[float] | np.ndarray,
    target: float,
    *,
    tolerance: float = TOLERANCE,
) -> ThresholdFit:
    """Подобрать порог сигнала бинарным поиском в [0, 1] до входа в допуск.

    Доля ``p ≥ threshold`` невозрастает по порогу, поэтому дихотомия сходится;
    поиск останавливается при первом пороге, попавшем в допуск ±``tolerance``
    от ``target``. Записываемый порог округляется до 3 знаков (как δ), и
    «частота после» считается уже при округлённом пороге — конфиг, json и
    фактическое поведение согласованы. Недостижимая цель (дискретный скачок
    доли, вырожденное распределение) фиксируется честно: наилучший найденный
    порог и ``target_reached=False``.
    """

    lo, hi = 0.0, _THRESHOLD_BOUND
    best_threshold = lo
    best_gap = abs(threshold_fire_fraction(probs, lo) - target)
    for _ in range(_MAX_ITER):
        mid = (lo + hi) / 2.0
        frac = threshold_fire_fraction(probs, mid)
        gap = abs(frac - target)
        if gap < best_gap:
            best_threshold, best_gap = mid, gap
        if gap <= tolerance:
            threshold = round(mid, 3)
            after = threshold_fire_fraction(probs, threshold)
            return ThresholdFit(threshold, after, abs(after - target) <= tolerance)
        if frac > target:
            lo = mid
        else:
            hi = mid
    threshold = round(best_threshold, 3)
    after = threshold_fire_fraction(probs, threshold)
    return ThresholdFit(threshold, after, abs(after - target) <= tolerance)


class LiveFit(NamedTuple):
    """Итог живого поиска ручки: значение, доля при нём, допуск, трасса испытаний."""

    value: float
    fire_rate: float
    target_reached: bool
    trace: list[tuple[float, float]]


def fit_live(
    evaluate: Callable[[float], float],
    lo: float,
    hi: float,
    start: float,
    target: float,
    tolerance: float,
    max_iter: int,
    increasing: bool,
) -> LiveFit:
    """Подобрать ручку regula falsi (Иллинойс) по живой доле ``evaluate``.

    Отрезок ``[lo, hi]``, старт — текущее значение (офлайн-калибровка). Следующая
    точка — интерполяция по концам; если она в крайней четверти отрезка
    (слабое сужение), берётся середина (дихотомия). Итог — наилучшая
    испытанная точка по |доля − цель|. Немонотонность не ломает процедуру.
    ``increasing=True`` для δ (доля неубывает), ``False`` для порога.
    """

    start = min(max(float(start), lo), hi)
    cache: dict[float, float] = {}
    trace: list[tuple[float, float]] = []
    best_value = start
    best_rate = 0.0
    best_gap = float("inf")

    def eval_at(x: float) -> float:
        nonlocal best_value, best_rate, best_gap
        x = min(max(float(x), lo), hi)
        cached = cache.get(x)
        if cached is not None:
            return cached
        if len(trace) >= max_iter:
            return best_rate
        rate = float(evaluate(x))
        cache[x] = rate
        trace.append((x, rate))
        gap = abs(rate - target)
        if gap < best_gap:
            best_value = x
            best_rate = rate
            best_gap = gap
        return rate

    def finished() -> bool:
        return best_gap <= tolerance or len(trace) >= max_iter

    eval_at(start)
    if finished():
        return LiveFit(best_value, best_rate, best_gap <= tolerance, list(trace))

    rate0 = cache[start]
    if increasing:
        bound = hi if rate0 < target else lo
    else:
        bound = lo if rate0 < target else hi
    probe = (start + bound) / 2.0
    eval_at(probe)
    if finished():
        return LiveFit(best_value, best_rate, best_gap <= tolerance, list(trace))

    a, b = (start, probe) if start <= probe else (probe, start)
    fa = cache[a] - target
    fb = cache[b] - target
    last_side = 0
    # AICODE-NOTE: Illinois regula falsi; if the interval did not shrink by half, bisect.

    while not finished():
        width = b - a
        if width <= 0.0:
            break
        fa_use = fa / 2.0 if last_side == 1 else fa
        fb_use = fb / 2.0 if last_side == -1 else fb
        if fa_use == fb_use:
            nxt = (a + b) / 2.0
        else:
            nxt = (a * fb_use - b * fa_use) / (fb_use - fa_use)
            if not (a < nxt < b):
                nxt = (a + b) / 2.0
        fm_rate = eval_at(nxt)
        if finished():
            break
        fm = fm_rate - target
        old_a, old_b, old_fa, old_fb = a, b, fa, fb
        if fa * fm <= 0.0:
            b, fb = nxt, fm
            last_side = 1
        else:
            a, fa = nxt, fm
            last_side = -1
        if (b - a) > width / 2.0:
            nxt = (old_a + old_b) / 2.0
            fm_rate = eval_at(nxt)
            if finished():
                break
            fm = fm_rate - target
            if old_fa * fm <= 0.0:
                a, b, fa, fb = old_a, nxt, old_fa, fm
                last_side = 1
            else:
                a, b, fa, fb = nxt, old_b, fm, old_fb
                last_side = -1
        if fa * fb > 0.0 and lo not in cache:
            eval_at(lo)
            if finished():
                break
            if lo < a:
                a, fa = lo, cache[lo] - target
        if fa * fb > 0.0 and hi not in cache:
            eval_at(hi)
            if finished():
                break
            if hi > b:
                b, fb = hi, cache[hi] - target

    return LiveFit(best_value, best_rate, best_gap <= tolerance, list(trace))


_LIVE_BRANCH = {"mlp": "c-mlp", "lstm": "d-lstm"}
"""Ветки сетки, на которых крутится живой поиск по семейству."""

_HYBRID_BRANCH = {family: branch for branch, family in HYBRID_BRANCHES.items()}
"""Гибридные ветки для живого поиска порога сигнала по семейству."""


class _ValProbs(NamedTuple):
    """Собранные вероятности val-эпохи и контекст записи в json."""

    probs: dict[str, np.ndarray]
    first_day: int  # первый валидационный день (нумерация дней мира с 1)
    last_day: int  # последний валидационный день
    dirs: dict[str, Path]  # каталоги артефактов семейств


def _collect_val_probs(
    cfg: AppConfig, *, db_path: str | Path, artifacts_root: str | Path
) -> _ValProbs:
    """Вероятности ``deficit_prob`` горизонта ``policy.horizon_min`` по val-парам.

    Guard'ы до всякой записи: каталоги обоих семейств должны существовать
    (``FileNotFoundError``), снимки ``ml_cfg`` сетей — совпадать в границах
    ролей и окне (иначе наборы пар разошлись бы), набор val-пар — непуст.
    Примеры собираются один раз сборщиком val-роли (:func:`ml.infer.collect_role_examples`
    со снимком артефакта), инференс обоих семейств — одним батчем
    :func:`ml.infer.predict_windows` на одних окнах.
    """

    dirs = {family: latest_artifact_dir(artifacts_root, family) for family in FAMILIES}
    zones = [zone.id for zone in cfg.city.zones]
    n_zones = max(zones) + 1
    artifacts = {family: load_model_artifact(dirs[family], n_zones=n_zones) for family in FAMILIES}
    snapshots = {
        (
            artifact.ml_cfg.train_days,
            artifact.ml_cfg.val_days,
            artifact.ml_cfg.test_days,
            artifact.ml_cfg.window_hours,
        )
        for artifact in artifacts.values()
    }
    if len(snapshots) > 1:
        raise ValueError(
            f"снимки конфига сетей расходятся в границах ролей или окне ({sorted(snapshots)})"
            " — наборы val-пар разошлись бы; переобучите сети одним запуском train"
        )
    snapshot = artifacts[FAMILIES[0]].ml_cfg

    source = SqliteRowSource(db_path)
    examples = collect_role_examples(
        source, snapshot, zones=zones, start=world_start(cfg), role="val"
    )
    if len(examples.keys) == 0:
        raise ValueError(f"нет val-примеров в {db_path} — проверьте БД эпохи и границы ролей")

    horizon = cfg.policy.horizon_min
    if horizon not in RET_HORIZONS_MIN:
        raise ValueError(
            f"policy.horizon_min={horizon} вне горизонтов контракта {RET_HORIZONS_MIN}"
        )
    horizon_idx = RET_HORIZONS_MIN.index(horizon)

    probs: dict[str, np.ndarray] = {}
    for family in FAMILIES:
        _norm_requests, _norm_free, family_probs = predict_windows(
            artifacts[family], examples.windows, [zone_id for zone_id, _ in examples.keys]
        )
        probs[family] = family_probs[:, horizon_idx].copy()
    return _ValProbs(
        probs=probs,
        first_day=snapshot.train_days - snapshot.val_days + 1,
        last_day=snapshot.train_days,
        dirs=dirs,
    )


def _calibrate_payload(cfg: AppConfig, *, db_path: str | Path, artifacts_root: str | Path) -> dict:
    """Payload json-артефакта: δ, частоты до/после, факт достижения и контекст.

    δ округляется до 3 знаков до расчёта «частоты после» — записанный в json и
    конфиг сдвиг, заявленная частота и фактическое поведение политики согласованы;
    round-trip «загрузка конфига даёт сдвиги, равные json» выполняется точно.
    """

    collected = _collect_val_probs(cfg, db_path=db_path, artifacts_root=artifacts_root)
    stairs = cfg.policy.stairs
    target = cfg.policy.target_fire_rate

    families: dict[str, dict] = {}
    shift: dict[str, float] = {}
    for family in FAMILIES:
        before = fire_fraction(collected.probs[family], 0.0, stairs)
        fit = fit_delta(collected.probs[family], target=target, stairs=stairs)
        delta = round(fit.delta, 3)
        after = fire_fraction(collected.probs[family], delta, stairs)
        families[family] = {
            "delta": delta,
            "fire_rate_before": round(before, 6),
            "fire_rate_after": round(after, 6),
            "target_reached": bool(abs(after - target) <= TOLERANCE),
            "artifact_dir": collected.dirs[family].name,
        }
        shift[family] = delta
    return {
        "mode": "offline",
        "shift": shift,
        "families": families,
        "target_fire_rate": target,
        "tolerance": TOLERANCE,
        "window_days": {"first_day": collected.first_day, "last_day": collected.last_day},
        "horizon_min": cfg.policy.horizon_min,
    }


def _write_json(payload: dict, artifacts_root: str | Path) -> Path:
    """Записать json-артефакт калибровки (детерминированный вывод — фиксированный
    порядок ключей и ``ensure_ascii=False``)."""

    json_path = Path(artifacts_root) / JSON_NAME
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return json_path


def _resolve_root(cfg: AppConfig, artifacts_root: str | Path | None) -> Path:
    """Корень артефактов: явный параметр или ``ml.artifacts_root`` конфига.

    ``None`` — ключ конфига (change ``world-final-config``); дефолт
    ``artifacts`` сохраняет прежние пути эталонного мира.
    """

    return Path(cfg.ml.artifacts_root) if artifacts_root is None else Path(artifacts_root)


def calibrate_shifts(
    cfg: AppConfig,
    *,
    db_path: str | Path | None = None,
    artifacts_root: str | Path | None = None,
) -> tuple[dict, Path]:
    """Процедура калибровки (задача 1.3): подбор δ обоих семейств и запись json.

    ``db_path=None`` — БД из ``cfg.ml.db``. Guard'ы отсутствия артефактов и пустой
    val-роли срабатывают до записи. ``artifacts_root=None`` — ``ml.artifacts_root``
    конфига. Возвращает (payload, путь json).
    """

    root = _resolve_root(cfg, artifacts_root)
    payload = _calibrate_payload(
        cfg, db_path=cfg.ml.db if db_path is None else db_path, artifacts_root=root
    )
    return payload, _write_json(payload, root)


# ---------------------------------------------------------------------------
# Калибровка порога сигнала водителям (change policy-driver-signal)
# ---------------------------------------------------------------------------


class _SignalValProbs(NamedTuple):
    """Вероятности val-эпохи сетей планирования и контекст записи в json."""

    probs: dict[str, np.ndarray]
    first_day: int  # первый валидационный день (нумерация дней мира с 1)
    last_day: int  # последний валидационный день
    dirs: dict[str, Path]  # каталоги артефактов семейств планирования


def _signal_val_windows(
    cfg: AppConfig, source: SqliteRowSource, snapshot
) -> tuple[np.ndarray, list[tuple[int, datetime]]]:
    """Окна val-примеров планирования: ``(n, steps, 17)`` и ключи (зона, ts).

    Перебор повторяет сборщик обучающих примеров планирования
    (:func:`ml.planning.collect_planning_examples`): окно истории строится
    без утечки будущего, пара берётся только при полном окне цели — так наборы
    пар совпадают с val-ролью сетей планирования.
    """

    zones = [zone.id for zone in cfg.city.zones]
    step = cfg.engine.agg_step_min
    horizons = list(snapshot.planning.horizons_min)
    steps = int(snapshot.window_hours * 60 // step)
    if steps <= 0:
        raise ValueError(f"ml.window_hours={snapshot.window_hours} даёт пустое окно истории")
    first_ts, last_ts = source.time_range()
    from_idx = bucket_index(first_ts, step) + (steps - 1)
    until_idx = (
        bucket_index(last_ts, step) - (max(horizons) + snapshot.planning.window_min) // step + 1
    )
    start = world_start(cfg)
    windows: list[np.ndarray] = []
    keys: list[tuple[int, datetime]] = []
    for idx in range(from_idx, until_idx + 1):
        ts = from_bucket_index(idx, step)
        role = day_role(
            ts,
            start,
            train_days=snapshot.train_days,
            val_days=snapshot.val_days,
            test_days=snapshot.test_days,
        )
        if role != "val":
            continue
        for zone_id in zones:
            window = build_window(source, zone_id, ts, window_hours=snapshot.window_hours)
            if window is None:
                continue
            targets = planning_targets(
                source,
                zone_id,
                ts,
                horizons_min=horizons,
                window_min=snapshot.planning.window_min,
                agg_step_min=step,
            )
            if targets is None:
                continue
            windows.append(window)
            keys.append((zone_id, ts))
    if not windows:
        return np.empty((0, steps, N_FEATURES), dtype=float), keys
    return np.stack(windows), keys


def _collect_signal_probs(
    cfg: AppConfig, *, db_path: str | Path, planning_artifacts_root: str | Path
) -> _SignalValProbs:
    """Вероятности вреда сетей планирования горизонта ``policy.signal.horizon_min``.

    Guard'ы до всякой записи: каталоги обоих семейств должны существовать
    (``FileNotFoundError``), снимки ``ml_cfg`` — совпадать в границах ролей,
    окне и горизонтах (иначе наборы пар и колонки разошлись бы), горизонт
    сигнала — входить в горизонты снимка (``ValueError``), val-пары — быть
    непустыми. Инференс обоих семейств — одним батчем на одних окнах.
    """

    dirs = {
        family: latest_planning_artifact_dir(planning_artifacts_root, family) for family in FAMILIES
    }
    zones = [zone.id for zone in cfg.city.zones]
    n_zones = max(zones) + 1
    artifacts = {
        family: load_planning_artifact(dirs[family], n_zones=n_zones) for family in FAMILIES
    }
    snapshots = {
        (
            artifact.ml_cfg.train_days,
            artifact.ml_cfg.val_days,
            artifact.ml_cfg.test_days,
            artifact.ml_cfg.window_hours,
            tuple(artifact.ml_cfg.planning.horizons_min),
            artifact.ml_cfg.planning.window_min,
        )
        for artifact in artifacts.values()
    }
    if len(snapshots) > 1:
        raise ValueError(
            f"снимки сетей планирования расходятся в границах ролей, окне или горизонтах"
            f" ({sorted(snapshots)}) — переобучите сети одним запуском plan-train"
        )
    snapshot = artifacts[FAMILIES[0]].ml_cfg
    horizons = list(snapshot.planning.horizons_min)
    horizon = cfg.policy.signal.horizon_min
    if horizon not in horizons:
        raise ValueError(
            f"policy.signal.horizon_min={horizon} вне горизонтов артефакта {horizons}"
            f" ({artifacts[FAMILIES[0]].model_version})"
        )
    horizon_idx = horizons.index(horizon)

    windows, keys = _signal_val_windows(cfg, SqliteRowSource(db_path), snapshot)
    if not keys:
        raise ValueError(
            f"нет val-примеров планирования в {db_path} — проверьте БД эпохи"
            " и границы ролей снимка артефактов"
        )
    probs: dict[str, np.ndarray] = {}
    for family in FAMILIES:
        family_probs = predict_planning_windows(
            artifacts[family], windows, [zone_id for zone_id, _ in keys]
        )
        probs[family] = family_probs[:, horizon_idx].copy()
    return _SignalValProbs(
        probs=probs,
        first_day=snapshot.train_days - snapshot.val_days + 1,
        last_day=snapshot.train_days,
        dirs=dirs,
    )


def _signal_payload(
    cfg: AppConfig, *, db_path: str | Path, planning_artifacts_root: str | Path
) -> dict:
    """Payload json-артефакта: пороги, доли, цель, допуск и контекст (спека)."""

    collected = _collect_signal_probs(
        cfg, db_path=db_path, planning_artifacts_root=planning_artifacts_root
    )
    target = cfg.policy.signal.target_fire_rate
    families: dict[str, dict] = {}
    thresholds: dict[str, float] = {}
    for family in FAMILIES:
        fit = fit_threshold(collected.probs[family], target)
        thresholds[family] = fit.threshold
        families[family] = {
            "threshold": fit.threshold,
            "fire_rate": round(fit.fire_rate, 6),
            "target_reached": bool(fit.target_reached),
            "artifact_dir": collected.dirs[family].name,
        }
    return {
        "mode": "offline",
        "threshold": thresholds,
        "families": families,
        "hybrid_threshold": {family: thresholds[family] for family in FAMILIES},
        "target_fire_rate": target,
        "tolerance": TOLERANCE,
        "window_days": {"first_day": collected.first_day, "last_day": collected.last_day},
        "horizon_min": cfg.policy.signal.horizon_min,
        "mult": cfg.policy.signal.mult,
        "artifacts_root": str(planning_artifacts_root),
    }


def _write_signal_json(payload: dict, artifacts_root: str | Path) -> Path:
    """Записать json-артефакт калибровки сигнала (детерминированный вывод)."""

    json_path = Path(artifacts_root) / SIGNAL_JSON_NAME
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return json_path


def calibrate_signal(
    cfg: AppConfig,
    *,
    db_path: str | Path | None = None,
    planning_artifacts_root: str | Path | None = None,
    artifacts_root: str | Path | None = None,
) -> tuple[dict, Path]:
    """Процедура калибровки порога (change ``policy-driver-signal``).

    ``db_path=None`` — БД из ``cfg.ml.db``; ``planning_artifacts_root=None`` —
    ``ml.planning.artifacts_root`` конфига; ``artifacts_root=None`` — корень
    ``ml.artifacts_root`` конфига, куда пишется ``signal-calibration.json``.
    Guard'ы отсутствия артефактов и пустой val-роли срабатывают до записи.
    Возвращает (payload, путь json).
    """

    root = Path(
        cfg.ml.planning.artifacts_root
        if planning_artifacts_root is None
        else planning_artifacts_root
    )
    payload = _signal_payload(
        cfg,
        db_path=cfg.ml.db if db_path is None else db_path,
        planning_artifacts_root=root,
    )
    return payload, _write_signal_json(payload, _resolve_root(cfg, artifacts_root))


def _replace_shift_line(text: str, shift: Mapping[str, float]) -> str:
    """Точечная замена строки ``shift:`` секции ``policy:`` (design решение 2).

    Меняется только значения ключей внутри flow-отображения: отступ, порядок
    ключей строки и хвостовой комментарий сохраняются, остальной файл не
    трогается. Строка не найдена (конфиг heterodox) или в ``shift`` нет значения
    для ключа строки — ``ValueError`` без записи (чинится руками).
    """

    lines = text.splitlines(keepends=True)
    section: str | None = None
    for i, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        top = _SECTION_RE.match(stripped)
        if top:
            section = top.group(1)
            continue
        if section != "policy":
            continue
        matched = _SHIFT_LINE_RE.match(stripped)
        if matched is None:
            continue
        keys = _SHIFT_KEY_RE.findall(matched.group("body"))
        if not keys:
            raise ValueError("строка 'shift:' секции 'policy:' не содержит ключей моделей")
        missing = [key for key in keys if key not in shift]
        if missing:
            raise ValueError(
                f"нет δ-сдвигов для моделей {missing} — калибровка возвращает {sorted(shift)}"
            )
        new_body = ", ".join(f"{key}: {float(shift[key]):.3f}" for key in keys)
        eol = line[len(stripped) :]
        lines[i] = f"{matched.group('indent')}shift: {{{new_body}}}{matched.group('tail')}{eol}"
        return "".join(lines)
    raise ValueError("строка 'shift:' в секции 'policy:' не найдена — обновите config.yaml вручную")


def update_config_shift(config_path: str | Path, shift: Mapping[str, float]) -> None:
    """Обновить ``policy.shift`` конфига подобранными δ (задача 1.4).

    Точечная правка текста (комментарии эталона сохраняются); при отсутствии
    строки ``shift:`` исключение поднимается до записи — файл не трогается.
    """

    path = Path(config_path)
    new_text = _replace_shift_line(path.read_text(encoding="utf-8"), shift)
    path.write_text(new_text, encoding="utf-8")


def _replace_subsection_mapping_line(
    text: str,
    *,
    subsection: str,
    values: Mapping[str, float],
    value_label: str,
) -> str:
    """Точечно заменить flow-строку ``threshold:`` внутри подсекции ``policy.<name>``.

    Меняются только значения ключей внутри flow-отображения: отступ, порядок
    ключей и хвостовой комментарий сохраняются, остальной файл не трогается.
    Строка не найдена или в ``values`` нет значения для ключа строки —
    ``ValueError`` без записи (чинится руками).
    """

    lines = text.splitlines(keepends=True)
    section: str | None = None
    block_indent: int | None = None
    for i, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        top = _SECTION_RE.match(stripped)
        if top and not stripped.startswith((" ", "\t")):
            section = top.group(1)
            block_indent = None
            continue
        if section != "policy":
            continue
        indent = len(stripped) - len(stripped.lstrip(" \t"))
        body = stripped.strip()
        if block_indent is None:
            if body.startswith(f"{subsection}:"):
                block_indent = indent
            continue
        if body and indent <= block_indent:
            block_indent = None
            if body.startswith(f"{subsection}:"):
                block_indent = indent
            continue
        matched = _THRESHOLD_LINE_RE.match(stripped)
        if matched is None:
            continue
        keys = _SHIFT_KEY_RE.findall(matched.group("body"))
        if not keys:
            raise ValueError(
                f"строка 'threshold:' подсекции 'policy.{subsection}' не содержит семейств"
            )
        missing = [key for key in keys if key not in values]
        if missing:
            raise ValueError(
                f"нет {value_label} для семейств {missing} — калибровка возвращает {sorted(values)}"
            )
        new_body = ", ".join(f"{key}: {float(values[key]):.3f}" for key in keys)
        eol = line[len(stripped) :]
        lines[i] = f"{matched.group('indent')}threshold: {{{new_body}}}{matched.group('tail')}{eol}"
        return "".join(lines)
    raise ValueError(
        f"строка 'threshold:' в секции 'policy.{subsection}' не найдена —"
        " обновите config.yaml вручную"
    )


def _replace_threshold_line(text: str, thresholds: Mapping[str, float]) -> str:
    """Точечная замена строки ``threshold:`` подсекции ``policy.signal``."""

    return _replace_subsection_mapping_line(
        text,
        subsection="signal",
        values=thresholds,
        value_label="порогов",
    )


def _replace_hybrid_threshold_line(text: str, thresholds: Mapping[str, float]) -> str:
    """Точечная замена строки ``threshold:`` подсекции ``policy.hybrid``."""

    return _replace_subsection_mapping_line(
        text,
        subsection="hybrid",
        values=thresholds,
        value_label="порогов",
    )


def _render_action_threshold(value: float | None) -> str:
    """YAML-скаляр порога сигнала ветки E: ``null`` или три знака после запятой."""

    if value is None:
        return "null"
    return f"{value:.3f}"


def _replace_action_flow_body(body: str, cost: float, signal_threshold_value: float | None) -> str:
    """Подставить ``cost`` и ``signal_threshold`` в тело flow-отображения."""

    if _ACTION_COST_RE.search(body) is None or _ACTION_THRESHOLD_RE.search(body) is None:
        raise ValueError(
            "строки cost и signal_threshold подсекции policy.action не найдены —"
            " обновите config.yaml вручную"
        )
    with_cost = _ACTION_COST_RE.sub(rf"\g<1>{cost:.3f}", body, count=1)
    return _ACTION_THRESHOLD_RE.sub(
        rf"\g<1>{_render_action_threshold(signal_threshold_value)}", with_cost, count=1
    )


def _replace_action_lines(text: str, cost: float, signal_threshold_value: float | None) -> str:
    """Точечная замена ``cost`` и ``signal_threshold`` подсекции ``policy.action``."""

    lines = text.splitlines(keepends=True)
    section: str | None = None
    in_action = False
    action_indent = 0
    found_cost = False
    found_threshold = False
    for index, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        top = _SECTION_RE.match(stripped)
        if top and not stripped.startswith(" "):
            section = top.group(1)
            in_action = False
            continue
        if section != "policy":
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        body = stripped.strip()
        eol = line[len(stripped) :]
        # AICODE-NOTE: PyYAML dumps nested policy.action as flow; config.yaml keeps block keys.
        flow = _ACTION_FLOW_RE.match(stripped)
        if flow is not None:
            new_body = _replace_action_flow_body(flow.group("body"), cost, signal_threshold_value)
            lines[index] = f"{flow.group('indent')}action: {{{new_body}}}{flow.group('tail')}{eol}"
            found_cost = True
            found_threshold = True
            in_action = False
            continue
        if body.startswith("action:") and indent == 2:
            in_action = True
            action_indent = indent
            continue
        if in_action and body and indent <= action_indent:
            in_action = False
        if not in_action:
            continue
        comment = ""
        if "#" in body:
            comment = body[body.index("#") :]
            spacer = "  " if comment else ""
        else:
            spacer = ""
        if body.startswith("cost:"):
            lines[index] = f"{' ' * indent}cost: {cost:.3f}{spacer}{comment}{eol}"
            found_cost = True
        elif body.startswith("signal_threshold:"):
            rendered = _render_action_threshold(signal_threshold_value)
            lines[index] = f"{' ' * indent}signal_threshold: {rendered}{spacer}{comment}{eol}"
            found_threshold = True
    if not found_cost or not found_threshold:
        raise ValueError(
            "строки cost и signal_threshold подсекции policy.action не найдены —"
            " обновите config.yaml вручную"
        )
    return "".join(lines)


def update_config_threshold(config_path: str | Path, thresholds: Mapping[str, float]) -> None:
    """Обновить ``policy.signal.threshold`` конфига подобранными порогами.

    Точечная правка текста (комментарии эталона сохраняются); при отсутствии
    строки ``threshold:`` исключение поднимается до записи — файл не трогается.
    """

    path = Path(config_path)
    new_text = _replace_threshold_line(path.read_text(encoding="utf-8"), thresholds)
    path.write_text(new_text, encoding="utf-8")


def update_config_hybrid_threshold(
    config_path: str | Path, thresholds: Mapping[str, float]
) -> None:
    """Обновить ``policy.hybrid.threshold`` конфига подобранными порогами.

    Точечная правка текста (комментарии эталона сохраняются); при отсутствии
    строки ``threshold:`` подсекции ``hybrid`` исключение поднимается до записи.
    """

    path = Path(config_path)
    new_text = _replace_hybrid_threshold_line(path.read_text(encoding="utf-8"), thresholds)
    path.write_text(new_text, encoding="utf-8")


def _live_window(cfg: AppConfig) -> tuple[int, int, datetime, bool]:
    """Калибровочное окно: дни, граница активации, признак захвата train-дней."""

    width = cfg.policy.live_calibration.window_days
    if width is None:
        width = cfg.ml.val_days
    last_day = cfg.ml.train_days
    first_day = last_day - width + 1
    activation = add_minutes(world_start(cfg), (first_day - 1) * 1440)
    val_first = cfg.ml.train_days - cfg.ml.val_days + 1
    return first_day, last_day, activation, first_day < val_first


def _guard_live_artifacts(cfg: AppConfig) -> dict[str, Path]:
    """Каталоги артефактов, нужные каналу, до первого прогона."""

    dirs: dict[str, Path] = {}
    channel = cfg.policy.channel
    if channel in ("price", "both"):
        root = Path(cfg.ml.artifacts_root)
        for family in FAMILIES:
            dirs[family] = latest_artifact_dir(root, family)
    # Гибридные ветки всегда включают проактивный сигнал — артефакты
    # планирования обоих семейств обязательны до первого прогона.
    planning_root = Path(cfg.ml.planning.artifacts_root)
    for family in FAMILIES:
        latest_planning_artifact_dir(planning_root, family)
    if channel in ("price", "both"):
        dirs["action"] = latest_artifact_dir(Path(cfg.ml.artifacts_root) / "action", "mlp")
    return dirs


def _with_shift(cfg: AppConfig, family: str, delta: float) -> AppConfig:
    """Копия конфига с δ семейства ``family``; остальные сдвиги без изменений."""

    shift = dict(cfg.policy.shift)
    shift[family] = delta
    return cfg.model_copy(update={"policy": cfg.policy.model_copy(update={"shift": shift})})


def _with_action_cost(cfg: AppConfig, cost: float) -> AppConfig:
    """Копия конфига с ручкой ``policy.action.cost``."""

    action = cfg.policy.action.model_copy(update={"cost": cost})
    policy = cfg.policy.model_copy(update={"action": action})
    return cfg.model_copy(update={"policy": policy})


def _with_action_threshold(cfg: AppConfig, threshold: float) -> AppConfig:
    """Копия конфига с порогом сигнала ветки E."""

    action = cfg.policy.action.model_copy(update={"signal_threshold": threshold})
    policy = cfg.policy.model_copy(update={"action": action})
    return cfg.model_copy(update={"policy": policy})


def _with_threshold(cfg: AppConfig, family: str, threshold: float) -> AppConfig:
    """Копия конфига с порогом сигнала семейства ``family``."""

    thresholds = dict(cfg.policy.signal.threshold)
    thresholds[family] = threshold
    signal = cfg.policy.signal.model_copy(update={"threshold": thresholds})
    return cfg.model_copy(update={"policy": cfg.policy.model_copy(update={"signal": signal})})


def _with_hybrid_threshold(cfg: AppConfig, family: str, threshold: float) -> AppConfig:
    """Копия конфига с порогом сигнала гибридной ветки семейства ``family``."""

    thresholds = dict(cfg.policy.hybrid.threshold)
    thresholds[family] = threshold
    hybrid = cfg.policy.hybrid.model_copy(update={"threshold": thresholds})
    return cfg.model_copy(update={"policy": cfg.policy.model_copy(update={"hybrid": hybrid})})


def _with_channel(cfg: AppConfig, channel: str) -> AppConfig:
    """Копия конфига с другим ``policy.channel`` (зонд реактивного сигнала B)."""

    policy = cfg.policy.model_copy(update={"channel": channel})
    return cfg.model_copy(update={"policy": policy})


def calibrate_live(cfg: AppConfig) -> tuple[dict, dict]:
    """Живая калибровка δ и порога: прогоны на окне train, без тест-недели.

    Guard артефактов — до первого прогона. Цель ``reactive`` — один прогон
    ``b-reactive``; число — без него. Раунды «сигнал → цена» по ``policy.channel``.
    Возвращает (policy-payload, signal-payload) без записи файлов.
    """

    live = cfg.policy.live_calibration
    channel = cfg.policy.channel
    need_price = channel in ("price", "both")
    need_signal = channel in ("heatmap", "both")
    artifact_dirs = _guard_live_artifacts(cfg)
    first_day, last_day, activation, covers_train = _live_window(cfg)
    days = cfg.ml.train_days
    target_source: str | float = live.target

    if live.target == "reactive":
        print("live-calibration: probe b-reactive", flush=True)
        b_rates = run_branch_live("b-reactive", cfg, days=days, activation=activation)
        price_target = b_rates["price_fire_rate"]
        signal_target = b_rates["signal_fire_rate"]
        print(
            f"live-calibration: window={first_day}-{last_day}"
            f" price_target={price_target} signal_target={signal_target}",
            flush=True,
        )
    else:
        price_target = float(live.target)
        signal_target = float(live.target)
        b_rates = None
        print(
            f"live-calibration: window={first_day}-{last_day}"
            f" price_target={price_target} signal_target={signal_target}",
            flush=True,
        )

    if need_price and price_target is None:
        raise ValueError("цель reactive: у ветки B нет доли срабатываний цены")
    if need_signal and signal_target is None:
        raise ValueError("цель reactive: у ветки B нет доли срабатываний сигнала")

    # Цель порога гибридного сигнала: живая доля реактивного сигнала B в том
    # же окне (для target: reactive) или заданное число. В канале price ветка
    # B не строит контур сигнала — зондируем его в канале heatmap тем же миром.
    hybrid_signal_target: float | None
    if b_rates is not None and b_rates["signal_fire_rate"] is not None:
        hybrid_signal_target = float(b_rates["signal_fire_rate"])
    elif b_rates is not None:
        print("live-calibration: probe b-reactive signal", flush=True)
        heat_rates = run_branch_live(
            "b-reactive", _with_channel(cfg, "heatmap"), days=days, activation=activation
        )
        hybrid_signal_target = float(heat_rates["signal_fire_rate"])
    else:
        hybrid_signal_target = float(signal_target)
    if hybrid_signal_target is None:
        raise ValueError("цель reactive: у ветки B нет доли срабатываний сигнала")

    working = cfg
    shifts = dict(cfg.policy.shift)
    thresholds = dict(cfg.policy.signal.threshold)
    hybrid_thresholds = dict(cfg.policy.hybrid.threshold)
    action_cost = cfg.policy.action.cost
    action_threshold = cfg.policy.action.signal_threshold
    trace: list[dict] = []
    verified: dict[str, dict] = {}
    verified_hybrid: dict[str, dict] = {}
    verified_action = {"price_fire_rate": None, "signal_fire_rate": None}

    def append_trace(round_i: int, channel_name: str, family: str, fit: LiveFit) -> None:
        for value, rate in fit.trace:
            trace.append(
                {
                    "round": round_i,
                    "channel": channel_name,
                    "family": family,
                    "value": value,
                    "fire_rate": rate,
                }
            )

    def evaluate_price(family: str, delta: float) -> float:
        # AICODE-NOTE: one line per 30-day eval; CLI otherwise stays silent until the end.
        print(f"live-eval: price family={family} delta={delta:.3f}", flush=True)
        rates = run_branch_live(
            _LIVE_BRANCH[family],
            _with_shift(working, family, delta),
            days=days,
            activation=activation,
        )
        print(
            f"live-eval: price family={family} rate={rates['price_fire_rate']}",
            flush=True,
        )
        return float(rates["price_fire_rate"])

    def evaluate_signal(family: str, threshold: float) -> float:
        print(
            f"live-eval: signal family={family} threshold={threshold:.3f}",
            flush=True,
        )
        rates = run_branch_live(
            _LIVE_BRANCH[family],
            _with_threshold(working, family, threshold),
            days=days,
            activation=activation,
        )
        print(
            f"live-eval: signal family={family} rate={rates['signal_fire_rate']}",
            flush=True,
        )
        return float(rates["signal_fire_rate"])

    def evaluate_action_cost(cost: float) -> float:
        print(f"live-eval: price family=action cost={cost:.3f}", flush=True)
        rates = run_branch_live(
            "e-action",
            _with_action_cost(working, cost),
            days=days,
            activation=activation,
        )
        print(
            f"live-eval: price family=action rate={rates['price_fire_rate']}",
            flush=True,
        )
        return float(rates["price_fire_rate"])

    def evaluate_action_signal(threshold: float) -> float:
        print(f"live-eval: signal family=action threshold={threshold:.3f}", flush=True)
        rates = run_branch_live(
            "e-action",
            _with_action_threshold(working, threshold),
            days=days,
            activation=activation,
        )
        print(
            f"live-eval: signal family=action rate={rates['signal_fire_rate']}",
            flush=True,
        )
        return float(rates["signal_fire_rate"])

    def evaluate_hybrid_signal(family: str, threshold: float) -> float:
        print(
            f"live-eval: hybrid_signal family={family} threshold={threshold:.3f}",
            flush=True,
        )
        rates = run_branch_live(
            _HYBRID_BRANCH[family],
            _with_hybrid_threshold(working, family, threshold),
            days=days,
            activation=activation,
        )
        print(
            f"live-eval: hybrid_signal family={family} rate={rates['signal_fire_rate']}",
            flush=True,
        )
        return float(rates["signal_fire_rate"])

    for round_i in range(1, live.max_rounds + 1):
        if need_signal:
            for family in FAMILIES:
                fit = fit_live(
                    partial(evaluate_signal, family),
                    lo=0.0,
                    hi=1.0,
                    start=working.policy.signal.threshold[family],
                    target=float(signal_target),
                    tolerance=live.tolerance,
                    max_iter=live.max_iter,
                    increasing=False,
                )
                thresholds[family] = round(fit.value, 3)
                working = _with_threshold(working, family, thresholds[family])
                append_trace(round_i, "signal", family, fit)
        if need_price:
            for family in FAMILIES:
                fit = fit_live(
                    partial(evaluate_price, family),
                    lo=-1.0,
                    hi=1.0,
                    start=working.policy.shift[family],
                    target=float(price_target),
                    tolerance=live.tolerance,
                    max_iter=live.max_iter,
                    increasing=True,
                )
                shifts[family] = round(fit.value, 3)
                working = _with_shift(working, family, shifts[family])
                append_trace(round_i, "price", family, fit)
        if need_price:
            fit = fit_live(
                evaluate_action_cost,
                lo=0.0,
                hi=5.0,
                start=action_cost,
                target=float(price_target),
                tolerance=live.tolerance,
                max_iter=live.max_iter,
                increasing=False,
            )
            action_cost = round(fit.value, 3)
            working = _with_action_cost(working, action_cost)
            append_trace(round_i, "price", "action", fit)
        if need_signal:
            fit = fit_live(
                evaluate_action_signal,
                lo=0.0,
                hi=1.0,
                start=signal_threshold(working),
                target=float(signal_target),
                tolerance=live.tolerance,
                max_iter=live.max_iter,
                increasing=False,
            )
            action_threshold = round(fit.value, 3)
            working = _with_action_threshold(working, action_threshold)
            append_trace(round_i, "signal", "action", fit)
        # Гибридные ветки всегда имеют оба рычага: подбираем порог их сигнала
        # к тому же бюджету, что и остальные контуры сигнала.
        for family in FAMILIES:
            fit = fit_live(
                partial(evaluate_hybrid_signal, family),
                lo=0.0,
                hi=1.0,
                start=working.policy.hybrid.threshold[family],
                target=float(hybrid_signal_target),
                tolerance=live.tolerance,
                max_iter=live.max_iter,
                increasing=False,
            )
            hybrid_thresholds[family] = round(fit.value, 3)
            working = _with_hybrid_threshold(working, family, hybrid_thresholds[family])
            append_trace(round_i, "hybrid_signal", family, fit)

        all_ok = True
        for family in FAMILIES:
            verified[family] = run_branch_live(
                _LIVE_BRANCH[family], working, days=days, activation=activation
            )
            if (
                need_price
                and abs(float(verified[family]["price_fire_rate"]) - float(price_target))
                > live.tolerance
            ):
                all_ok = False
            if (
                need_signal
                and abs(float(verified[family]["signal_fire_rate"]) - float(signal_target))
                > live.tolerance
            ):
                all_ok = False
        verified_action = run_branch_live("e-action", working, days=days, activation=activation)
        if (
            need_price
            and abs(float(verified_action["price_fire_rate"]) - float(price_target))
            > live.tolerance
        ):
            all_ok = False
        if (
            need_signal
            and abs(float(verified_action["signal_fire_rate"]) - float(signal_target))
            > live.tolerance
        ):
            all_ok = False
        for family in FAMILIES:
            verified_hybrid[family] = run_branch_live(
                _HYBRID_BRANCH[family], working, days=days, activation=activation
            )
            hybrid_rate = verified_hybrid[family]["signal_fire_rate"]
            if (
                hybrid_rate is None
                or abs(float(hybrid_rate) - hybrid_signal_target) > live.tolerance
            ):
                all_ok = False
        if all_ok:
            break

    window = {"first_day": first_day, "last_day": last_day}
    policy_families = {}
    signal_families = {}
    hybrid_families = {}
    for family in FAMILIES:
        price_rate = verified[family]["price_fire_rate"]
        signal_rate = verified[family]["signal_fire_rate"]
        hybrid_rate = verified_hybrid[family]["signal_fire_rate"]
        hybrid_price_rate = verified_hybrid[family]["price_fire_rate"]
        hybrid_families[family] = {
            "threshold": hybrid_thresholds[family],
            "fire_rate": None if hybrid_rate is None else round(float(hybrid_rate), 6),
            "price_fire_rate": (
                None if hybrid_price_rate is None else round(float(hybrid_price_rate), 6)
            ),
            "target_reached": bool(
                hybrid_rate is not None
                and abs(float(hybrid_rate) - hybrid_signal_target) <= live.tolerance
            ),
        }
        policy_families[family] = {
            "delta": shifts[family],
            "fire_rate": None if price_rate is None else round(float(price_rate), 6),
            "target_reached": (
                False
                if not need_price or price_rate is None
                else bool(abs(float(price_rate) - float(price_target)) <= live.tolerance)
            ),
            "artifact_dir": artifact_dirs[family].name if family in artifact_dirs else None,
        }
        signal_families[family] = {
            "threshold": thresholds[family],
            "fire_rate": None if signal_rate is None else round(float(signal_rate), 6),
            "target_reached": (
                False
                if not need_signal or signal_rate is None
                else bool(abs(float(signal_rate) - float(signal_target)) <= live.tolerance)
            ),
        }
    action_price_rate = verified_action["price_fire_rate"]
    action_signal_rate = verified_action["signal_fire_rate"]
    policy_families["action"] = {
        "cost": action_cost,
        "fire_rate": None if action_price_rate is None else round(float(action_price_rate), 6),
        "target_reached": (
            False
            if not need_price or action_price_rate is None
            else bool(abs(float(action_price_rate) - float(price_target)) <= live.tolerance)
        ),
        "artifact_dir": artifact_dirs["action"].name if "action" in artifact_dirs else None,
    }
    signal_families["action"] = {
        "threshold": action_threshold,
        "fire_rate": None if action_signal_rate is None else round(float(action_signal_rate), 6),
        "target_reached": (
            False
            if not need_signal or action_signal_rate is None
            else bool(abs(float(action_signal_rate) - float(signal_target)) <= live.tolerance)
        ),
        "artifact_dir": artifact_dirs["action"].name if "action" in artifact_dirs else None,
    }

    policy_payload = {
        "mode": "live",
        "target_source": target_source,
        "target_fire_rate": price_target,
        "reactive_fire_rate": None if b_rates is None else b_rates["price_fire_rate"],
        "shift": {family: shifts[family] for family in FAMILIES},
        "families": policy_families,
        "trace": [row for row in trace if row["channel"] == "price"],
        "window_days": window,
        "window_covers_train_days": covers_train,
        "tolerance": live.tolerance,
        "seed": cfg.seed,
        "artifacts_root": str(cfg.ml.artifacts_root),
    }
    signal_payload = {
        "mode": "live",
        "target_source": target_source,
        "target_fire_rate": signal_target,
        "reactive_fire_rate": None if b_rates is None else b_rates["signal_fire_rate"],
        "threshold": {family: thresholds[family] for family in FAMILIES},
        "families": signal_families,
        "hybrid_target_fire_rate": hybrid_signal_target,
        "hybrid_threshold": {family: hybrid_thresholds[family] for family in FAMILIES},
        "hybrid_families": hybrid_families,
        "trace": [row for row in trace if row["channel"] == "signal"],
        "hybrid_trace": [row for row in trace if row["channel"] == "hybrid_signal"],
        "window_days": window,
        "window_covers_train_days": covers_train,
        "tolerance": live.tolerance,
        "seed": cfg.seed,
        "horizon_min": cfg.policy.signal.horizon_min,
        "mult": cfg.policy.signal.mult,
        "artifacts_root": str(cfg.ml.planning.artifacts_root),
    }
    return policy_payload, signal_payload


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Аргументы CLI: конфиг, БД эпохи, корень артефактов и режим ``--signal``."""

    parser = argparse.ArgumentParser(
        prog="simulator.policy_calibration",
        description=(
            "Калибровка честности политики: δ-сдвиги цены (по умолчанию) или порог"
            " сигнала водителям (--signal) на val-днях эпохи → artifacts/*.json +"
            " config.yaml (m6-worlds, policy-driver-signal)."
        ),
    )
    parser.add_argument("--config", default="config.yaml", help="путь к конфигу YAML")
    parser.add_argument("--db", default=None, help="БД эпохи (по умолчанию ml.db из конфига)")
    parser.add_argument(
        "--artifacts-root",
        default=None,
        help=(
            "корень каталогов артефактов моделей и json-результата (по умолчанию"
            " ml.artifacts_root конфига, в дефолте — artifacts)"
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="живая калибровка δ цены и порога сигнала по фактической доле срабатываний",
    )
    parser.add_argument(
        "--signal",
        action="store_true",
        help="калибровать порог сигнала водителям (policy.signal.threshold) по сетям планирования",
    )
    parser.add_argument(
        "--planning-artifacts-root",
        default=None,
        help=(
            "корень каталогов артефактов планирования (по умолчанию"
            " ml.planning.artifacts_root конфига); только с --signal"
        ),
    )
    args = parser.parse_args(argv)
    if args.live and args.signal:
        parser.error("--live несовместим с --signal: живая калибровка покрывает оба канала")
    if args.planning_artifacts_root is not None and not args.signal:
        parser.error("--planning-artifacts-root имеет смысл только с --signal")
    return args


def _signal_main(args: argparse.Namespace) -> int:
    """Режим ``--signal``: порог обоих семейств → json → точечная правка конфига.

    Guard'ы (нет каталога семейства, расходящиеся снимки, пустая val-роль,
    горизонт вне снимка, нет строки ``threshold:`` в конфиге) — до всякой
    записи: stderr и exit 2, json не создан, конфиг не изменён. Повторный
    запуск детерминирован.
    """

    try:
        cfg = load_config(args.config)
        payload = _signal_payload(
            cfg,
            db_path=cfg.ml.db if args.db is None else args.db,
            planning_artifacts_root=Path(
                cfg.ml.planning.artifacts_root
                if args.planning_artifacts_root is None
                else args.planning_artifacts_root
            ),
        )
        # Preflight правки конфига до всякой записи: нет строки — ошибка без json.
        config_path = Path(args.config)
        source = config_path.read_text(encoding="utf-8")
        new_text = _replace_threshold_line(source, payload["threshold"])
        new_text = _replace_hybrid_threshold_line(new_text, payload["hybrid_threshold"])
        json_path = _write_signal_json(payload, _resolve_root(cfg, args.artifacts_root))
        config_path.write_text(new_text, encoding="utf-8")
    except (FileNotFoundError, ValueError) as exc:
        print(f"калибровка сигнала прервана: {exc}", file=sys.stderr)
        return 2
    for family in FAMILIES:
        entry = payload["families"][family]
        print(
            f"signal-calibration: family={family} threshold={entry['threshold']:.3f}"
            f" fire_rate={entry['fire_rate']:.3f}"
            f" target={payload['target_fire_rate']:.3f}"
            f" reached={'yes' if entry['target_reached'] else 'no'}"
            f" artifact={entry['artifact_dir']}"
        )
    print(f"signal-calibration: json={json_path} config={args.config}")
    return 0


def _live_main(args: argparse.Namespace) -> int:
    """Режим ``--live``: живой подбор δ и порога → json → точечная правка конфига.

    Guard артефактов и preflight строк YAML — до первого прогона и до записи.
    Цель недостижима в допуске — exit 0, в json признак недостижения.
    """

    try:
        cfg = load_config(args.config)
        config_path = Path(args.config)
        text = config_path.read_text(encoding="utf-8")
        channel = cfg.policy.channel
        if channel in ("price", "both"):
            text = _replace_shift_line(text, cfg.policy.shift)
        if channel in ("heatmap", "both"):
            text = _replace_threshold_line(text, cfg.policy.signal.threshold)
        text = _replace_hybrid_threshold_line(text, cfg.policy.hybrid.threshold)
        text = _replace_action_lines(
            text, cfg.policy.action.cost, cfg.policy.action.signal_threshold
        )
        policy_payload, signal_payload = calibrate_live(cfg)
        if channel in ("price", "both"):
            text = _replace_shift_line(
                config_path.read_text(encoding="utf-8"), policy_payload["shift"]
            )
        else:
            text = config_path.read_text(encoding="utf-8")
        if channel in ("heatmap", "both"):
            text = _replace_threshold_line(text, signal_payload["threshold"])
        text = _replace_hybrid_threshold_line(text, signal_payload["hybrid_threshold"])
        action_entry = policy_payload["families"]["action"]
        signal_entry = signal_payload["families"]["action"]
        text = _replace_action_lines(text, action_entry["cost"], signal_entry["threshold"])
        root = _resolve_root(cfg, args.artifacts_root)
        json_path = _write_json(policy_payload, root)
        signal_json = _write_signal_json(signal_payload, root)
        config_path.write_text(text, encoding="utf-8")
    except (FileNotFoundError, ValueError) as exc:
        print(f"живая калибровка прервана: {exc}", file=sys.stderr)
        return 2
    for family in FAMILIES:
        price_entry = policy_payload["families"][family]
        signal_entry = signal_payload["families"][family]
        hybrid_entry = signal_payload["hybrid_families"][family]
        print(
            f"live-calibration: family={family} delta={price_entry['delta']:.3f}"
            f" price_rate={price_entry['fire_rate']}"
            f" threshold={signal_entry['threshold']:.3f}"
            f" signal_rate={signal_entry['fire_rate']}"
            f" hybrid_threshold={hybrid_entry['threshold']:.3f}"
            f" hybrid_signal_rate={hybrid_entry['fire_rate']}"
            f" price_reached={'yes' if price_entry['target_reached'] else 'no'}"
            f" signal_reached={'yes' if signal_entry['target_reached'] else 'no'}"
            f" hybrid_reached={'yes' if hybrid_entry['target_reached'] else 'no'}"
        )
    print(f"live-calibration: json={json_path} signal_json={signal_json} config={args.config}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI: подбор δ → json → правка конфига → печать.

    ``--live`` — живая калибровка обоих каналов (change ``policy-live-calibration``).
    ``--signal`` переключает на калибровку порога сигнала водителям (change
    ``policy-driver-signal``). Guard'ы (нет каталога семейства, расходящиеся
    снимки, пустая val-роль, нет строки ``shift:``/``threshold:`` в конфиге) —
    до всякой записи: stderr и exit 2, json не создан, конфиг не изменён.
    Повторный запуск детерминирован.
    """

    args = _parse_args(argv)
    if args.live:
        return _live_main(args)
    if args.signal:
        return _signal_main(args)
    try:
        cfg = load_config(args.config)
        root = _resolve_root(cfg, args.artifacts_root)
        payload = _calibrate_payload(
            cfg,
            db_path=cfg.ml.db if args.db is None else args.db,
            artifacts_root=root,
        )
        # Preflight правки конфига до всякой записи: нет строки — ошибка без json.
        config_path = Path(args.config)
        new_text = _replace_shift_line(config_path.read_text(encoding="utf-8"), payload["shift"])
        json_path = _write_json(payload, root)
        config_path.write_text(new_text, encoding="utf-8")
    except (FileNotFoundError, ValueError) as exc:
        print(f"калибровка прервана: {exc}", file=sys.stderr)
        return 2
    for family in FAMILIES:
        entry = payload["families"][family]
        print(
            f"calibration: family={family} delta={entry['delta']}"
            f" fire_rate={entry['fire_rate_before']:.3f}->{entry['fire_rate_after']:.3f}"
            f" target={payload['target_fire_rate']:.3f}"
            f" reached={'yes' if entry['target_reached'] else 'no'}"
            f" artifact={entry['artifact_dir']}"
        )
    print(f"calibration: json={json_path} config={args.config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
