"""Данные секции планирования вкладки «Лаборатория» (change ``web-kpi-whatif``).

REST-эндпойнт ``GET /api/ml/planning`` объединяет два источника:

- таблицу оценки ``plan-eval`` — :func:`ml.planning.evaluate_planning` по БД
  эпохи ``cfg.ml.db`` и свежайшим артефактам семейств ``mlp``/``lstm`` из
  ``ml.planning.artifacts_root`` (строки «модель × горизонт»: AP, ROC-AUC,
  доля вреда в топ-15 %);
- метаданные и val/test-метрики свежайших артефактов
  ``artifacts/planning/{семейство}-v1-*`` из ``metrics.json`` (``arch``,
  ``horizons_min``, ``window_min``, ``best_epoch``, ``val``, ``test``).

Модуль только читает файлы и БД (``mode=ro``/``SqliteRowSource``) и не
изменяет мир. Отсутствие БД, артефактов или ошибка оценки не поднимаются
наружу: ``rows``/``artifacts`` пустеют, причина попадает в
``evaluation_error`` — сценарий устойчивости к отсутствию ML-данных.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

from common.config import AppConfig
from ml.dataset import SqliteRowSource, world_start
from ml.planning import evaluate_planning

PLANNING_FAMILIES = ("mlp", "lstm")
"""Семейства сетей планирования в таблице plan-eval и артефактах."""

_METRIC_KEYS = ("ap", "roc_auc", "harm_top15")
"""Метрики одного горизонта в ``metrics.json`` артефакта и строках plan-eval."""


def _stat_key(path: Path) -> tuple[str, int | None, int | None]:
    """Сигнатура файла для кэша: путь, ``st_mtime_ns`` и размер (нет файла — None)."""

    try:
        stat = path.stat()
    except OSError:
        return (str(path), None, None)
    return (str(path), stat.st_mtime_ns, stat.st_size)


def planning_signature(cfg: AppConfig) -> tuple:
    """Ключ кэша ответа планирования: БД эпохи и файлы свежайших артефактов.

    В сигнатуру входят ``metrics.json`` и ``weights.pt`` свежайшего каталога
    каждого семейства: появление/обновление артефакта или БД меняет ключ и
    запускает пересчёт. Каталоги без файлов дают ``None``-сигнатуры.
    """

    root = Path(cfg.ml.planning.artifacts_root)
    entries: list[tuple | None] = []
    for family in PLANNING_FAMILIES:
        dirs = (
            sorted(path for path in root.glob(f"{family}-v1-*") if path.is_dir())
            if root.is_dir()
            else []
        )
        latest = dirs[-1] if dirs else None
        if latest is None:
            entries.append(None)
            continue
        entries.append(
            (
                _stat_key(latest / "metrics.json"),
                _stat_key(latest / "weights.pt"),
            )
        )
    return (_stat_key(Path(cfg.ml.db)), tuple(entries))


def _metric_block(raw: object) -> dict[str, dict[str, float | None]]:
    """Валидный срез ``val``/``test`` из ``metrics.json``: горизонт → три метрики."""

    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict[str, float | None]] = {}
    for horizon, values in raw.items():
        if not isinstance(values, dict):
            continue
        result[str(horizon)] = {
            key: float(values[key]) if isinstance(values.get(key), (int, float)) else None
            for key in _METRIC_KEYS
        }
    return result


def read_planning_artifacts(root: str | Path) -> list[dict]:
    """Метаданные свежайших артефактов ``mlp``/``lstm`` из ``artifacts/planning``.

    Читается только ``metrics.json`` каталога ``{family}-v1-*`` с лексическим
    максимумом имени (то же правило свежести, что у ``latest_planning_artifact_dir``).
    Нет каталога/файла или он не JSON — семейство пропускается без ошибки.
    """

    base = Path(root)
    if not base.is_dir():
        return []
    artifacts: list[dict] = []
    for family in PLANNING_FAMILIES:
        dirs = sorted(path for path in base.glob(f"{family}-v1-*") if path.is_dir())
        if not dirs:
            continue
        latest = dirs[-1]
        try:
            payload = json.loads((latest / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        horizons = payload.get("horizons_min")
        artifacts.append(
            {
                "family": family,
                "model_version": str(payload.get("model_version", latest.name)),
                "arch": payload.get("arch", family),
                "horizons_min": list(horizons) if isinstance(horizons, list) else None,
                "window_min": payload.get("window_min"),
                "best_epoch": payload.get("best_epoch"),
                "val": _metric_block(payload.get("val")),
                "test": _metric_block(payload.get("test")),
            }
        )
    return artifacts


def build_planning(cfg: AppConfig) -> dict[str, Any]:
    """Собрать ответ ``GET /api/ml/planning``: таблица plan-eval + артефакты.

    ``rows`` — строки :func:`ml.planning.evaluate_planning` (модели
    «календарь»/«персистентность»/``mlp``/``lstm`` × горизонты конфига с AP,
    ROC-AUC и долей вреда топ-15 %). Если БД эпохи отсутствует или оценка
    невозможна (нет артефакта/данных/весов), ``rows`` пуст, а причина
    возвращается в ``evaluation_error`` — код ответа остаётся 200. Артефакты
    читаются независимо от успеха оценки: их ``metrics.json`` доступен и без
    тяжёлого инференса.
    """

    root = Path(cfg.ml.planning.artifacts_root)
    artifacts = read_planning_artifacts(root)
    rows: list[dict[str, Any]] = []
    evaluation_error: str | None = None
    db_path = cfg.ml.db
    if not Path(db_path).is_file():
        evaluation_error = f"БД эпохи не найдена: {db_path}"
    else:
        try:
            rows = evaluate_planning(
                SqliteRowSource(db_path),
                cfg.ml,
                zones=[zone.id for zone in cfg.city.zones],
                start=world_start(cfg),
                artifacts_root=root,
            )
        except (
            FileNotFoundError,
            ValueError,
            TypeError,
            sqlite3.Error,
            OSError,
            RuntimeError,
            KeyError,
        ) as exc:
            evaluation_error = str(exc)
    return {
        "horizons_min": list(cfg.ml.planning.horizons_min),
        "window_min": cfg.ml.planning.window_min,
        "rows": rows,
        "artifacts": artifacts,
        "evaluation_error": evaluation_error,
    }
