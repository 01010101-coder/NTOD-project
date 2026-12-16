"""Общие хуки pytest: порядок запуска под параллельный прогон (pytest-xdist).

Самые долгие тесты (сквозной `make world` — десяток процессов с импортом
torch) ставятся в начало очереди: при сборке по алфавиту они стартовали
последними и в одиночку тянули хвост прогона, пока остальные воркеры простаивали.
"""

import pytest

SLOW_FIRST = ("tests/test_world_pipeline.py",)
"""Префиксы nodeid тестов, запускаемых первыми (порядок внутри сохраняется)."""


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Переставить долгие тесты в начало, остальной порядок не трогать."""

    items.sort(key=lambda item: not item.nodeid.startswith(SLOW_FIRST))
