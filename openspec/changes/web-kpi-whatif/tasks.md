# Tasks: web-kpi-whatif

Решения — design.md. Проверки — `.venv/bin/python -m pytest` и ruff из `.venv`.
Изменение независимо от ветки `e-action`/`ml.action`/`action-eval`.

## 1. Вкладка «Сравнение»: вред во времени

- [x] 1.1 `app/compare.py`: добавить `unserved_series` (накопленные `unfulfilled + cancelled` по часам, последняя точка = `unserved`) и `avg_wait_series` (среднее ожидание подачи завершённых по часам, `null` без завершённых) в `branch_outcomes` и `build_compare`, включая пустые/отсутствующие ветки.
  Verify: `tests/test_web_compare.py` — ручной расчёт рядов, заказы вне окна, пустая/отсутствующая БД, ключи ответа `/api/ml/compare`.
- [x] 1.2 `app/static/index.html`, `app.js`, `charts.js`, `style.css`: панели `compare-unserved-panel` и `compare-wait-panel` рядом с выручкой в `compare-kpi-grid`; отрисовка рядов через `LabCharts.drawTimeSeries` теми же цветами веток; нулевой ряд не ломает график; подпись итогов необслуженных.
  Verify: `tests/test_web_compare.py::test_static_compare_tab` и проверка синтаксиса JS (`node --check`).

## 2. Вкладка «Лаборатория»: планирование 60/120 мин

- [x] 2.1 `app/planning_eval.py` и `GET /api/ml/planning` в `app/server.py`: таблица `evaluate_planning` (AP, ROC-AUC, harm_top15 по моделям и горизонтам `ml.planning.horizons_min`) + `val`/`test`-метрики и метаданные свежайших артефактов `mlp`/`lstm` из `ml.planning.artifacts_root`; отсутствие данных — 200 с `evaluation_error`; кэш по сигнатурам БД и файлов артефактов.
  Verify: `tests/test_web_server.py` — пустые данные, строки plan-eval + артефакты + кэш.
- [x] 2.2 `app/static/index.html`, `app.js`, `style.css`: секция `planning-panel` с таблицей `planning-table`, чипами артефактов `planning-artifacts` и подсказкой `planning-note`; ленивая загрузка вместе с `/api/ml/*`; подсветка лучших метрик по горизонту.
  Verify: `tests/test_web_server.py::test_static_planning_and_whatif_ui`, проверка синтаксиса JS.

## 3. Вкладка «Город»: what-if / шок-тест

- [x] 3.1 `simulator/engine.py`: опциональный шов `demand_mult_fn` (по умолчанию `None` сохраняет прежнее поведение); `app/whatif.py`: `WhatIfParams`, артефакт-независимый `WhatIfPolicyContour` (`none`/`reactive`/`stair` по давлению последнего бакета), однодневный прогон в памяти с дождём, шоком зоны, выручкой и средним ожиданием подачи; `POST /api/whatif` в `app/server.py` с валидацией 422.
  Verify: `tests/test_web_server.py::test_api_whatif_run_and_validation` (базовый прогон, дождь+шок, режимы политики, ошибки 422).
- [x] 3.2 `app/static/index.html`, `app/static/whatif.js`, `style.css`: сворачиваемая панель `whatif` на карте — дождь, зона и множитель шока, режим и порог политики, кнопка запуска; статус/ошибки, KPI `whatif-kpis`, таблица зон `whatif-zones` с подсветкой зоны шока.
  Verify: `tests/test_web_server.py::test_static_planning_and_whatif_ui`, `node --check app/static/whatif.js`.

## 4. Финальные проверки

- [x] 4.1 `openspec validate web-kpi-whatif --strict` — exit 0.
- [x] 4.2 `make lint` (`.venv/bin/ruff check .` и `.venv/bin/ruff format --check .`) — exit 0.
- [x] 4.3 `.venv/bin/python -m pytest` — все тесты зелёные (включая `test_web_compare.py`, `test_web_server.py`).
