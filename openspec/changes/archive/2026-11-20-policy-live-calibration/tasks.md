# Tasks: policy-live-calibration

Требования — `specs/`, решения — `design.md`.

## 1. Конфиг и граница активации

- [x] 1.1 `common/config.py`: `LiveCalibrationCfg` (`target: "reactive" | float`, `tolerance`, `max_iter`, `max_rounds`, `window_days`) в `PolicyCfg.live_calibration` с дефолтами и валидацией; `window_days` проверяется против `ml.train_days` на уровне `AppConfig`. Подсекция с дефолтами добавлена в `config.yaml` и `config.final.yaml`, в финальном — `window_days: 7` (design, решение 7).
  Verify: `tests/test_config.py` — дефолты, числовая цель, отказ для `target: oracle`, `target: 1.5`, `window_days: 0` и `window_days ≥ train_days` с путём до ключа; оба конфига грузятся.
- [x] 1.2 `simulator/policy.py`: необязательный параметр `activation` у `PolicyContour`, `ReactiveContour`, `ReactiveSignalContour`, `PlanningSignalContour`; `None` — прежняя граница `train_days + 1`.
  Verify: `tests/test_sim_policy.py` — новый сценарий «Явная граница активации» (активен с дня 29, бакет дня 28 инертен, `fire_slots` считается с границы); прежние сценарии зелёные.
- [x] 1.3 `simulator/branches.py`: фабрики контуров принимают необязательный `activation` и передают его в оба контура; `generate_branch` его не передаёт.
  Verify: `tests/test_sim_branches.py`, `tests/test_sim_worlds.py` зелёные без правок ожиданий (ветки побитово прежние).

## 2. Калибровочный прогон без диска

- [x] 2.1 `simulator/writers.py`: `NullTripWriter` — писатель с интерфейсом `TripWriter`, который ничего не сохраняет.
  Verify: юнит-тест — `Engine.run` на 1 сутках с `NullTripWriter` даёт ту же `Summary`, что с SQLite-писателем.
- [x] 2.2 `simulator/branches.py`: выделить общую часть `generate_branch` (контуры → движок → bind → run с наблюдателями); добавить `run_branch_live(name, cfg, *, days, activation) -> dict` с долями срабатываний цены и сигнала, без тени и без файлов.
  Verify: тест — на коротком мире доля `run_branch_live("b-reactive", …)` равна `price_fire_rate` из `meta.json` ветки, сгенерированной `generate_branch` с той же границей; в `tmp_path` не появилось файлов.
- [x] 2.3 Замерить wall одного калибровочного прогона финального мира (30 суток, контур `c-mlp`, окно 7 суток) и записать число в design.md (раздел Risks).
  Verify: число в design.md; оценка полного времени калибровки пересчитана.

## 3. Живая калибровка

- [x] 3.1 `simulator/policy_calibration.py`: поиск ручки `fit_live(evaluate, lo, hi, start, target, tolerance, max_iter, increasing)` — regula falsi (Иллинойс) с шагом дихотомии при слабом сужении, возврат лучшей точки и трассы.
  Verify: юнит-тесты на синтетических `evaluate`: монотонная гладкая (сходится за ≤ 5 вызовов), ступенчатая (лучшая точка + признак недостижения), убывающая по ручке (порог); детерминизм.
- [x] 3.2 Оркестрация `calibrate_live(cfg)`: окно `[train_days − W + 1, train_days]`; цель — прогон `b-reactive` или число; раунды «сигнал → цена» по `policy.channel` с проверочным прогоном; guard артефактов M3 и планирования до первого прогона.
  Verify: `tests/test_sim_policy_calibration.py` — короткий мир со стаб-прогнозистом: числовая цель достигается в допуске; `target: reactive` пишет доли B как цели; канал `price` не трогает порог сигнала; отсутствие артефактов планирования → `FileNotFoundError` до прогона.
- [x] 3.3 CLI `--live`: запись `policy-calibration.json` и `signal-calibration.json` с `mode: "live"`, целями, долями, трассой, окном и признаком «окно захватывает обучающие дни»; точечное обновление `policy.shift` и `policy.signal.threshold` в файле `--config`. Без `--live` — прежний офлайн-режим, `mode: "offline"`.
  Verify: тест CLI — exit 0, поля json, конфиг обновлён, остальное содержимое YAML побайтово прежнее; повторный запуск даёт идентичные json; без артефактов — exit 2, файлы не созданы.

## 4. Конвейер и финальный мир

- [x] 4.1 `Makefile`, цель `world`: два шага офлайн-калибровки заменены одним `python -m simulator.policy_calibration --config $(CONFIG) --live`; комментарий цели обновлён.
  Verify: `tests/test_world_pipeline.py::test_make_world_small_end_to_end` — оба json с `mode: "live"`; `test_make_world_stops_on_first_error` зелёный.
- [x] 4.2 Живая калибровка финального мира: `.venv/bin/python -m simulator.policy_calibration --config config.final.yaml --live`.
  Verify: `artifacts/final/policy-calibration.json` и `signal-calibration.json` с `mode: "live"`; для обоих семейств и обоих каналов `target_reached: true` или зафиксированная причина недостижения; `config.final.yaml` содержит новые `shift` и `threshold`.
- [x] 4.3 Перегенерация C и D: удалить `data/final/worlds/{c-mlp,d-lstm}.*`, выполнить `.venv/bin/python -m simulator.branches --config config.final.yaml --branch c-mlp` и `--branch d-lstm` (A и B не трогать).
  Verify: новые `c-mlp.meta.json` и `d-lstm.meta.json`; тестовые `price_fire_rate` и `signal_fire_rate` выписаны рядом с долями B (9.4 %); `/api/ml/compare` отдаёт все четыре ветки.

## 5. Отчёт и презентация

- [x] 5.1 `docs/report.md`: обновить раздел 3.4 (живая калибровка вместо офлайн, таблица δ и порогов с долями на окне), таблицу 4.3 и её разбор, выводы в разделе 5. Отдельно показать доли срабатываний на калибровочном окне и на тест-неделе. Выводы переписать под фактический результат, в том числе если сети при равном бюджете проигрывают B сильнее. Ограничение «бюджеты разные» убрать или заменить фактическим расхождением на тест-неделе.
  Verify: каждое число таблицы 4.3 сверено с `/api/ml/compare` и `meta.json` веток (скрипт или ручная сверка, расхождений 0); в тексте нет старых чисел C/D (`824`, `753`, `3.8 %`, `2.3 %`, `−0.344`, `−0.312`, если они изменились).
- [x] 5.2 `presentation.html`: обновить таблицу исходов веток, столбцы «спасено» и «срезано» (`renderBars` с массивами `savedBars` и `detBars`), ключевые числа слайдов выводов и формулировку о бюджете вмешательства.
  Verify: страница открывается в браузере без ошибок в консоли; числа совпадают с обновлённой таблицей 4.3 отчёта; `grep` по старым числам C/D пуст.

## 6. Проверка

- [x] 6.1 `make lint` и `make test`.
  Verify: обе команды завершаются с exit 0.
