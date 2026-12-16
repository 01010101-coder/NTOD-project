## MODIFIED Requirements

### Requirement: Конвейер мира make world

Makefile SHALL содержать цель `world` с параметром `CONFIG` (дефолт `config.final.yaml`). Цель SHALL выполнять по одному конфигу, строго по порядку:

1. эпоха `ml.db`;
2. обучение M3 `mlp` и `lstm`;
3. обучение сетей планирования `mlp` и `lstm`;
4. эпоха исследования `ml.action.db` (`python -m simulator.exploration`);
5. обучение сети действия (`python -m ml action-train`);
6. живая калибровка бюджета вмешательства (`python -m simulator.policy_calibration --live`): δ цены и порог сигнала `mlp`/`lstm`, ручка c и порог сигнала ветки `e-action`;
7. генерация сетки веток A/B/C/D/E в `policy.worlds_dir`;
8. `plan-eval`;
9. `action-eval`.

Цель SHALL останавливаться на первом шаге с ненулевым кодом выхода. Цель `serve` SHALL принимать тот же параметр `CONFIG` (дефолт `config.yaml`). Прежние цели (`sim`, `epoch`, `epoch-check`, `accept-m2`) SHALL работать как раньше на эталонном конфиге.

#### Scenario: Сквозной конвейер на малом мире

- **WHEN** `make world CONFIG=<временный конфиг>` выполняется на конфиге финального мира с уменьшенными `ml.train_days`, `ml.test_days` и `ml.max_epochs` и путями во временном каталоге
- **THEN** цель завершается с exit 0; созданы эпоха, эпоха исследования с перечнем эпизодов, каталоги артефактов M3, планирования и сети действия, оба json калибровок с `mode: "live"` и записью `action`, пять БД веток с `meta.json`, выведены таблицы `plan-eval` и `action-eval`

#### Scenario: Ошибка шага останавливает конвейер

- **WHEN** на шаге обучения отсутствует эпоха (например, путь `ml.db` недоступен для записи)
- **THEN** цель завершается с ненулевым кодом, последующие шаги не выполняются
