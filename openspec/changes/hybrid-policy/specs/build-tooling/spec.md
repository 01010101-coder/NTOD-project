## ADDED Requirements

### Requirement: Гибридные ветки в конвейере мира

Цель `make world` SHALL через штатную живую калибровку `--live` обновлять `policy.hybrid.threshold` вместе с `policy.shift` и `policy.signal.threshold`, а генерация сетки `--all` SHALL создавать БД гибридных веток `f-hybrid-mlp` и `g-hybrid-lstm` (с метаданными и тень-прогнозами) наряду с остальными ветками реестра. Конвейер SHALL NOT требовать данных или артефактов сети действия для гибридных веток и калибровки их порогов.

#### Scenario: Малый мир конвейера с гибридами

- **WHEN** `make world CONFIG=<малый временный конфиг>` выполняется с артефактами M3 и планирования обоих семейств
- **THEN** exit 0; `signal-calibration.json` содержит `mode: live` и `hybrid_threshold` для `mlp`/`lstm`; созданы БД и метаданные всех веток реестра, включая `f-hybrid-mlp` и `g-hybrid-lstm`; гибридные ветки не требуют файлов E
