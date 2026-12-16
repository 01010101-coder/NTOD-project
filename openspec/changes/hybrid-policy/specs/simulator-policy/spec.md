## ADDED Requirements

### Requirement: Гибридные контуры политики

Система SHALL предоставлять `simulator.policy.hybrid_contours(cfg, *, family, activation=None, artifacts_root=None)`, возвращающую пару контуров `(ReactiveContour, PlanningSignalContour)` для гибридной политики семейства `family` (`mlp`/`lstm`):

- **цена пассажиру** — реактивное правило ветки B: `policy.reactive_mult`, если последний закрытый бакет зоны дефицитен по правилу контракта, иначе `1.0`; без прогноза и упреждения;
- **сигнал водителям/резерву** — порог по вероятности вреда сети планирования семейства на горизонте `policy.signal.horizon_min` (60 минут): `policy.signal.mult`, если вероятность по последнему закрытому бакету не ниже `policy.hybrid.threshold[family]`, иначе `1.0`; неполное окно (прогрев) даёт `1.0`.

Каждый контур SHALL иметь собственный `LiveRowSource` и собственный кэш решения на бакет; оба SHALL получать одну явную границу активации `activation` (по умолчанию — день `ml.train_days + 1`) и диагностику срабатываний. Отсутствие порога семейства в `policy.hybrid.threshold` SHALL давать `ValueError` при построении; отсутствие каталога артефакта планирования семейства — `FileNotFoundError` до старта прогона. Гибридная политика SHALL NOT использовать `ml.action` и артефакты/ветку E.

#### Scenario: Реактивная цена и проактивный сигнал на одном мире

- **WHEN** гибрид собран для семейства `lstm` при `reactive_mult=1.30`, `policy.signal.mult=1.25`, `policy.hybrid.threshold={"mlp": 0.75, "lstm": 0.60}`, а стаб-прогнозист планирования возвращает 0.70 для зоны 0 и 0.30 для зоны 1; последний закрытый бакет зоны 0 дефицитен, зоны 1 — нет
- **THEN** цена зоны 0 равна `1.30`, зоны 1 — `1.0`; сигнал зоны 0 равен `1.25`, зоны 1 — `1.0` (порог гибрида 0.60, а не `policy.signal.threshold`); для семейства `mlp` прогноз 0.70 ниже порога 0.75 — сигнал `1.0`

#### Scenario: Нет порога или артефакта

- **WHEN** у семейства нет порога в `policy.hybrid.threshold` или отсутствует каталог артефактов планирования `{family}-v1-*`
- **THEN** построение гибридных контуров завершается ошибкой (`ValueError` / `FileNotFoundError`) до прогона

#### Scenario: Явная граница активации

- **WHEN** гибрид построен с `activation` = первый бакет дня 29 при `ml.train_days: 30`
- **THEN** до этой границы оба контура возвращают тариф мира без роста кэша и счётчиков; с границы действуют их правила

### Requirement: Калибровка порога гибридного сигнала

CLI `python -m simulator.policy_calibration` SHALL поддерживать порог гибридной сигнальной ветки `policy.hybrid.threshold`:

- офлайн `--signal` SHALL включать в `signal-calibration.json` поле `hybrid_threshold` с теми же подобранными порогами семейств (расчёт по вероятностям планирования на val-днях не зависит от замкнутого контура) и точечно обновлять в YAML как `policy.signal.threshold`, так и `policy.hybrid.threshold`;
- живой `--live` SHALL для каждого семейства `mlp`/`lstm` подбирать `policy.hybrid.threshold[family]` поиском `fit_live` в `[0, 1]` (доля сигнала невозрастает по порогу) прогонами гибридной ветки семейства с `max_iter`, `tolerance` и раундами `policy.live_calibration`; цель `hybrid_target_fire_rate` — `live.target`, если задано число, иначе живая доля сигнала реактивной ветки B на том же окне (в канале `price` — по зонду ветки B в канале `heatmap`);
- живой `--live` SHALL записывать в `signal-calibration.json` поля `hybrid_target_fire_rate`, `hybrid_threshold`, `hybrid_families` (порог, доля, цена, признак достижения по семейству) и `hybrid_trace` (раунд, семейство, значение, доля); проверочный прогон гибридных веток участвует в условии завершения раунда;
- `policy.hybrid.threshold` SHALL точечно обновляться в конфиге; при отсутствии строки `threshold:` подсекции `policy.hybrid` режим завершается с exit 2 до записи JSON/конфига;
- артефакты планирования обоих семейств SHALL проверяться guard'ом до первого прогона; отсутствие каталога — `FileNotFoundError` (CLI exit 2), JSON/конфиг не создаются/не меняются;
- отсутствие или наличие `ml.action`/артефактов E SHALL NOT влиять на калибровку гибридных порогов.

#### Scenario: Офлайн-сигнал обновляет оба порога

- **WHEN** выполнен `python -m simulator.policy_calibration --signal` на мини-артефактах планирования
- **THEN** `signal-calibration.json` содержит `threshold` и `hybrid_threshold`, конфиг после точечной правки загружается с одинаковыми значениями в `policy.signal.threshold` и `policy.hybrid.threshold`

#### Scenario: Живая цель выводит гибридный порог

- **WHEN** выполнена живая калибровка на коротком мире со стаб-прогнозистом и числовой целью 0.20
- **THEN** для каждого семейства доля сигнала гибридной ветки в проверочном прогоне лежит в `0.20 ± tolerance`, а `signal-calibration.json` содержит `hybrid_threshold`, `hybrid_families` и `hybrid_trace` не длиннее `max_iter` на семейство

#### Scenario: Цель reactive в канале price

- **WHEN** живая калибровка запущена с `target: reactive` и `policy.channel: price`
- **THEN** `signal_payload.target_fire_rate` равен `null`, а `hybrid_target_fire_rate` равен живой доле сигнала ветки B в канале `heatmap`; гибридные пороги подобраны к этой цели

#### Scenario: Повтор и guard

- **WHEN** живая калибровка запущена дважды на одних конфиге и артефактах или у семейства планирования удалён каталог артефактов
- **THEN** в первом случае оба JSON совпадают и конфиг получает одинаковые пороги; во втором — exit 2 до первого прогона, JSON не созданы и конфиг не изменён
