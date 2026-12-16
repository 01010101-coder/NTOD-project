## 1. Конфигурация и политика

- [x] 1.1 Добавить `HybridCfg` (`threshold` по семействам, дефолт `{mlp: 0.5, lstm: 0.5}`, валидация `[0, 1]`) в `common/config.py` (`PolicyCfg.hybrid`) и подсекцию `policy.hybrid` в `config.yaml`/`config.final.yaml`. Проверка: `tests/test_config.py` — дефолты, частичная подсекция, ошибки пути, эталонный/финальный YAML.
- [x] 1.2 Добавить `hybrid_contours(cfg, family=..., activation=..., artifacts_root=...)` в `simulator/policy.py`: реактивный ценовой контур + `PlanningSignalContour` с порогом `policy.hybrid.threshold` и горизонтом/множителем `policy.signal`; каждый контур со своим `LiveRowSource`, guard отсутствия порога/артефакта. Проверка: `tests/test_sim_policy.py` — оба рычага, порог гибрида, явная активация, ошибки.

## 2. Ветки и калибровка

- [x] 2.1 Зарегистрировать `f-hybrid-mlp` и `g-hybrid-lstm` в `simulator/branches.py` (фабрика `_hybrid_contours_factory`, метка, `channel_override="both"`, `PLANNING_ARTIFACTS_ROOT`, guard артефакта планирования, метаданные ветки). Проверка: `tests/test_sim_branches.py` — оба рычага срабатывают при `policy.channel: price`, guard до записи строк/меты; `tests/test_sim_worlds.py` — 7 веток в короткой сетке, прогрев всех пар, метки реестра.
- [x] 2.2 Поддержать гибридный порог в `simulator/policy_calibration.py`: `hybrid_threshold` и обновление `policy.hybrid.threshold` в офлайн `--signal`; поиск порогов гибрида, `hybrid_target_fire_rate`/`hybrid_families`/`hybrid_trace`, guard планирования и зонд B в `heatmap` для канала `price` в `--live`; точечная правка YAML по подсекциям. Проверка: `tests/test_sim_policy_calibration.py` — новые тесты правки/калибровки, детерминизм, старые проверки проходят.

## 3. Интерфейс и тесты

- [x] 3.1 Добавить F/G в статику (`app/static/app.js`, `hud.js`, подпись точности в `index.html`): буквы, цвета, подсказки, прогревочные заметки. Проверка: поиск обозначений F/G в статике; `tests/test_web_compare.py`, `tests/test_web_server.py` подтверждают порядок и состав миров.
- [x] 3.2 Обновить тестовые фикстуры и конвейер под гибридные ветки (мини-артефакты планирования, конфиг малого мира, состав веток). Проверка: `tests/test_world_pipeline.py` согласован по конфигу и веткам.

## 4. Проверки

- [x] 4.1 Выполнить `make lint` (ruff check и ruff format --check). Проверка: exit 0.
- [x] 4.2 Выполнить `make test` (pytest). Проверка: все актуальные тесты проходят; при необходимости целевые прогоны `-n0` для затронутых модулей.
