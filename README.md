# Прогноз дефицита такси и ценовые политики

Сквозной проект по курсу «Нейросетевые технологии обработки данных».

Проект моделирует такси в небольшом синтетическом городе. Нейросети (MLP и LSTM)
по истории города предсказывают спрос и дефицит машин по зонам на 15–30 минут
вперёд. Поверх прогноза работают ценовые политики, которые заранее поднимают
тариф там, где ожидается дефицит. Всё можно посмотреть в веб-интерфейсе: живая
карта города, лаборатория метрик моделей и сравнение «миров» с разными
политиками на одной и той же неделе.

## Из чего состоит

| Каталог | Что внутри |
|---|---|
| `simulator/` | Дискретно-событийный симулятор города: 6 зон, дороги, спрос по часам и архетипам зон, дождь, «пятничный вечер», водители, диспетчеризация, агрегация 5-минутных метрик. Плюс ценовые политики, ветки «миров» и калибровки. |
| `ml/` | Датасет со скользящим окном и защитой от утечек, модели MLP и LSTM (PyTorch) с общим туловищем, наивные бейзлайны, обучение, walk-forward инференс, метрики. |
| `storage/` | Схема SQLite, репозиторий, экспорт в CSV. |
| `common/` | Загрузка и валидация конфига (pydantic), логирование, работа со временем. |
| `app/` | Сервер на FastAPI с REST и WebSocket и фронтенд на чистом JS (`app/static/`): вкладки «Город», «Лаборатория» и «Сравнение». |
| `config.yaml` | Эталонный конфиг курса: город, спрос, водители, погода, тарифы, гиперпараметры ML, политики (дефолт `make sim`/`make epoch`). |
| `config.final.yaml` | Финальный мир проекта: включены шоки спроса, смены, отклик предложения, вызов подработчиков; эластичность 0.5, метка `harm`, канал `both`; пути — `data/final/`, `artifacts/final/`. Дефолт `make world` и `make serve`. |
| `scripts/` | Приёмка вехи M2 и контроль целостности эпохи данных. |
| `notebooks/` | Исследовательский ноутбук по применимости MLP. |
| `tests/` | Тесты pytest для всех модулей. |
| `docs/` | Спецификация проекта (PDF), планы вех M1–M6, отчёт о калибровке. |
| `openspec/` | Спецификации возможностей и архив изменений (процесс разработки по OpenSpec). |

### Как это работает

1. **Мир.** Симулятор шаг за шагом в сим-минутах генерирует заказы и поездки.
   Результат записывается в SQLite: таблица `trips` и 5-минутные агрегаты по зонам
   `zone_metrics_5min` (заказы, свободные водители, невыполненные заказы, ожидание и т. д.).
   При одинаковом seed прогон детерминирован.
2. **Дефицит.** 5-минутка зоны считается дефицитной, если
   `free_drivers / max(requests, 1) < 0.5` или `unfulfilled > 0`.
   Мир откалиброван так, что дефицитных интервалов 10–20 %.
3. **ML.** Эпоха данных длиной 37 дней: 30 дней обучения (из них 2 на валидацию)
   и 7 дней тестового продолжения. MLP и LSTM прогнозируют спрос (регрессия)
   и вероятность дефицита (классификация) на горизонтах 15 и 30 минут; сырая
   сигмоида калибруется на валидации (Platt scaling), чтобы число означало
   вероятность. Их сравнивают с двумя наивными прогнозами и сильным табличным
   бейзлайном — градиентным бустингом (`gbdt-v1`) по MAE/RMSE,
   precision/recall/F1 и калибровке.
4. **Политики.** На тестовой неделе один и тот же мир (тот же seed) прогоняется
   в шести ветках реестра:
   - `a-base` — без политики;
   - `b-reactive` — реактивная политика: тариф ×1.3, когда дефицит уже наступил;
   - `c-mlp` и `d-lstm` — ступенчатый тариф (×1.15 / ×1.3 / ×1.5) по прогнозу
     вероятности дефицита от MLP и LSTM соответственно; сдвиг порогов
     калибруется под бюджет реактивной ветки;
   - `f-hybrid-mlp` и `g-hybrid-lstm` — гибрид: реактивная цена плюс
     проактивный сигнал водителям по прогнозу планирования MLP/LSTM.

   Вкладка «Сравнение» показывает поездки, невыполненные заказы, ожидание
   и выручку по веткам.

## Требования

- Python 3.11+
- `make` (macOS и Linux; на Windows подойдёт WSL)
- около 2 ГБ места под виртуальное окружение (PyTorch)

## Установка

```bash
git clone https://github.com/01010101-coder/NTOD-project.git
cd NTOD-project
make install        # создаёт .venv и ставит проект с dev-зависимостями
```

Если в системе нет `python3.11`, создайте окружение вручную любым Python ≥ 3.11:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

### Windows без make

Makefile рассчитан на `.venv/bin`. На Windows (PowerShell) те же шаги выглядят так:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m simulator --days 30 --seed 42          # make sim
.venv\Scripts\python -m simulator --config config.final.yaml --days 37 --db data/final/m3_epoch.db  # make epoch
.venv\Scripts\python -m app --config config.final.yaml         # make serve
.venv\Scripts\python -m pytest                                 # make test
```

Остальные команды полного конвейера — те же, с `.venv\Scripts\python` вместо
`.venv/bin/python` и `--config config.final.yaml` (см. ниже). Офлайн-часть
(обучение сетей и walk-forward) на CPU занимает несколько минут; живая
калибровка в `make world` многократно перезапускает симулятор и заметно дольше.

Строгое воспроизведение окружения (точные версии всех зависимостей — в
`requirements.lock`): `pip install -r requirements.lock && pip install -e ".[dev]"`.

## Быстрый старт: только карта города

```bash
make serve          # финальный мир (config.final.yaml); эталонный — make serve CONFIG=config.yaml
```

Откройте <http://127.0.0.1:8000>. Сервер сам прогоняет 37 дней мира (30 истории
+ тест-неделя) в фоне, и на вкладке «Город» воспроизводится карта с машинами и
дефицитом по зонам. Вкладкам «Лаборатория» и «Сравнение» нужны данные полного
конвейера (см. ниже).

Флаги сервера: `--seed`, `--days`, `--host`, `--port`, `--config`.

## Полный конвейер

Данные (`data/`) и обученные модели (`artifacts/`) в репозиторий не входят:
они воспроизводятся командами ниже (seed 42, детерминированно). Финальный мир
проекта — `config.final.yaml` (его цифры — в `docs/report.md`); эталонный
`config.yaml` остаётся дефолтом отдельных команд (`make sim`, `make epoch`).

Одной командой:

```bash
make install
make world CONFIG=config.final.yaml   # эпоха → сети → walk-forward → планирование → живая калибровка → 6 веток → plan-eval
make serve CONFIG=config.final.yaml   # http://127.0.0.1:8000
```

Те же шаги вручную:

```bash
# 1. Эпоха ML: 37 дней, data/final/m3_epoch.db (пути — из конфига)
.venv/bin/python -m simulator --config config.final.yaml --days 37 --db data/final/m3_epoch.db

# 2. Обучение MLP и LSTM, артефакты в artifacts/final/<model>-v1-<дата>/
.venv/bin/python -m ml train --config config.final.yaml --arch both

# 3. Сети планирования (горизонты 1–2 ч): artifacts/final/planning/<model>-v1-<дата>/
.venv/bin/python -m ml plan-train --config config.final.yaml --model mlp
.venv/bin/python -m ml plan-train --config config.final.yaml --model lstm

# 4. Walk-forward на тест-неделе: forecasts (наивы + gbdt-v1 + MLP + LSTM) и сводка метрик
.venv/bin/python -m ml infer --config config.final.yaml

# 5. Живая калибровка порогов политик (обновляет policy.shift/signal/hybrid в конфиге)
.venv/bin/python -m simulator.policy_calibration --config config.final.yaml --live

# 6. Шесть миров в data/final/worlds/{a-base,b-reactive,c-mlp,d-lstm,f-hybrid-mlp,g-hybrid-lstm}.db
.venv/bin/python -m simulator.branches --config config.final.yaml --all --days 37

# 7. Таблица оценки планирования (календарь, персистентность, бустинг, MLP, LSTM)
.venv/bin/python -m ml plan-eval --config config.final.yaml
```

Эталонный мир курса (`config.yaml`) получается теми же командами с
`--config config.yaml` (или без флага). Для него есть короткие цели `make sim`
(30 дней, `data/taxi.db`), `make epoch` (`data/m3_epoch.db`) и `make epoch-check`
(md5-сверка первых 30 дней `m3_epoch.db` с `taxi.db`).

Повторный запуск генерации в непустую БД завершится с кодом 2: так защищены
уже сгенерированные данные. Чтобы сгенерировать заново, удалите
соответствующий файл в `data/`.

### Дополнительно

```bash
.venv/bin/python -m simulator --days 1 --seed 7 --db data/test.db --csv data/test_csv
                                          # произвольный прогон с выгрузкой в CSV
.venv/bin/python -m simulator.branches --branch a-base --days 1 --no-shadow --db data/test.db
                                          # ветка без артефактов M3 (тень отключена)
.venv/bin/python -m simulator.calibrate --days 30
                                          # графики калибровки мира в reports/
make accept-m2                            # автоматическая приёмка вехи M2
```

## Разработка

```bash
make test           # pytest (параллельно, без slow)
make test-all       # полный набор, включая сквозной make world на малом мире
make lint           # ruff check и ruff format --check
make fmt            # автоформатирование
```

На push/PR работает CI (`.github/workflows/ci.yml`): `ruff` и `pytest` на
Python 3.12. Зависимости зафиксированы диапазонами версий в `pyproject.toml`.

## Конфигурация

Все параметры мира, моделей и политик задаются YAML-конфигом и валидируются
строго: неизвестные ключи — ошибка. `config.yaml` — эталонный конфиг (дефолт
`make sim`/`make epoch`), `config.final.yaml` — финальный мир проекта (дефолт
`make world` и `make serve`). Другой конфиг передаётся любой команде флагом
`--config path.yaml`. После переобучения сетей пороги политик
перекалибровываются шагом `policy_calibration` — в `make world` он уже есть.
