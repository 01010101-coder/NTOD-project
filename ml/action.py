"""Сеть действия: примеры с удерживаемым тарифом, обучение, оценка, живой прогноз.

Окно — то же, что у M3, но канал истории тарифа обнулён: в эпохе исследования
прошлый тариф значит «шёл эпизод», а в ветке E — «так решила сеть». Цель —
суммы вреда и заказов за ``hold_min`` минут при постоянной ступени. Голова
Пуассона сидит после туловища MLP, поэтому все ступени в контуре считаются
одним проходом туловища.
"""

import csv
import json
import math
import pickle
import shutil
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.nn import functional as F

from common.config import AppConfig, MlCfg
from common.timeutil import add_minutes, from_iso
from ml.dataset import (
    FEATURE_MANIFEST,
    N_FEATURES,
    SqliteRowSource,
    build_window,
    day_role,
    world_start,
)
from ml.infer import latest_artifact_dir
from ml.model import TRUNK_OUTPUT_DIM, MLPTrunk, set_global_seed
from storage.db import connect

PRICE_INDEX = FEATURE_MANIFEST.index("price_multiplier")
REQUESTS_INDEX = FEATURE_MANIFEST.index("requests")
UNFULFILLED_INDEX = FEATURE_MANIFEST.index("unfulfilled")
_MULT_MATCH = 1e-6
"""Допуск равенства тарифа ступени ``mults`` и постоянства тарифа на горизонте."""


class ActionScalers:
    """Нормализация окон сети действия: один scaler признаков, только train."""

    def __init__(self) -> None:
        """Создать необученный scaler."""

        self.features = StandardScaler()

    def fit(self, windows: np.ndarray) -> "ActionScalers":
        """Обучить scaler на сырых окнах train (форма ``(n, steps, 17)``)."""

        count, _steps, width = windows.shape
        self.features.fit(windows.reshape(count * _steps, width))
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        """Нормализовать окна, сохранив форму."""

        shape = windows.shape
        flat = self.features.transform(windows.reshape(-1, shape[-1]))
        return flat.reshape(shape)

    def save(self, path: Path) -> None:
        """Сериализовать pickle."""

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path) -> "ActionScalers":
        """Восстановить scaler; чужой объект — ``TypeError``."""

        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"в {path} не ActionScalers, а {type(obj).__name__}")
        return obj


class ActionRole(NamedTuple):
    """Примеры одной роли. ``windows`` — уже после маски тарифа и нормализации."""

    raw_windows: np.ndarray
    windows: np.ndarray
    harm: np.ndarray
    requests: np.ndarray
    prev_harm: np.ndarray
    prev_requests: np.ndarray
    action_index: np.ndarray
    explored: np.ndarray
    zone_ids: np.ndarray
    closed_ts: list[datetime]


class ActionData(NamedTuple):
    """Три роли, scaler и снимок ступеней."""

    roles: dict[str, ActionRole]
    scalers: ActionScalers
    mults: list[float]
    n_zones: int
    hold_buckets: int


def masked_window(
    source,
    zone_id: int,
    closed_ts: datetime,
    *,
    window_hours: float,
    agg_step_min: int,
) -> np.ndarray | None:
    """Окно M3, заканчивающееся закрытым бакетом, с обнулённым тарифом.

    ``None`` — истории не хватает (прогрев). Ноль пишется до нормализации.
    """

    window = build_window(
        source, zone_id, closed_ts, window_hours=window_hours, agg_step_min=agg_step_min
    )
    if window is None:
        return None
    masked = window.copy()
    masked[:, PRICE_INDEX] = 0.0
    return masked


def _match_mult(price: float, mults: Sequence[float]) -> int | None:
    """Индекс ступени, совпавшей с тарифом в пределах 1e-6, либо ``None``."""

    for index, mult in enumerate(mults):
        if abs(price - mult) <= _MULT_MATCH:
            return index
    return None


def _load_episodes(path: Path) -> list[tuple[int, datetime, datetime, float]]:
    """Прочитать перечень эпизодов. Нет файла — ``FileNotFoundError``."""

    if not path.is_file():
        raise FileNotFoundError(f"нет перечня эпизодов: {path}")
    episodes: list[tuple[int, datetime, datetime, float]] = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            episodes.append(
                (
                    int(row["zone_id"]),
                    from_iso(row["start_ts"]),
                    from_iso(row["end_ts"]),
                    float(row["mult"]),
                )
            )
    return episodes


def _covers(
    episodes: list[tuple[int, datetime, datetime, float]],
    zone_id: int,
    start: datetime,
    end: datetime,
) -> bool:
    """Интервал ``[start, end)`` целиком лежит в одном эпизоде зоны."""

    for episode_zone, episode_start, episode_end, _mult in episodes:
        if episode_zone == zone_id and episode_start <= start and end <= episode_end:
            return True
    return False


def _metric_table(conn) -> dict[tuple[int, datetime], tuple[float, float, float, str]]:
    """Строки метрик: (зона, ts) → (requests, unfulfilled, price, event)."""

    table: dict[tuple[int, datetime], tuple[float, float, float, str]] = {}
    rows = conn.execute(
        "SELECT ts, zone_id, requests, unfulfilled, price_multiplier, event FROM zone_metrics_5min"
    )
    for ts, zone_id, requests, unfulfilled, price, event in rows:
        moment = ts if isinstance(ts, datetime) else from_iso(ts)
        table[(int(zone_id), moment)] = (
            float(requests),
            float(unfulfilled),
            float(price),
            "" if event is None else str(event),
        )
    return table


def collect_action_examples(
    db_path: str | Path,
    episodes_path: str | Path,
    cfg: AppConfig,
    *,
    zones: Sequence[int] | None = None,
) -> ActionData:
    """Собрать примеры эпохи исследования и нормализовать окна по train.

    Пример (зона, бакет b) входит, только если тариф постоянен на H бакетах,
    равен ступени ``mults`` и в этих бакетах нет ``surge_injection``. Окно
    кончается бакетом b − 1. Роль — день бакета b.
    """

    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"нет БД эпохи исследования: {db_path}")
    episodes = _load_episodes(Path(episodes_path))
    action = cfg.ml.action
    step = cfg.engine.agg_step_min
    hold = action.hold_min // step
    start = world_start(cfg)
    zone_ids = [zone.id for zone in cfg.city.zones] if zones is None else list(zones)
    n_zones = max(zone.id for zone in cfg.city.zones) + 1
    conn = connect(str(db_path))
    try:
        metrics = _metric_table(conn)
    finally:
        conn.close()
    source = SqliteRowSource(db_path, agg_step_min=step)
    buckets = sorted({ts for (_zone, ts) in metrics})
    raw: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    harm: dict[str, list[float]] = {"train": [], "val": [], "test": []}
    requests: dict[str, list[float]] = {"train": [], "val": [], "test": []}
    prev_harm: dict[str, list[float]] = {"train": [], "val": [], "test": []}
    prev_requests: dict[str, list[float]] = {"train": [], "val": [], "test": []}
    action_index: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    explored: dict[str, list[bool]] = {"train": [], "val": [], "test": []}
    zones_out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    closed: dict[str, list[datetime]] = {"train": [], "val": [], "test": []}

    for decision in buckets:
        role = day_role(
            decision,
            start,
            train_days=cfg.ml.train_days,
            val_days=cfg.ml.val_days,
            test_days=cfg.ml.test_days,
        )
        if role is None:
            continue
        horizon_end = add_minutes(decision, action.hold_min)
        closed_ts = add_minutes(decision, -step)
        for zone_id in zone_ids:
            future = [
                metrics.get((zone_id, add_minutes(decision, offset * step)))
                for offset in range(hold)
            ]
            if any(item is None for item in future):
                continue
            prices = [item[2] for item in future]
            if max(prices) - min(prices) > _MULT_MATCH:
                continue
            if any(item[3] == "surge_injection" for item in future):
                continue
            matched = _match_mult(prices[0], action.mults)
            if matched is None:
                continue
            window = masked_window(
                source,
                zone_id,
                closed_ts,
                window_hours=cfg.ml.window_hours,
                agg_step_min=step,
            )
            if window is None:
                continue
            raw[role].append(window)
            harm[role].append(sum(item[1] for item in future))
            requests[role].append(sum(item[0] for item in future))
            prev_harm[role].append(float(window[-hold:, UNFULFILLED_INDEX].sum()))
            prev_requests[role].append(float(window[-hold:, REQUESTS_INDEX].sum()))
            action_index[role].append(matched)
            explored[role].append(_covers(episodes, zone_id, decision, horizon_end))
            zones_out[role].append(zone_id)
            closed[role].append(closed_ts)

    if not raw["train"]:
        raise ValueError("нет train-примеров сети действия: проверьте эпоху и hold_min")
    scalers = ActionScalers().fit(np.stack(raw["train"]))
    steps = raw["train"][0].shape[0]
    roles: dict[str, ActionRole] = {}
    for role in ("train", "val", "test"):
        if raw[role]:
            raw_windows = np.stack(raw[role])
            norm = scalers.transform(raw_windows)
        else:
            raw_windows = np.empty((0, steps, N_FEATURES))
            norm = raw_windows.copy()
        roles[role] = ActionRole(
            raw_windows=raw_windows,
            windows=norm,
            harm=np.array(harm[role], dtype=float),
            requests=np.array(requests[role], dtype=float),
            prev_harm=np.array(prev_harm[role], dtype=float),
            prev_requests=np.array(prev_requests[role], dtype=float),
            action_index=np.array(action_index[role], dtype=np.int64),
            explored=np.array(explored[role], dtype=bool),
            zone_ids=np.array(zones_out[role], dtype=np.int64),
            closed_ts=closed[role],
        )
    return ActionData(
        roles=roles,
        scalers=scalers,
        mults=list(action.mults),
        n_zones=n_zones,
        hold_buckets=hold,
    )


class ActionNet(nn.Module):
    """Туловище MLP и голова ``[128, one-hot, log m] → 64 → 2`` (log-интенсивности)."""

    def __init__(self, trunk: nn.Module, n_mults: int) -> None:
        super().__init__()
        self.trunk = trunk
        self._n_mults = n_mults
        self.hidden = nn.Linear(TRUNK_OUTPUT_DIM + n_mults + 1, 64)
        self.out = nn.Linear(64, 2)

    def forward(
        self, windows: Tensor, zone_ids: Tensor, action_index: Tensor, log_mult: Tensor
    ) -> Tensor:
        """Батч окон и одна ступень на строку → log-интенсивности ``(n, 2)``."""

        encoded = self.trunk(windows, zone_ids)
        one_hot = F.one_hot(action_index, self._n_mults).float()
        joined = torch.cat((encoded, one_hot, log_mult.unsqueeze(1)), dim=1)
        return self.out(F.relu(self.hidden(joined)))

    def predict_all(self, windows: Tensor, zone_ids: Tensor, log_mults: Tensor) -> Tensor:
        """Все ступени одним проходом туловища: интенсивности ``(n, k, 2)``."""

        encoded = self.trunk(windows, zone_ids)
        count, _width = encoded.shape
        steps = log_mults.shape[0]
        expanded = encoded.unsqueeze(1).expand(count, steps, _width).reshape(count * steps, _width)
        eye = torch.eye(steps, device=encoded.device).unsqueeze(0).expand(count, steps, steps)
        logs = log_mults.unsqueeze(0).expand(count, steps).reshape(count * steps, 1)
        joined = torch.cat((expanded, eye.reshape(count * steps, steps), logs), dim=1)
        logs_out = self.out(F.relu(self.hidden(joined)))
        return torch.exp(logs_out.reshape(count, steps, 2))


def poisson_nll(log_rates: Tensor, targets: Tensor) -> Tensor:
    """Сумма средних пуассоновских NLL двух голов."""

    harm = F.poisson_nll_loss(log_rates[:, 0], targets[:, 0], log_input=True, reduction="mean")
    demand = F.poisson_nll_loss(log_rates[:, 1], targets[:, 1], log_input=True, reduction="mean")
    return harm + demand


def _batches(count: int, batch_size: int, order: np.ndarray | None):
    """Индексы батчей; ``order`` — перестановка train, иначе естественный порядок."""

    sequence = np.arange(count) if order is None else order
    for start in range(0, count, batch_size):
        yield sequence[start : start + batch_size]


def _role_tensors(role: ActionRole, index: np.ndarray, mults: list[float]):
    """Тензоры батча: окна, зоны, индекс ступени, log m, цели ``(harm, requests)``."""

    windows = torch.tensor(role.windows[index], dtype=torch.float32)
    zones = torch.tensor(role.zone_ids[index], dtype=torch.long)
    action_index = torch.tensor(role.action_index[index], dtype=torch.long)
    chosen = np.array(mults, dtype=float)[role.action_index[index]]
    log_mult = torch.tensor(np.log(chosen), dtype=torch.float32)
    targets = torch.tensor(
        np.stack((role.harm[index], role.requests[index]), axis=1), dtype=torch.float32
    )
    return windows, zones, action_index, log_mult, targets


class ActionTrainResult(NamedTuple):
    """Итог обучения: сеть, история потерь, эпоха лучшего val, wall."""

    model: ActionNet
    history: list[dict[str, float]]
    best_epoch: int
    wall_sec: float


def train_action_model(data: ActionData, ml_cfg: MlCfg) -> ActionTrainResult:
    """Обучить сеть действия: Adam, ранняя остановка по val NLL, seed ``ml.seed``."""

    import time

    if data.roles["val"].windows.shape[0] == 0:
        raise ValueError("нет val-примеров сети действия: ранняя остановка не определена")
    set_global_seed(ml_cfg.seed)
    model = ActionNet(MLPTrunk(ml_cfg, data.n_zones), len(data.mults))
    optimizer = torch.optim.Adam(model.parameters(), lr=ml_cfg.lr)
    rng = np.random.default_rng(ml_cfg.seed)
    history: list[dict[str, float]] = []
    best_state = None
    best_total = math.inf
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    train_role = data.roles["train"]
    val_role = data.roles["val"]
    for epoch in range(1, ml_cfg.max_epochs + 1):
        model.train()
        train_loss = 0.0
        train_batches = 0
        order = rng.permutation(train_role.windows.shape[0])
        for index in _batches(train_role.windows.shape[0], ml_cfg.batch_size, order):
            windows, zones, action_index, log_mult, targets = _role_tensors(
                train_role, index, data.mults
            )
            optimizer.zero_grad()
            loss = poisson_nll(model(windows, zones, action_index, log_mult), targets)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach())
            train_batches += 1
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for index in _batches(val_role.windows.shape[0], ml_cfg.batch_size, None):
                windows, zones, action_index, log_mult, targets = _role_tensors(
                    val_role, index, data.mults
                )
                val_loss += float(
                    poisson_nll(model(windows, zones, action_index, log_mult), targets)
                )
                val_batches += 1
        train_mean = train_loss / train_batches
        val_mean = val_loss / val_batches
        history.append({"epoch": epoch, "train": train_mean, "val": val_mean})
        if val_mean < best_total:
            best_total = val_mean
            best_epoch = epoch
            stale = 0
            best_state = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }
        else:
            stale += 1
        if stale >= ml_cfg.patience:
            break
    if best_state is None:
        raise ValueError("обучение сети действия не состоялось: val-loss не улучшился")
    model.load_state_dict(best_state)
    model.eval()
    return ActionTrainResult(model, history, best_epoch, time.perf_counter() - started)


def action_version(*, today: date | None = None) -> str:
    """Имя каталога: ``mlp-v1-<дата>``."""

    day = date.today() if today is None else today
    return f"mlp-v1-{day.isoformat()}"


def action_artifact_dir(artifacts_root: str | Path, *, today: date | None = None) -> Path:
    """Каталог артефакта сети действия под ``<корень>/action``."""

    return Path(artifacts_root) / "action" / action_version(today=today)


def save_action_artifact(
    model_dir: Path,
    *,
    model: ActionNet,
    data: ActionData,
    result: ActionTrainResult,
    ml_cfg: MlCfg,
    force: bool,
) -> None:
    """Записать веса, scaler, историю и метрики. Занятый каталог без ``force`` — ошибка."""

    if model_dir.exists():
        if not force:
            raise FileExistsError(f"каталог сети действия уже существует: {model_dir}")
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "ml_cfg": ml_cfg.model_dump(),
            "mults": list(data.mults),
            "n_zones": data.n_zones,
        },
        model_dir / "weights.pt",
    )
    data.scalers.save(model_dir / "scalers.pkl")
    (model_dir / "loss.json").write_text(
        json.dumps(result.history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics = {
        "model_version": model_dir.name,
        "best_epoch": result.best_epoch,
        "wall_sec": result.wall_sec,
        "n_train": int(data.roles["train"].windows.shape[0]),
        "n_val": int(data.roles["val"].windows.shape[0]),
        "mults": list(data.mults),
        "ml_cfg": ml_cfg.model_dump(),
    }
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_action_net(model_dir: Path) -> tuple[ActionNet, ActionScalers, list[float], MlCfg]:
    """Поднять сеть, scaler и ступени из каталога артефакта."""

    blob = torch.load(model_dir / "weights.pt", weights_only=True)
    ml_cfg = MlCfg(**blob["ml_cfg"])
    mults = [float(item) for item in blob["mults"]]
    model = ActionNet(MLPTrunk(ml_cfg, int(blob["n_zones"])), len(mults))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, ActionScalers.load(model_dir / "scalers.pkl"), mults, ml_cfg


def forecast_rates(
    model: ActionNet, scalers: ActionScalers, window: np.ndarray, zone_id: int, mults: list[float]
) -> dict[float, tuple[float, float]]:
    """Интенсивности всех ступеней по уже замаскированному сырому окну."""

    norm = scalers.transform(window[np.newaxis])
    windows = torch.tensor(norm, dtype=torch.float32)
    zones = torch.tensor([zone_id], dtype=torch.long)
    logs = torch.tensor(np.log(np.array(mults, dtype=float)), dtype=torch.float32)
    with torch.no_grad():
        rates = model.predict_all(windows, zones, logs).numpy()[0]
    return {
        mult: (float(rates[index, 0]), float(rates[index, 1])) for index, mult in enumerate(mults)
    }


class ActionPredictor:
    """Живой прогноз сети действия: пары ``(harm, requests)`` всех ступеней или ``None``."""

    def __init__(
        self,
        source,
        cfg: AppConfig,
        *,
        artifacts_root: str | Path | None = None,
    ) -> None:
        """Загрузить свежайший каталог ``action/mlp-v1-*``. Нет каталога — ошибка до прогона."""

        root = Path(cfg.ml.artifacts_root if artifacts_root is None else artifacts_root)
        self._dir = latest_artifact_dir(root / "action", "mlp")
        self._model, self._scalers, self._mults, self._ml_cfg = _load_action_net(self._dir)
        self._source = source
        self._step = cfg.engine.agg_step_min
        self._window_hours = self._ml_cfg.window_hours

    def predict(self, zone_id: int, closed_ts: datetime) -> dict[float, tuple[float, float]] | None:
        """Прогноз на момент закрытого бакета. Неполное окно — ``None``."""

        window = masked_window(
            self._source,
            zone_id,
            closed_ts,
            window_hours=self._window_hours,
            agg_step_min=self._step,
        )
        if window is None:
            return None
        return forecast_rates(self._model, self._scalers, window, zone_id, self._mults)


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Средняя пуассоновская девиация; нулевой факт не даёт log(0)."""

    safe = np.maximum(mu, 1e-12)
    term = np.zeros_like(y, dtype=float)
    positive = y > 0
    term[positive] = y[positive] * np.log(y[positive] / safe[positive])
    return float(np.mean(2.0 * (term - (y - safe))))


def _score(y: np.ndarray, mu: np.ndarray) -> dict[str, float]:
    """MAE и средняя девиация одного счёта."""

    return {"mae": float(np.mean(np.abs(y - mu))), "deviance": _poisson_deviance(y, mu)}


def _zone_step_baseline(data: ActionData, role: ActionRole) -> tuple[np.ndarray, np.ndarray]:
    """Бейзлайн «среднее train по (зона, ступень)» для harm и requests."""

    train = data.roles["train"]
    harm_sum: dict[tuple[int, int], float] = {}
    req_sum: dict[tuple[int, int], float] = {}
    counts: dict[tuple[int, int], int] = {}
    for zone_id, action_index, harm, requests in zip(
        train.zone_ids, train.action_index, train.harm, train.requests, strict=True
    ):
        key = (int(zone_id), int(action_index))
        harm_sum[key] = harm_sum.get(key, 0.0) + float(harm)
        req_sum[key] = req_sum.get(key, 0.0) + float(requests)
        counts[key] = counts.get(key, 0) + 1
    harm_mu = np.empty(role.windows.shape[0], dtype=float)
    req_mu = np.empty(role.windows.shape[0], dtype=float)
    global_harm = float(train.harm.mean())
    global_req = float(train.requests.mean())
    for index, (zone_id, action_index) in enumerate(
        zip(role.zone_ids, role.action_index, strict=True)
    ):
        key = (int(zone_id), int(action_index))
        if key in counts:
            harm_mu[index] = harm_sum[key] / counts[key]
            req_mu[index] = req_sum[key] / counts[key]
        else:
            harm_mu[index] = global_harm
            req_mu[index] = global_req
    return harm_mu, req_mu


def _observed_rates(
    model: ActionNet, role: ActionRole, mults: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Интенсивности сети на фактически наблюдавшейся ступени каждого примера."""

    model.eval()
    harm = np.empty(role.windows.shape[0], dtype=float)
    requests = np.empty(role.windows.shape[0], dtype=float)
    with torch.no_grad():
        for index in _batches(role.windows.shape[0], 256, None):
            windows, zones, action_index, log_mult, _targets = _role_tensors(role, index, mults)
            rates = torch.exp(model(windows, zones, action_index, log_mult)).numpy()
            harm[index] = rates[:, 0]
            requests[index] = rates[:, 1]
    return harm, requests


def _all_rates(model: ActionNet, role: ActionRole, mults: list[float]) -> np.ndarray:
    """Интенсивности всех ступеней, форма ``(n, k, 2)``."""

    model.eval()
    logs = torch.tensor(np.log(np.array(mults, dtype=float)), dtype=torch.float32)
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for index in _batches(role.windows.shape[0], 256, None):
            windows = torch.tensor(role.windows[index], dtype=torch.float32)
            zones = torch.tensor(role.zone_ids[index], dtype=torch.long)
            parts.append(model.predict_all(windows, zones, logs).numpy())
    return np.concatenate(parts, axis=0) if parts else np.empty((0, len(mults), 2))


def evaluate_action(data: ActionData, model: ActionNet) -> dict:
    """Сводка test: счёты, кривая эффекта, опасные зоны, монотонность."""

    role = data.roles["test"]
    if role.windows.shape[0] == 0:
        raise ValueError("нет test-примеров сети действия")
    model_harm, model_req = _observed_rates(model, role, data.mults)
    base_harm, base_req = _zone_step_baseline(data, role)
    counts = {
        "harm": {
            "model": _score(role.harm, model_harm),
            "zone_step": _score(role.harm, base_harm),
            "persist": _score(role.harm, role.prev_harm),
        },
        "requests": {
            "model": _score(role.requests, model_req),
            "zone_step": _score(role.requests, base_req),
            "persist": _score(role.requests, role.prev_requests),
        },
    }
    rates = _all_rates(model, role, data.mults)
    explored = role.explored
    effect = []
    for index, mult in enumerate(data.mults):
        mask = explored & (role.action_index == index)
        effect.append(
            {
                "mult": mult,
                "n": int(mask.sum()),
                "harm_pred": None if not mask.any() else float(rates[mask, index, 0].mean()),
                "harm_fact": None if not mask.any() else float(role.harm[mask].mean()),
                "requests_pred": None if not mask.any() else float(rates[mask, index, 1].mean()),
                "requests_fact": None if not mask.any() else float(role.requests[mask].mean()),
            }
        )
    harm_at_base = rates[:, 0, 0]
    top_count = max(1, int(math.ceil(0.1 * role.windows.shape[0])))
    top_index = np.argsort(harm_at_base)[-top_count:]
    danger = [
        {"mult": mult, "harm_pred": float(rates[top_index, index, 0].mean())}
        for index, mult in enumerate(data.mults)
    ]
    harm_mono = np.all(np.diff(rates[:, :, 0], axis=1) <= 1e-5, axis=1)
    req_mono = np.all(np.diff(rates[:, :, 1], axis=1) <= 1e-5, axis=1)
    return {
        "counts": counts,
        "effect_curve": effect,
        "danger_top10": danger,
        "monotonicity": {"share": float(np.mean(harm_mono & req_mono))},
    }


def render_action_table(payload: dict) -> str:
    """Текст таблицы оценки для stdout."""

    lines = ["counts"]
    for target in ("harm", "requests"):
        for name, score in payload["counts"][target].items():
            lines.append(
                f"{target:8} {name:10} mae={score['mae']:.4f} deviance={score['deviance']:.4f}"
            )
    lines.append("effect")
    for row in payload["effect_curve"]:
        lines.append(
            f"mult={row['mult']:.2f} n={row['n']}"
            f" harm_pred={row['harm_pred']} harm_fact={row['harm_fact']}"
            f" requests_pred={row['requests_pred']} requests_fact={row['requests_fact']}"
        )
    lines.append("danger")
    for row in payload["danger_top10"]:
        lines.append(f"mult={row['mult']:.2f} harm_pred={row['harm_pred']:.4f}")
    lines.append(f"monotonicity share={payload['monotonicity']['share']:.4f}")
    return "\n".join(lines) + "\n"


def episodes_path_for(db_path: str | Path) -> Path:
    """Перечень эпизодов рядом с БД эпохи."""

    path = Path(db_path)
    return path.with_name(path.stem + ".episodes.csv")
