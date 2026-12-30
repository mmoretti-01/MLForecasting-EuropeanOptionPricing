"""Reusable forecast settings. The selected date and horizon belong to each run."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ml.settings import ForecastSettings, ModelSettings, ValidationSettings


CONFIG_FILE = Path(__file__).resolve().parents[1] / "data" / "local" / "forecast_configs.json"


@dataclass(frozen=True)
class ForecastConfig:
    name: str
    ticker: str
    task: str
    interval: str
    window: int
    features: tuple[str, ...]
    har_windows_days: tuple[int, ...]
    validation: ValidationSettings
    models: ModelSettings
    selected_model: str

    def settings(self, horizon):
        return ForecastSettings(self.ticker, self.task, horizon, self.window, self.features, self.har_windows_days)


def load_configs():
    if not CONFIG_FILE.exists():
        return []
    configs = []
    for row in json.loads(CONFIG_FILE.read_text()):
        row["features"] = tuple(row["features"])
        row["har_windows_days"] = tuple(row["har_windows_days"])
        row["validation"] = ValidationSettings(**row["validation"])
        row["models"] = ModelSettings(tuple(row["models"]["names"]), row["models"]["tree_max_depth"])
        configs.append(ForecastConfig(**row))
    return configs


def save_config(config):
    configs = load_configs()
    if any((c.ticker, c.task, c.interval, c.name) == (config.ticker, config.task, config.interval, config.name) for c in configs):
        raise ValueError("This name already exists for this ticker, target and interval. Choose another name.")
    configs.append(config)
    _write_configs(configs)


def delete_config(config):
    configs = load_configs()
    if config not in configs:
        raise ValueError("This configuration has changed or was already deleted. Refresh the page.")
    configs.remove(config)
    _write_configs(configs)


def _write_configs(configs):
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps([asdict(c) for c in configs], indent=2))
    temporary.replace(CONFIG_FILE)
