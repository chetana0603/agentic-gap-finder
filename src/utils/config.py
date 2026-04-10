from __future__ import annotations

from pathlib import Path
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_project_dirs(config: dict) -> None:
    for _, path_str in config["paths"].items():
        path = Path(path_str)
        # file path
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)