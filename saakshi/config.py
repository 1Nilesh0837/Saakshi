"""Load Saakshi rule configuration from TOML using the Python standard library."""

from __future__ import annotations

from pathlib import Path
import tomllib
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.toml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("rb") as f:
        return tomllib.load(f)
