"""Shared configuration loading and validation."""
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else ROOT / "config.yaml"
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not config.get("items"):
        raise ValueError("config.yaml must define at least one menu item.")
    ids = [str(item.get("id", "")) for item in config["items"]]
    if any(not item_id for item_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("Every configured item needs a unique, non-empty id.")
    for item in config["items"]:
        for field in ("unit_cost", "selling_price", "shortage_penalty",
                      "salvage_value", "max_safe_quantity", "shelf_life_hours"):
            if field not in item or float(item[field]) < 0:
                raise ValueError(f"{item.get('id', 'Item')} needs a non-negative {field}.")
    return config
