from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


def load_yaml(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def apply_overrides(config: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    if not overrides:
        return config
    out = dict(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}; expected key=value")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        value = parse_scalar(raw_value.strip())
        target = out
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return out


def parse_scalar(value: str) -> Any:
    low = value.lower()
    if low in {"none", "null"}:
        return None
    if low in {"true", "false"}:
        return low == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def update_namespace_from_dict(namespace, data: Dict[str, Any]):
    for key, value in data.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                setattr(namespace, f"{key}_{sub_key}", sub_value)
        else:
            setattr(namespace, key, value)
    return namespace


def dataclass_from_dict(cls, data: Dict[str, Any]):
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    allowed = {field.name for field in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in allowed})
