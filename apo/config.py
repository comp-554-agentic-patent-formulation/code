from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None,
                profile: str | None = None) -> dict:
    path = Path(path) if path else ROOT / "config" / "default.yaml"
    with open(path) as fp:
        cfg = yaml.safe_load(fp)
    if overrides:
        cfg = deep_update(cfg, overrides)
    llm = cfg["llm"]
    llm["profile"] = profile or os.environ.get("APO_PROFILE") or llm["profile"]
    prof = copy.deepcopy(llm["profiles"][llm["profile"]])
    # Environment overrides let cluster jobs redirect endpoints without editing YAML.
    for role in ("generator", "judge"):
        env = os.environ.get(f"APO_{role.upper()}_URL")
        if env:
            prof[role]["base_url"] = env
        env_model = os.environ.get(f"APO_{role.upper()}_MODEL")
        if env_model:
            prof[role]["model"] = env_model
    llm["active"] = prof
    for key, rel in cfg["paths"].items():
        cfg["paths"][key] = str((ROOT / rel).resolve())
    return cfg


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out
