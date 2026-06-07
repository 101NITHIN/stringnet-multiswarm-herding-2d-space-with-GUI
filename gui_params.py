"""
gui_params.py — Editable config parameter registry and runtime patching helpers.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np

import config as cfg

# GUI display metadata: label text and optional unit conversion (config stores radians).
PARAM_DISPLAY: dict[str, dict] = {
    "SEEK_ROT_TOL": {
        "label": "SEEK_ROT_TOL (deg)",
        "from_config": lambda v: float(np.rad2deg(v)),
        "to_config": lambda v: float(np.deg2rad(float(v))),
    },
}

EDITABLE_PARAMS: list[str] = [
    "dt",
    "C_D",
    "u_max_atk",
    "u_max_goal",
    "FORMATION_SPACING",
    "GATHER_TOL",
    "delta_T_g_d",
    "SEEK_TRANS_TOL",
    "SEEK_ROT_TOL",
    "SEEK_K1",
    "SEEK_K2",
    "R_evasion",
    "REPULSE_GAIN",
    "LATERAL_SPLIT_GAIN",
    "ENCLOSING_TOL",
    "ENCLOSING_MARGIN",
]

PARAM_GROUPS_FULL: dict[str, list[str]] = {
    "Dynamics": ["dt", "C_D", "u_max_atk", "u_max_goal"],
    "Gathering": ["FORMATION_SPACING", "GATHER_TOL", "delta_T_g_d"],
    "Seeking": ["SEEK_TRANS_TOL", "SEEK_ROT_TOL", "SEEK_K1", "SEEK_K2"],
    "Evasion": ["R_evasion", "REPULSE_GAIN", "LATERAL_SPLIT_GAIN"],
    "Enclosing": ["ENCLOSING_TOL", "ENCLOSING_MARGIN"],
}

PARAM_GROUPS_SEEKING: dict[str, list[str]] = {
    "Dynamics": ["dt", "C_D", "u_max_atk", "u_max_goal"],
    "Seeking": ["SEEK_TRANS_TOL", "SEEK_ROT_TOL", "SEEK_K1", "SEEK_K2"],
    "Evasion": ["R_evasion", "REPULSE_GAIN", "LATERAL_SPLIT_GAIN"],
}

PARAM_GROUPS_ENCLOSING: dict[str, list[str]] = {
    "Dynamics": ["dt", "C_D", "u_max_atk", "u_max_goal"],
    "Evasion": ["R_evasion", "REPULSE_GAIN", "LATERAL_SPLIT_GAIN"],
    "Enclosing": ["ENCLOSING_TOL", "ENCLOSING_MARGIN"],
}

ALGORITHM_MODES: dict[str, str] = {
    "StringNet Herding (Gathering→Seeking→Enclosing→Herding)": "full",
    "Seeking Only": "seeking_only",
    "Enclosing Only": "enclosing_only",
}

ALGORITHM_PARAM_GROUPS: dict[str, dict[str, list[str]]] = {
    "StringNet Herding (Gathering→Seeking→Enclosing→Herding)": PARAM_GROUPS_FULL,
    "Seeking Only": PARAM_GROUPS_SEEKING,
    "Enclosing Only": PARAM_GROUPS_ENCLOSING,
}

_DEFAULTS: dict[str, Any] | None = None


def snapshot_defaults() -> dict[str, Any]:
    """Capture original config.py values for Reset to defaults."""
    global _DEFAULTS
    if _DEFAULTS is None:
        _DEFAULTS = {
            name: _clone_value(getattr(cfg, name))
            for name in EDITABLE_PARAMS
            if hasattr(cfg, name)
        }
        _DEFAULTS["Na"] = cfg.Na
        _DEFAULTS["Nd"] = cfg.Nd
    return copy.deepcopy(_DEFAULTS)


def _clone_value(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.copy()
    return copy.deepcopy(val)


def param_label(name: str) -> str:
    meta = PARAM_DISPLAY.get(name)
    base = meta["label"] if meta else name
    return f"{base}:"


def param_from_config(name: str, value: Any) -> str:
    meta = PARAM_DISPLAY.get(name)
    if meta:
        return f"{meta['from_config'](value):.4g}"
    return str(value)


def param_to_config(name: str, raw: str) -> Any:
    meta = PARAM_DISPLAY.get(name)
    if meta:
        return meta["to_config"](raw)
    current = getattr(cfg, name)
    if isinstance(current, int):
        return int(float(raw))
    if isinstance(current, float):
        return float(raw)
    return raw


def apply_to_config(values: dict[str, Any]) -> None:
    """Patch live config module values before simulation start."""
    for key, val in values.items():
        if hasattr(cfg, key):
            setattr(cfg, key, val)

    if any(k in values for k in ("u_max_atk", "u_max_goal", "C_D")):
        cfg.v_bar_a = float(np.sqrt(cfg.u_max_atk / cfg.C_D))
        cfg.v_bar_d = float(np.sqrt(cfg.u_max_goal / cfg.C_D))
        cfg.SPEED_VIOLATION_MSG = cfg.speed_violation_msg()


def set_agent_counts(na: int, nd: int) -> None:
    cfg.Na = int(na)
    cfg.Nd = int(nd)


def restore_defaults() -> dict[str, Any]:
    defaults = snapshot_defaults()
    apply_to_config(defaults)
    set_agent_counts(defaults["Na"], defaults["Nd"])
    return defaults
