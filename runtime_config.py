"""
runtime_config.py — Push GUI-edited config values into all simulation modules.

Modules use `from config import Na` which binds at import time; this re-syncs them.
"""
from __future__ import annotations

import importlib
import sys

import numpy as np

import config as cfg
from gui_params import EDITABLE_PARAMS, apply_to_config, set_agent_counts

_SIM_MODULE_NAMES = (
    "gathering",
    "seeking",
    "attacker_dynamics",
    "defender_dynamics",
    "enclosing",
    "visualization",
    "dbscan",
    "assignment",
    "simulation_controller",
    "clustering_adapters",
    "main",
)


def _module(name: str):
    if name in sys.modules:
        return sys.modules[name]
    return importlib.import_module(name)


def _patch_names(mod, names: set[str]) -> None:
    for name in names:
        if hasattr(mod, name) and hasattr(cfg, name):
            setattr(mod, name, getattr(cfg, name))


def _recompute_dbscan() -> None:
    """Refresh dbscan module globals after GUI changes Na/Nd (see dbscan.py comment)."""
    dbscan = _module("dbscan")
    if not hasattr(dbscan, "_R_bar_s"):
        return
    dbscan.Na = cfg.Na
    dbscan.Nd = cfg.Nd
    dbscan.RHO_BAR_AC = (dbscan._R_bar_s / 2.0) / np.tan(np.pi / max(cfg.Nd, 1))
    dbscan.DBSCAN_EPS = (
        dbscan.RHO_BAR_AC * (dbscan.DBSCAN_MIN_SAMPLES - 1) / max(cfg.Na - 1, 1)
    )
    if hasattr(dbscan, "_log_dbscan_params"):
        dbscan._log_dbscan_params()


def sync_runtime_config(na: int | None = None, nd: int | None = None) -> None:
    """
    Apply current cfg values to every simulation module that cached imports.
    Call after GUI edits Na, Nd, or any parameter in EDITABLE_PARAMS.
    """
    if na is not None:
        set_agent_counts(na, nd if nd is not None else cfg.Nd)
    elif nd is not None:
        set_agent_counts(cfg.Na, nd)

    names = set(EDITABLE_PARAMS) | {
        "Na",
        "Nd",
        "v_bar_a",
        "v_bar_d",
        "SEEK_TRANS_TOL",
        "SEEK_ROT_TOL",
    }

    for modname in _SIM_MODULE_NAMES:
        try:
            mod = _module(modname)
        except ImportError:
            continue
        _patch_names(mod, names)

    _recompute_dbscan()

    ad = _module("attacker_dynamics")
    if hasattr(ad, "reset_evasion_flags"):
        ad.reset_evasion_flags()


def apply_gui_settings(
    na: int,
    nd: int,
    param_values: dict | None = None,
) -> None:
    """Patch config from GUI form values, then sync all modules."""
    if param_values:
        apply_to_config(param_values)
    set_agent_counts(na, nd)
    sync_runtime_config()
