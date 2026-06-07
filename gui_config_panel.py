"""
gui_config_panel.py — Left configuration sidebar and right algorithm-parameter panel.
"""
from __future__ import annotations

import logging
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any, Callable

import numpy as np

import config as cfg

from gui_params import (
    ALGORITHM_MODES,
    ALGORITHM_PARAM_GROUPS,
    apply_to_config,
    param_from_config,
    param_label,
    param_to_config,
    restore_defaults,
    set_agent_counts,
)
from position_loader import load_positions

logger = logging.getLogger(__name__)

CLUSTERING_OPTIONS = ["DBSCAN", "K-Means", "BIRCH", "OPTICS"]
MAX_AGENTS = 5000


class ConfigPanel(ttk.LabelFrame):
    """Left sidebar: agent counts, clustering, positions file, algorithm, time limit."""

    def __init__(self, parent: tk.Misc, on_change: Callable[[], None] | None = None) -> None:
        super().__init__(parent, text="Configuration", padding=8)
        self._on_change = on_change
        self._position_path = tk.StringVar(
            value=str(Path(__file__).resolve().parent / "initial_positions.json")
        )

        row = 0
        ttk.Label(self, text="Na (attackers):").grid(row=row, column=0, sticky="w", pady=2)
        self.na_var = tk.StringVar(value=str(cfg.Na))
        ttk.Entry(self, textvariable=self.na_var, width=10).grid(
            row=row, column=1, sticky="ew", pady=2
        )
        row += 1

        ttk.Label(self, text="Nd (defenders):").grid(row=row, column=0, sticky="w", pady=2)
        self.nd_var = tk.StringVar(value=str(cfg.Nd))
        ttk.Entry(self, textvariable=self.nd_var, width=10).grid(
            row=row, column=1, sticky="ew", pady=2
        )
        row += 1

        ttk.Label(self, text="Clustering:").grid(row=row, column=0, sticky="w", pady=2)
        self.cluster_var = tk.StringVar(value="DBSCAN")
        ttk.Combobox(
            self,
            textvariable=self.cluster_var,
            values=CLUSTERING_OPTIONS,
            state="readonly",
            width=14,
        ).grid(row=row, column=1, sticky="ew", pady=2)
        row += 1

        ttk.Label(self, text="Positions file:").grid(row=row, column=0, sticky="nw", pady=2)
        pos_frame = ttk.Frame(self)
        pos_frame.grid(row=row, column=1, sticky="ew", pady=2)
        ttk.Entry(pos_frame, textvariable=self._position_path, width=18).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(pos_frame, text="Browse", command=self._browse_positions, width=7).pack(
            side=tk.LEFT, padx=(4, 0)
        )
        row += 1

        ttk.Label(self, text="Algorithm:").grid(row=row, column=0, sticky="w", pady=2)
        self.algo_var = tk.StringVar(
            value="StringNet Herding (Gathering→Seeking→Enclosing→Herding)"
        )
        algo_cb = ttk.Combobox(
            self,
            textvariable=self.algo_var,
            values=list(ALGORITHM_MODES.keys()),
            state="readonly",
            width=28,
        )
        algo_cb.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        algo_cb.bind("<<ComboboxSelected>>", lambda _e: self._notify_change())
        row += 1

        ttk.Label(self, text="Time limit (s):").grid(row=row, column=0, sticky="w", pady=2)
        self.time_limit_var = tk.DoubleVar(value=300.0)
        ttk.Spinbox(
            self, from_=1, to=100000, increment=10, textvariable=self.time_limit_var, width=8
        ).grid(row=row, column=1, sticky="ew", pady=2)
        row += 1

        self.show_labels_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="Show agent ID labels", variable=self.show_labels_var).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=2
        )
        row += 1

        self.show_trails_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self, text="Show trail history", variable=self.show_trails_var).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=2
        )
        row += 1

        self.columnconfigure(1, weight=1)
        self._viz_toggle_cb: Callable[[], None] | None = None

    def _browse_positions(self) -> None:
        path = filedialog.askopenfilename(
            title="Select initial positions JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self._position_path.set(path)

    def _notify_change(self) -> None:
        if self._on_change:
            self._on_change()

    def get_phase_mode(self) -> str:
        return ALGORITHM_MODES[self.algo_var.get()]

    def get_clustering_method(self) -> str:
        return self.cluster_var.get()

    def get_time_limit(self) -> float:
        return float(self.time_limit_var.get())

    def set_viz_toggle_callback(self, cb: Callable[[], None]) -> None:
        self._viz_toggle_cb = cb
        self.show_labels_var.trace_add("write", lambda *_: self._viz_toggle_cb and self._viz_toggle_cb())
        self.show_trails_var.trace_add("write", lambda *_: self._viz_toggle_cb and self._viz_toggle_cb())

    def get_na(self) -> int:
        return int(str(self.na_var.get()).strip())

    def get_nd(self) -> int:
        return int(str(self.nd_var.get()).strip())

    def validate_inputs(self) -> str | None:
        try:
            na = self.get_na()
            nd = self.get_nd()
        except ValueError:
            return "Na and Nd must be whole numbers."

        if na < 1:
            return "Na (attackers) must be at least 1."
        if nd < 1:
            return "Nd (defenders) must be at least 1."
        if na > MAX_AGENTS or nd > MAX_AGENTS:
            return f"Na and Nd must be at most {MAX_AGENTS}."
        if nd < na:
            return f"Nd ({nd}) must be >= Na ({na}) per paper constraint."
        return None

    def sync_agent_counts(self, na: int, nd: int) -> None:
        self.na_var.set(str(na))
        self.nd_var.set(str(nd))

    def apply_config(self) -> None:
        set_agent_counts(self.get_na(), self.get_nd())

    def load_positions_async(
        self,
        on_success: Callable[[Any, Any, Any, Any, list[str]], None],
        on_error: Callable[[str], None],
    ) -> None:
        na = self.get_na()
        nd = self.get_nd()
        path = self._position_path.get()

        def worker() -> None:
            try:
                ra, rd, warnings = load_positions(path, na, nd)
                va = np.zeros_like(ra)
                vd = np.zeros_like(rd)
                for w in warnings:
                    logger.warning(w)
                on_success(ra, va, rd, vd, warnings)
            except Exception as exc:
                on_error(str(exc))

        threading.Thread(target=worker, daemon=True).start()


class ParamPanel(ttk.LabelFrame):
    """Right sidebar: editable algorithm parameters grouped by phase."""

    def __init__(
        self,
        parent: tk.Misc,
        on_algo_change: Callable[[], None] | None = None,
        on_reset: Callable[[dict], None] | None = None,
    ) -> None:
        super().__init__(parent, text="Algorithm Parameters", padding=8)
        self._on_algo_change = on_algo_change
        self._on_reset = on_reset
        self._entries: dict[str, tk.StringVar] = {}
        self._container = ttk.Frame(self)
        self._container.pack(fill=tk.BOTH, expand=True)
        self._algo_key = "StringNet Herding (Gathering→Seeking→Enclosing→Herding)"
        self._build_fields(self._algo_key)

        ttk.Button(self, text="Reset to defaults", command=self._reset_defaults).pack(
            fill=tk.X, pady=(8, 0)
        )

    def set_algorithm(self, algo_name: str) -> None:
        if algo_name == self._algo_key:
            return
        self._algo_key = algo_name
        self._build_fields(algo_name)

    def _build_fields(self, algo_name: str) -> None:
        for child in self._container.winfo_children():
            child.destroy()
        self._entries.clear()

        groups = ALGORITHM_PARAM_GROUPS.get(algo_name, {})
        row = 0
        for group_name, param_names in groups.items():
            lf = ttk.LabelFrame(self._container, text=group_name, padding=4)
            lf.grid(row=row, column=0, sticky="ew", pady=4)
            lf.columnconfigure(1, weight=1)
            for i, pname in enumerate(param_names):
                if not hasattr(cfg, pname):
                    continue
                ttk.Label(lf, text=param_label(pname)).grid(row=i, column=0, sticky="w", pady=1)
                val = getattr(cfg, pname)
                var = tk.StringVar(value=param_from_config(pname, val))
                self._entries[pname] = var
                ttk.Entry(lf, textvariable=var, width=12).grid(row=i, column=1, sticky="ew", pady=1)
            row += 1
        self._container.columnconfigure(0, weight=1)

    def _reset_defaults(self) -> None:
        defaults = restore_defaults()
        for pname, var in self._entries.items():
            if pname in defaults:
                var.set(param_from_config(pname, defaults[pname]))
        if self._on_reset:
            self._on_reset(defaults)
        if self._on_algo_change:
            self._on_algo_change()

    def apply_to_config(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for pname, var in self._entries.items():
            raw = var.get().strip()
            values[pname] = param_to_config(pname, raw)
        apply_to_config(values)
        return values

    def refresh_from_config(self) -> None:
        for pname, var in self._entries.items():
            if hasattr(cfg, pname):
                var.set(param_from_config(pname, getattr(cfg, pname)))
