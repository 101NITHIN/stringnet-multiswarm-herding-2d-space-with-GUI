"""
gui_viz_panel.py — Embedded matplotlib canvas with cluster colours, trails, phase badge.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import ttk

from simulation_controller import SimulationEngine

CLUSTER_PALETTE = [
    "crimson",
    "darkorange",
    "magenta",
    "teal",
    "purple",
    "olive",
    "saddlebrown",
    "dodgerblue",
]

PHASE_BADGE_COLORS = {
    "idle": "#607d8b",
    "gathering": "#2e7d32",
    "done": "#558b2f",
    "seeking": "#6a1b9a",
    "enclosing": "#1565c0",
    "herding": "#c62828",
    "speed_violation": "#b71c1c",
}


class VizPanel(ttk.Frame):
    """Centre panel hosting the simulation matplotlib canvas."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self._trail_len = 40
        self._atk_trails: list[deque] = []
        self._def_trails: list[deque] = []
        self._trail_lc: LineCollection | None = None
        self._phase_badge = None

        self.fig = Figure(figsize=(8, 7), dpi=100)
        self.ax = self.fig.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self)
        self.toolbar.update()
        self.toolbar.pack(fill=tk.X)

        self._show_labels = True
        self._show_trails = False

    def prepare_for_run(self, na: int, nd: int) -> None:
        self.ax.clear()
        self._atk_trails = [deque(maxlen=self._trail_len) for _ in range(na)]
        self._def_trails = [deque(maxlen=self._trail_len) for _ in range(nd)]
        self._trail_lc = None
        self._phase_badge = None

    def update_from_engine(
        self,
        engine: SimulationEngine,
        show_labels: bool,
        show_trails: bool,
    ) -> None:
        self._show_labels = show_labels
        self._show_trails = show_trails

        if engine.arts is None or engine.ra is None or engine.rd is None:
            return

        arts = engine.arts
        ra, rd = engine.ra, engine.rd
        s_state = engine.s_state

        self._apply_cluster_colors(arts, ra, rd, s_state)
        self._apply_label_visibility(arts, ra, rd)
        self._update_trails(engine.ax, ra, rd)
        self._update_phase_badge(engine.ax, engine.current_phase())

        self.canvas.draw_idle()

    def _apply_cluster_colors(self, arts, ra, rd, s_state) -> None:
        labels = getattr(s_state, "cluster_labels", None)
        teams = getattr(s_state, "teams", None)

        if labels is None or teams is None or len(np.unique(labels)) < 2:
            arts["att_sc"].set_facecolors(["crimson"] * len(ra))
            arts["att_sc"].set_edgecolors(["darkred"] * len(ra))
            arts["def_sc"].set_facecolors(["royalblue"] * len(rd))
            arts["def_sc"].set_edgecolors(["navy"] * len(rd))
            return

        atk_colors = []
        for i in range(len(ra)):
            cid = int(labels[i]) if labels[i] >= 0 else 0
            atk_colors.append(CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)])
        arts["att_sc"].set_facecolors(atk_colors)
        arts["att_sc"].set_edgecolors(atk_colors)

        # Defenders stay one colour after split (only attackers vary by cluster).
        arts["def_sc"].set_facecolors(["royalblue"] * len(rd))
        arts["def_sc"].set_edgecolors(["navy"] * len(rd))

    def _apply_label_visibility(self, arts, ra, rd) -> None:
        for i, lbl in enumerate(arts.get("atk_labels", [])):
            if i < len(ra):
                lbl.set_position((ra[i, 0] + 2, ra[i, 1] + 2))
                lbl.set_visible(self._show_labels)
        for j, lbl in enumerate(arts.get("def_labels", [])):
            if j < len(rd):
                lbl.set_position((rd[j, 0] + 2, rd[j, 1] + 2))
                lbl.set_visible(self._show_labels)

    def _update_trails(self, ax, ra, rd) -> None:
        for i, pos in enumerate(ra):
            if i < len(self._atk_trails):
                self._atk_trails[i].append(pos.copy())
        for j, pos in enumerate(rd):
            if j < len(self._def_trails):
                self._def_trails[j].append(pos.copy())

        if not self._show_trails:
            if self._trail_lc is not None:
                self._trail_lc.set_visible(False)
            return

        segments = []
        colors = []
        for trail in self._atk_trails:
            if len(trail) >= 2:
                pts = np.array(trail)
                segments.append(pts)
                colors.append((0.8, 0.1, 0.1, 0.35))
        for trail in self._def_trails:
            if len(trail) >= 2:
                pts = np.array(trail)
                segments.append(pts)
                colors.append((0.1, 0.3, 0.8, 0.35))

        if self._trail_lc is None:
            self._trail_lc = LineCollection([], linewidths=1.0, zorder=3)
            ax.add_collection(self._trail_lc)

        self._trail_lc.set_segments(segments)
        self._trail_lc.set_colors(colors)
        self._trail_lc.set_visible(True)

    def _update_phase_badge(self, ax, phase: str) -> None:
        label = phase.upper()
        color = PHASE_BADGE_COLORS.get(phase, "#455a64")

        if self._phase_badge is None:
            self._phase_badge = ax.text(
                0.98,
                0.03,
                label,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color="white",
                zorder=30,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=color, edgecolor="none", alpha=0.92),
            )
        else:
            self._phase_badge.set_text(label)
            self._phase_badge.get_bbox_patch().set_facecolor(color)
