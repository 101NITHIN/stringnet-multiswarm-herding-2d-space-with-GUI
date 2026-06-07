"""
gui_stats_panel.py — Live simulation statistics, end-of-run summary, auto-save to stats.txt.
"""
from __future__ import annotations

import threading
from datetime import datetime
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from simulation_controller import SimulationEngine

# Appended automatically when each simulation finishes (keeps history).
STATS_FILE = Path(__file__).resolve().parent / "stats.txt"


def format_stats_report(stats: dict) -> str:
    """Build a human-readable end-of-run report for UI and .txt export."""
    lines = [
        "StringNet Herding Simulation — Final Report",
        "=" * 52,
        "",
        "RUN SUMMARY",
        "-" * 52,
        f"Termination reason     : {stats.get('termination_reason', 'unknown')}",
        f"Final phase            : {stats.get('final_phase', stats.get('phase', '?')).upper()}",
        f"Tick number            : {stats.get('tick', 0)}",
        f"Total sim time (s)     : {stats.get('sim_time_s', 0.0):.4f}",
        "",
        "FORCES",
        "-" * 52,
        f"Total attackers        : {stats.get('total_attackers', 0)}",
        f"Total defenders        : {stats.get('total_defenders', 0)}",
        f"Clusters detected      : {stats.get('clusters_detected', stats.get('clusters', 0))}",
        f"Clusters fully enclosed: {stats.get('clusters_enclosing_complete', 0)}",
        "",
        "ATTACKERS",
        "-" * 52,
        f"Captured (total)       : {stats.get('attackers_captured', 0)}",
        f"  In safe area         : {stats.get('attackers_in_safe_area', 0)}",
        f"  Enclosed (ring done) : {stats.get('attackers_enclosed', 0)}",
        f"Still free             : {stats.get('attackers_free', 0)}",
        f"Breached protected area: {len(stats.get('attackers_breached_pa', []))}",
    ]

    safe_detail = stats.get("captured_safe_detail") or {}
    if safe_detail:
        ids_str = ", ".join(f"A{i}→{lbl}" for i, lbl in sorted(safe_detail.items()))
        lines.append(f"  Safe-area IDs        : {ids_str}")

    enc_ids = stats.get("captured_enclosed_ids") or []
    if enc_ids:
        lines.append(f"  Enclosed IDs         : {', '.join(f'A{i}' for i in enc_ids)}")

    pa_ids = stats.get("attackers_breached_pa") or []
    if pa_ids:
        lines.append(f"  PA breach IDs        : {', '.join(f'A{i}' for i in pa_ids)}")

    lines.extend([
        "",
        "DEFENDERS",
        "-" * 52,
        f"Lost (inside PA)       : {stats.get('defenders_lost', 0)}",
        f"Active                 : {stats.get('defenders_active', 0)}",
    ])

    lost_ids = stats.get("defenders_lost_ids") or []
    if lost_ids:
        lines.append(f"  Lost defender IDs    : {', '.join(f'D{j}' for j in lost_ids)}")

    lines.append("")
    return "\n".join(lines)


class StatsPanel(ttk.LabelFrame):
    """Bottom bar: live counters, end-of-run summary, and export."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, text="Statistics", padding=6)
        self._final_stats: dict | None = None

        self.tick_var = tk.StringVar(value="0")
        self.time_var = tk.StringVar(value="0.00 s")
        self.phase_var = tk.StringVar(value="IDLE")
        self.atk_var = tk.StringVar(value="0")
        self.def_var = tk.StringVar(value="0")
        self.cluster_var = tk.StringVar(value="0")
        self.captured_var = tk.StringVar(value="0")
        self.lost_var = tk.StringVar(value="0")
        self.status_var = tk.StringVar(value="Ready")

        grid = ttk.Frame(self)
        grid.pack(fill=tk.X, expand=True)

        fields = [
            ("Tick:", self.tick_var),
            ("Sim time:", self.time_var),
            ("Phase:", self.phase_var),
            ("Attackers:", self.atk_var),
            ("Defenders:", self.def_var),
            ("Clusters:", self.cluster_var),
            ("Captured:", self.captured_var),
            ("Def. lost:", self.lost_var),
        ]
        for col, (label, var) in enumerate(fields):
            row, col_pair = divmod(col, 4)
            ttk.Label(grid, text=label).grid(row=row, column=col_pair * 2, sticky="w", padx=(0, 4))
            ttk.Label(grid, textvariable=var, width=10).grid(
                row=row, column=col_pair * 2 + 1, sticky="w", padx=(0, 12)
            )

        ttk.Label(self, textvariable=self.status_var).pack(anchor="w", pady=(6, 2))

        summary_frame = ttk.LabelFrame(self, text="End-of-Run Summary", padding=4)
        summary_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        self._summary_text = tk.Text(
            summary_frame,
            height=10,
            wrap=tk.WORD,
            font=("Consolas", 9),
            state=tk.DISABLED,
            background="#f8f8f8",
        )
        summary_scroll = ttk.Scrollbar(summary_frame, command=self._summary_text.yview)
        self._summary_text.configure(yscrollcommand=summary_scroll.set)
        self._summary_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        summary_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self._set_summary_text("Run a simulation to see the end-of-run report here.")

        ttk.Label(
            self,
            text=f"Appended to: {STATS_FILE}",
            font=("TkDefaultFont", 8),
            foreground="gray",
        ).pack(anchor="w", pady=(4, 0))

    def _set_summary_text(self, text: str) -> None:
        self._summary_text.configure(state=tk.NORMAL)
        self._summary_text.delete("1.0", tk.END)
        self._summary_text.insert(tk.END, text)
        self._summary_text.configure(state=tk.DISABLED)

    def update_live(self, engine: SimulationEngine) -> None:
        import config as cfg

        live = engine.gather_stats(reason="running")
        self.tick_var.set(str(engine.frame_n))
        self.time_var.set(f"{engine.sim_time():.2f} s")
        self.phase_var.set(engine.current_phase().upper())
        self.atk_var.set(str(cfg.Na))
        self.def_var.set(str(cfg.Nd))
        self.cluster_var.set(str(engine.cluster_count()))
        self.captured_var.set(str(live["attackers_captured"]))
        self.lost_var.set(str(live["defenders_lost"]))

    def set_final(self, engine: SimulationEngine, reason: str = "stopped") -> None:
        self._final_stats = engine.final_stats(reason=reason)
        s = self._final_stats
        report = format_stats_report(self._final_stats)
        self.update_live(engine)
        self._set_summary_text(report)
        self._auto_save_report(report)
        self.status_var.set(
            f"Finished ({reason}) — "
            f"captured {s['attackers_captured']}/{s['total_attackers']} attackers, "
            f"{s['defenders_lost']} defenders lost — appended to stats.txt"
        )

    def reset_for_run(self) -> None:
        self._final_stats = None
        self.status_var.set("Running…")
        self._set_summary_text("Simulation in progress…")

    def _auto_save_report(self, report: str) -> None:
        """Append stats to stats.txt in the project folder (non-blocking)."""
        path = STATS_FILE
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        block = f"\n{'#' * 52}\nRun logged: {stamp}\n{'#' * 52}\n\n{report}\n"

        def worker() -> None:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(block)

        threading.Thread(target=worker, daemon=True).start()
