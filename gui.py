#!/usr/bin/env python3

"""

gui.py — StringNet Herding Simulation GUI entry point.



Launch: python gui.py

"""

from __future__ import annotations



import logging

import sys

import tkinter as tk

from tkinter import messagebox, ttk

from typing import Any, Callable



if hasattr(sys.stdout, "reconfigure"):

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")



from clustering_adapters import patch_seeking_module, set_clustering_method

from gui_config_panel import ConfigPanel, ParamPanel

from gui_stats_panel import StatsPanel

from gui_viz_panel import VizPanel

from gui_params import snapshot_defaults

from runtime_config import apply_gui_settings, sync_runtime_config

from simulation_controller import SimulationEngine



logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

logger = logging.getLogger(__name__)



snapshot_defaults()





class HerdingApp:

    def __init__(self) -> None:

        self.root = tk.Tk()

        self.root.title("StringNet Herding Simulation")

        self.root.geometry("1400x900")

        self.root.minsize(1100, 700)



        self.engine: SimulationEngine | None = None

        self._timer_id: str | None = None

        self._positions: tuple | None = None



        self._build_layout()

        self._wire_callbacks()



    def _build_layout(self) -> None:

        main = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)

        main.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)



        left = ttk.Frame(main, width=280)

        centre = ttk.Frame(main)

        right = ttk.Frame(main, width=260)



        main.add(left, weight=0)

        main.add(centre, weight=3)

        main.add(right, weight=0)



        self.config_panel = ConfigPanel(left, on_change=self._on_algo_selected)

        self.config_panel.pack(fill=tk.BOTH, expand=True)



        btn_frame = ttk.Frame(left)

        btn_frame.pack(fill=tk.X, pady=(8, 0))

        self.run_btn = ttk.Button(btn_frame, text="Run", command=self.start_simulation)

        self.run_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.stop_btn = ttk.Button(

            btn_frame, text="Stop", command=self.stop_simulation, state=tk.DISABLED

        )

        self.stop_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)



        self.viz_panel = VizPanel(centre)

        self.viz_panel.pack(fill=tk.BOTH, expand=True)



        self.param_panel = ParamPanel(

            right,

            on_algo_change=self._on_algo_selected,

            on_reset=self._on_params_reset,

        )

        self.param_panel.pack(fill=tk.BOTH, expand=True)



        self.stats_panel = StatsPanel(self.root)

        self.stats_panel.pack(fill=tk.X, padx=6, pady=(0, 6))



    def _wire_callbacks(self) -> None:

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.config_panel.set_viz_toggle_callback(self._refresh_viz_if_running)



    def _on_main(self, fn: Callable[..., Any], *args, **kwargs) -> None:

        """Schedule UI work on the Tk main thread."""

        self.root.after(0, lambda: fn(*args, **kwargs))



    def _on_algo_selected(self) -> None:

        self.param_panel.set_algorithm(self.config_panel.algo_var.get())



    def _on_params_reset(self, defaults: dict) -> None:

        if "Na" in defaults and "Nd" in defaults:

            self.config_panel.sync_agent_counts(int(defaults["Na"]), int(defaults["Nd"]))



    def _refresh_viz_if_running(self) -> None:

        if self.engine is None or not self.engine.running:

            return

        self.viz_panel.update_from_engine(

            self.engine,

            show_labels=self.config_panel.show_labels_var.get(),

            show_trails=self.config_panel.show_trails_var.get(),

        )



    def start_simulation(self) -> None:

        err = self.config_panel.validate_inputs()

        if err:

            messagebox.showerror("Invalid configuration", err)

            return



        if self._timer_id is not None:

            self.stop_simulation()



        self.config_panel.apply_config()

        self.param_panel.apply_to_config()



        set_clustering_method(self.config_panel.get_clustering_method())

        patch_seeking_module()



        self.run_btn.config(state=tk.DISABLED)

        self.stop_btn.config(state=tk.NORMAL)

        self.stats_panel.status_var.set("Loading positions…")



        def on_loaded(ra, va, rd, vd, warnings) -> None:

            self._on_main(self._handle_positions_loaded, ra, va, rd, vd, warnings)



        def on_error(msg: str) -> None:

            self._on_main(self._handle_positions_error, msg)



        self.config_panel.load_positions_async(on_loaded, on_error)



    def _handle_positions_error(self, msg: str) -> None:

        self.run_btn.config(state=tk.NORMAL)

        self.stop_btn.config(state=tk.DISABLED)

        messagebox.showerror("Position load error", msg)

        self.stats_panel.status_var.set("Ready")



    def _handle_positions_loaded(self, ra, va, rd, vd, warnings) -> None:

        for w in warnings:

            logger.warning(w)

        if warnings:

            messagebox.showwarning("Position load", "\n".join(warnings))



        na, nd = self.config_panel.get_na(), self.config_panel.get_nd()
        self.param_panel.apply_to_config()
        apply_gui_settings(na, nd)
        sync_runtime_config()



        self._positions = (ra, va, rd, vd)

        self._begin_engine(ra, va, rd, vd)



    def _begin_engine(self, ra, va, rd, vd) -> None:

        self.viz_panel.prepare_for_run(len(ra), len(rd))

        self.engine = SimulationEngine()

        self.engine.reset(

            ra,

            va,

            rd,

            vd,

            phase_mode=self.config_panel.get_phase_mode(),

            time_limit_s=self.config_panel.get_time_limit(),

            fig=self.viz_panel.fig,

            ax=self.viz_panel.ax,

        )



        self.viz_panel.update_from_engine(

            self.engine,

            show_labels=self.config_panel.show_labels_var.get(),

            show_trails=self.config_panel.show_trails_var.get(),

        )

        self.stats_panel.update_live(self.engine)

        self.stats_panel.reset_for_run()

        self._schedule_tick()



    def _schedule_tick(self) -> None:

        import config as cfg



        interval_ms = max(1, int(cfg.dt * 1000))

        self._timer_id = self.root.after(interval_ms, self._tick)



    def _tick(self) -> None:

        if self.engine is None or not self.engine.running:

            return



        continuing = self.engine.step()

        self.viz_panel.update_from_engine(

            self.engine,

            show_labels=self.config_panel.show_labels_var.get(),

            show_trails=self.config_panel.show_trails_var.get(),

        )

        self.stats_panel.update_live(self.engine)



        if not continuing:

            reason = (

                "time limit"

                if (

                    self.engine.time_limit_s is not None

                    and self.engine.sim_time() >= self.engine.time_limit_s

                )

                else "stopped"

            )

            self._finish_simulation(reason)

            return



        self._schedule_tick()



    def stop_simulation(self) -> None:

        if self._timer_id is not None:

            self.root.after_cancel(self._timer_id)

            self._timer_id = None

        if self.engine is not None and self.engine.running:

            self.engine.stop()

            self._finish_simulation("user stop")

        elif self.engine is not None:

            self._finish_simulation("user stop")



    def _finish_simulation(self, reason: str) -> None:

        if self._timer_id is not None:

            self.root.after_cancel(self._timer_id)

            self._timer_id = None

        if self.engine is not None:

            self.stats_panel.set_final(self.engine, reason=reason)

            self.viz_panel.update_from_engine(

                self.engine,

                show_labels=self.config_panel.show_labels_var.get(),

                show_trails=self.config_panel.show_trails_var.get(),

            )

        self.run_btn.config(state=tk.NORMAL)

        self.stop_btn.config(state=tk.DISABLED)



    def _on_close(self) -> None:

        self.stop_simulation()

        self.root.destroy()



    def run(self) -> None:

        self.root.mainloop()





def main() -> None:

    app = HerdingApp()

    app.run()





if __name__ == "__main__":

    main()

