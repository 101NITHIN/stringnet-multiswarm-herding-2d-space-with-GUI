"""
simulation_controller.py — Resettable simulation engine for GUI and headless reuse.

Mirrors main.py animate() logic without importing main (avoids module-level side effects).
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from attacker_dynamics import compute_attacker_controls, reset_evasion_flags
from defender_dynamics import compute_defender_idle_controls
import config
from config import Na, Nd, C_D, dt, speed_violation_msg
from gather_state import GatheringState
from seeking_state import SeekingState
from gathering import GatheringInfeasible, check_gather_trigger, init_gathering, update_gathering
from seeking import init_seeking, update_seeking
from visualization import build_figure, update_artists

PhaseMode = Literal["full", "seeking_only", "enclosing_only"]


def step_agents(r: np.ndarray, v: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    drag = C_D * np.linalg.norm(v, axis=1, keepdims=True) * v
    v_new = v + (u - drag) * dt
    return r + v_new * dt, v_new


def generate_default_positions() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(42)
    cluster_center = np.array([260.0, 180.0], dtype=float)
    ra = cluster_center + np.random.uniform(-25.0, 25.0, size=(config.Na, 2))

    rd_list = []
    columns = int(np.ceil(np.sqrt(config.Nd)))
    for j in range(config.Nd):
        row = j // columns
        col = j % columns
        rd_list.append([-20.0 + col * 4.0, -20.0 + row * 4.0])
    rd = np.array(rd_list, dtype=float)
    return ra, np.zeros((config.Na, 2)), rd, np.zeros((config.Nd, 2))


class SimulationEngine:
    """One simulation run: state, figure artists, and per-frame step()."""

    def __init__(self) -> None:
        self.ra: np.ndarray | None = None
        self.va: np.ndarray | None = None
        self.rd: np.ndarray | None = None
        self.vd: np.ndarray | None = None
        self.state = GatheringState()
        self.s_state = SeekingState()
        self.frame_n = 0
        self.paused = False
        self.running = False
        self.phase_mode: PhaseMode = "full"
        self.time_limit_s: float | None = None
        self.fig = None
        self.ax = None
        self.arts: dict | None = None
        self._defenders_started_in_pa: set[int] = set()

    def reset(
        self,
        ra: np.ndarray,
        va: np.ndarray,
        rd: np.ndarray,
        vd: np.ndarray,
        phase_mode: PhaseMode = "full",
        time_limit_s: float | None = None,
        fig=None,
        ax=None,
    ) -> None:
        self.ra = np.array(ra, dtype=float)
        self.va = np.array(va, dtype=float)
        self.rd = np.array(rd, dtype=float)
        self.vd = np.array(vd, dtype=float)
        self.state = GatheringState()
        self.s_state = SeekingState()
        self.frame_n = 0
        self.paused = False
        self.running = True
        self.phase_mode = phase_mode
        self.time_limit_s = time_limit_s

        reset_evasion_flags()
        self._defenders_started_in_pa = set(self._defender_indices_inside_pa())

        if fig is not None and ax is not None:
            self.fig, self.ax, self.arts, _ = build_figure(
                fig=fig,
                ax=ax,
                embed=True,
                na=config.Na,
                nd=config.Nd,
            )
        else:
            self.fig, self.ax, self.arts, _ = build_figure(
                embed=False,
                na=config.Na,
                nd=config.Nd,
            )

        self._bootstrap_phase_mode()
        self._draw_frame()

    def _draw_frame(self) -> None:
        if self.arts is None or self.ra is None or self.rd is None:
            return
        update_artists(self.arts, self.ra, self.rd, self.state, self.frame_n, self.s_state)

    def _bootstrap_phase_mode(self) -> None:
        if self.phase_mode == "full":
            return

        assert self.ra is not None and self.rd is not None
        assert self.va is not None and self.vd is not None

        try:
            init_gathering(self.rd, self.vd, self.ra, self.va, self.state)
        except GatheringInfeasible as exc:
            print(f"\n[SPEED VIOLATION]\n{exc}\n{speed_violation_msg()}\n")
            self.state.phase = "speed_violation"
            return

        if self.phase_mode == "seeking_only":
            self.state.phase = "done"
            init_seeking(self.rd, self.vd, self.ra, self.va, self.state, self.s_state)
            self.state.phase = "seeking"
        elif self.phase_mode == "enclosing_only":
            from enclosing import setup_single_swarm_enclosing

            self.s_state.triggered = True
            setup_single_swarm_enclosing(self.rd, self.ra, self.s_state)
            self.state.phase = "enclosing"

    def sim_time(self) -> float:
        return self.frame_n * dt

    def current_phase(self) -> str:
        if self.state.phase in ("seeking", "enclosing", "herding"):
            return self.state.phase
        return self.state.phase

    def cluster_count(self) -> int:
        count = int(getattr(self.s_state, "cluster_count", 0) or 0)
        if count == 0 and self.state.phase in ("enclosing", "herding"):
            return 1
        return count

    def step(self) -> bool:
        """Advance one frame. Returns False when simulation should stop."""
        if not self.running or self.paused:
            return self.running

        if self.time_limit_s is not None and self.sim_time() >= self.time_limit_s:
            self.running = False
            return False

        ra, va, rd, vd = self.ra, self.va, self.rd, self.vd
        assert ra is not None and va is not None and rd is not None and vd is not None

        f = self.frame_n
        n_atk, n_def = len(ra), len(rd)
        ua = np.zeros((n_atk, 2))
        ud = np.zeros((n_def, 2))

        if self.state.phase == "idle" and self.phase_mode == "full":
            ua = compute_attacker_controls(ra, va, rd, suppress_lateral=True)
            ud = compute_defender_idle_controls(rd, vd)
            if check_gather_trigger(ra):
                try:
                    init_gathering(rd, vd, ra, va, self.state)
                except GatheringInfeasible as exc:
                    print(f"\n[SPEED VIOLATION]\n{exc}\n{speed_violation_msg()}\n")
                    self.state.phase = "speed_violation"

        elif self.state.phase == "gathering" and self.phase_mode == "full":
            ua = compute_attacker_controls(ra, va, rd, suppress_lateral=True)
            ud = update_gathering(rd, vd, ra, va, self.state)
            if self.state.phase == "done" and not self.s_state.triggered:
                init_seeking(rd, vd, ra, va, self.state, self.s_state)
                self.state.phase = "seeking"

        elif self.state.phase == "seeking" and self.phase_mode != "enclosing_only":
            ud = update_seeking(rd, vd, ra, va, self.s_state)
            ua = compute_attacker_controls(
                ra, va, rd,
                slot_order=self.s_state.slot_order,
                seek_frames=self.s_state.seek_frames,
            )
            if self.s_state.phase == "enclosing":
                self.state.phase = "enclosing"

        if self.state.phase == "enclosing":
            from enclosing import init_enclosing, update_enclosing

            if not getattr(self.s_state.enclosing_state, "initialized", False):
                init_enclosing(ra, rd, self.s_state)
                reset_evasion_flags()

            ua = compute_attacker_controls(ra, va, rd, slot_order=None, suppress_lateral=True)
            ud = update_enclosing(rd, vd, ra, va, self.s_state)

            if self.s_state.phase == "herding":
                self.state.phase = "herding"

        elif self.state.phase == "herding":
            from enclosing import update_herding

            ua = compute_attacker_controls(ra, va, rd, slot_order=None, suppress_lateral=True)
            ud = update_herding(rd, vd, ra, va, self.s_state)

        elif self.state.phase == "speed_violation":
            update_artists(self.arts, ra, rd, self.state, f, self.s_state)
            self.running = False
            return False

        self.ra, self.va = step_agents(ra, va, ua)
        self.rd, self.vd = step_agents(rd, vd, ud)
        self.frame_n += 1
        update_artists(self.arts, self.ra, self.rd, self.state, f, self.s_state)
        return True

    def stop(self) -> None:
        self.running = False

    def _attackers_in_safe_areas(self) -> dict[int, str]:
        """Map attacker index -> safe-area label for attackers inside S_m."""
        if self.ra is None:
            return {}

        from config import SAFE_AREAS, SA_LABELS, rho_sa

        result: dict[int, str] = {}
        for i, pos in enumerate(self.ra):
            for sid, spos in SAFE_AREAS.items():
                if float(np.linalg.norm(pos - spos)) <= rho_sa:
                    result[i] = SA_LABELS[sid]
                    break
        return result

    def _attackers_enclosed(self) -> set[int]:
        """Attackers in clusters whose enclosing ring is complete."""
        if self.ra is None:
            return set()

        enclosed: set[int] = set()
        e_state = getattr(self.s_state, "enclosing_state", None)
        labels = getattr(self.s_state, "cluster_labels", None)
        if e_state is None or labels is None:
            return enclosed

        for cid, done in getattr(e_state, "cluster_complete", {}).items():
            if done:
                for i in np.where(labels == cid)[0]:
                    enclosed.add(int(i))
        return enclosed

    def _attackers_in_pa(self) -> list[int]:
        """Attackers that breached the protected area (mission failure)."""
        if self.ra is None:
            return []

        from config import rpa, rho_pa

        breached = []
        for i, pos in enumerate(self.ra):
            if float(np.linalg.norm(pos - rpa)) <= rho_pa:
                breached.append(i)
        return breached

    def _defender_indices_inside_pa(self) -> list[int]:
        if self.rd is None:
            return []

        from config import rpa, rho_pa

        return [
            j for j, pos in enumerate(self.rd)
            if float(np.linalg.norm(pos - rpa)) <= rho_pa
        ]

    def _defenders_lost(self) -> list[int]:
        """Defenders that entered the protected area after the run started."""
        now_in_pa = set(self._defender_indices_inside_pa())
        return sorted(now_in_pa - self._defenders_started_in_pa)

    def count_captured_attackers(self) -> int:
        safe = set(self._attackers_in_safe_areas())
        enclosed = self._attackers_enclosed()
        return len(safe | enclosed)

    def gather_stats(self, reason: str = "stopped") -> dict:
        n_atk = len(self.ra) if self.ra is not None else config.Na
        n_def = len(self.rd) if self.rd is not None else config.Nd

        safe_map = self._attackers_in_safe_areas()
        enclosed = self._attackers_enclosed()
        captured_all = set(safe_map) | enclosed
        enclosed_only = enclosed - set(safe_map)
        defenders_lost = self._defenders_lost()
        attackers_in_pa = self._attackers_in_pa()

        e_state = getattr(self.s_state, "enclosing_state", None)
        clusters_complete = 0
        if e_state is not None:
            clusters_complete = sum(
                1 for done in getattr(e_state, "cluster_complete", {}).values() if done
            )

        return {
            "termination_reason": reason,
            "tick": self.frame_n,
            "sim_time_s": self.sim_time(),
            "final_phase": self.current_phase(),
            "total_attackers": n_atk,
            "total_defenders": n_def,
            "attackers_captured": len(captured_all),
            "attackers_free": n_atk - len(captured_all),
            "attackers_in_safe_area": len(safe_map),
            "attackers_enclosed": len(enclosed_only),
            "captured_safe_ids": sorted(safe_map),
            "captured_enclosed_ids": sorted(enclosed_only),
            "captured_safe_detail": {i: safe_map[i] for i in sorted(safe_map)},
            "attackers_breached_pa": attackers_in_pa,
            "defenders_lost": len(defenders_lost),
            "defenders_lost_ids": defenders_lost,
            "defenders_active": n_def - len(defenders_lost),
            "clusters_detected": self.cluster_count(),
            "clusters_enclosing_complete": clusters_complete,
            # Legacy keys used by older GUI code paths
            "phase": self.current_phase(),
            "active_attackers": n_atk,
            "active_defenders": n_def,
            "clusters": self.cluster_count(),
            "captured_attackers": len(captured_all),
        }

    def final_stats(self, reason: str = "stopped") -> dict:
        return self.gather_stats(reason=reason)
