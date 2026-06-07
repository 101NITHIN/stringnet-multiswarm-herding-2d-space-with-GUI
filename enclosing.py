"""
enclosing.py — Paper-Exact Multi-Swarm Enclosing Controller
"""

from __future__ import annotations

import numpy as np

from config import (
    Nd, dt, C_D,
    u_max_goal, u_max_inter,
    FORMATION_SPACING,
    K_v, alpha_gain,
    SEEK_U_S1_D, SEEK_U_S2_D,
    ENCLOSING_TOL, ENCLOSING_MARGIN,
    zeta_ij, mu_ij, R_bar_ij, W_R_lo, W_R_hi,
    R_hard_def, HARD_DEF_GAIN,
    SAFE_AREAS, SA_LABELS,
)
from seeking_state import SeekingState
from enclosing_state import EnclosingState


# ═════════════════════════════════════════════════════════════════════════════
# GEOMETRY & MATH HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _rho_sn_cap(n_def: int) -> float:
    return (R_bar_ij * 0.95) / (2.0 * np.sin(np.pi / max(n_def, 3)))

def _sat(v: np.ndarray, limit: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v * (limit / n) if n > limit else v.copy()

def _sig_alpha(z: np.ndarray, alpha: float) -> np.ndarray:
    n = np.linalg.norm(z)
    if n < 1e-9:
        return np.zeros(2)
    return z / (n ** (1.0 - alpha))

def _compute_open_slots(r_ac_k, theta_star, n_def, rho_sn):
    slots = np.zeros((n_def, 2))
    denom = max(n_def - 1, 1)
    for l_idx in range(n_def):
        l = l_idx + 1
        theta_l = theta_star + np.pi / 2.0 + np.pi * (l - 1) / denom
        slots[l_idx] = r_ac_k + rho_sn * np.array([np.cos(theta_l), np.sin(theta_l)])
    return slots

def _compute_closed_slots(r_ac_k, theta_star, n_def, rho_sn):
    slots = np.zeros((n_def, 2))
    for l_idx in range(n_def):
        l = l_idx + 1
        theta_l = theta_star + np.pi * (2 * l - 1) / n_def
        slots[l_idx] = r_ac_k + rho_sn * np.array([np.cos(theta_l), np.sin(theta_l)])
    return slots

def _compute_rho_sn(ra_team, r_ac_k, n_def, prev_rho):
    n_atk = len(ra_team)
    rho_bar_ack = float(np.max(np.linalg.norm(ra_team - r_ac_k, axis=1))) if n_atk > 1 else FORMATION_SPACING
    
    apothem_factor = 1.0 / np.cos(np.pi / max(n_def, 3))
    rho_required = (rho_bar_ack + ENCLOSING_TOL + ENCLOSING_MARGIN) * apothem_factor
    
    floor = prev_rho * 0.85
    cap = _rho_sn_cap(n_def)
    return float(np.clip(max(floor, rho_required), 0.0, cap))

def _assign_attackers_to_team_static(cid, cluster_labels, ra, def_center, n_teams):
    if cluster_labels is not None:
        assigned_idx = np.where(cluster_labels == cid)[0]
        if len(assigned_idx) > 0:
            return assigned_idx
    quota = max(1, int(np.floor(len(ra) / n_teams)))
    dists = np.linalg.norm(ra - def_center, axis=1)
    return np.argsort(dists)[:quota]


# ═════════════════════════════════════════════════════════════════════════════
# CONTROLLERS & CHECKS
# ═════════════════════════════════════════════════════════════════════════════

def _tracking_law(pos, vel, goal, slot_vel):
    r_tilde = pos - goal
    v_tilde = vel - slot_vel
    coeff = 1.0 / max(K_v * (2.0 - alpha_gain), 1e-9)
    p_dj  = r_tilde + coeff * _sig_alpha(v_tilde, 2.0 - alpha_gain)
    u_s1 = _sat(-K_v * _sig_alpha(p_dj, alpha_gain), SEEK_U_S1_D)
    drag = C_D * np.linalg.norm(vel) * vel
    u_s2 = _sat(-K_v * _sig_alpha(v_tilde, alpha_gain) + drag, SEEK_U_S2_D)
    return u_s1 + u_s2

def _inter_agent_force(pos_j, vel_j, pos_k, vel_k):
    r_vec = pos_j - pos_k
    R = float(np.linalg.norm(r_vec))
    if R < 1e-6 or R > R_bar_ij:
        return np.zeros(2)
    r_hat = r_vec / R
    dW_dR = mu_ij * (R - (W_R_lo + W_R_hi) / 2.0)
    f_pot  = -dW_dR * r_hat
    f_damp = -zeta_ij * (vel_j - vel_k)
    f_hard = (HARD_DEF_GAIN * (R_hard_def - R) * r_hat if R < R_hard_def else np.zeros(2))
    return _sat(f_pot + f_damp + f_hard, u_max_inter)

def _check_open_complete(rd_team_sorted, goals):
    tip_tol     = ENCLOSING_TOL * 2.5
    tip_1_err   = np.linalg.norm(rd_team_sorted[0]  - goals[0])
    tip_end_err = np.linalg.norm(rd_team_sorted[-1] - goals[-1])
    return tip_1_err < tip_tol and tip_end_err < tip_tol

def _check_closed_complete(rd_team_sorted, goals):
    errors = np.linalg.norm(rd_team_sorted - goals, axis=1)
    return float(errors.max()) < ENCLOSING_TOL

def _check_containment(ra_team, r_ac_k, rho_sn):
    if len(ra_team) == 0:
        return True
    dists = np.linalg.norm(ra_team - r_ac_k, axis=1)
    return bool(np.max(dists) <= rho_sn)


# ═════════════════════════════════════════════════════════════════════════════
# INITIALIZATION
# ═════════════════════════════════════════════════════════════════════════════

def setup_single_swarm_enclosing(
    rd: np.ndarray,
    ra: np.ndarray,
    s_state: SeekingState,
) -> None:
    """Prepare single-team enclosing when seeking completes without a DBSCAN split."""
    n_atk = len(ra)
    n_def = len(rd)

    s_state.cluster_labels = np.zeros(n_atk, dtype=int)
    s_state.cluster_count = 1
    s_state.teams = {0: list(range(n_def))}
    s_state.dbscan_done = False

    r_ac = ra.mean(axis=0)
    r_df = rd.mean(axis=0)
    diff = r_ac - r_df
    phi0 = float(np.arctan2(diff[1], diff[0]))

    s_state.sub_team_states = {
        0: {
            "r_df": r_df.copy(),
            "v_df": np.zeros(2),
            "phi": phi0,
            "phi_dot": 0.0,
            "theta_df_star": phi0,
        }
    }
    s_state.enclosing_state = EnclosingState()
    s_state.phase = "enclosing"


def init_enclosing(ra: np.ndarray, rd: np.ndarray, s_state: SeekingState) -> None:
    e_state  = s_state.enclosing_state
    n_teams  = max(1, len(s_state.teams))

    print("\n=== ENCLOSING PHASE INITIALIZED ===")

    for cid, raw_def_indices in s_state.teams.items():
        n_def      = len(raw_def_indices)
        def_center = rd[raw_def_indices].mean(axis=0)

        atk_idx = _assign_attackers_to_team_static(cid, s_state.cluster_labels, ra, def_center, n_teams)
        st = s_state.sub_team_states[cid]
        st['assigned_attackers'] = atk_idx

        ra_team = ra[atk_idx]
        r_ac_k  = ra_team.mean(axis=0)

        if len(ra_team) > 0 and def_center is not None:
            face_vec = r_ac_k - def_center
            if np.linalg.norm(face_vec) > 0.5:
                st['theta_df_star'] = float(np.arctan2(face_vec[1], face_vec[0]))

        rho_bar_ack = float(np.max(np.linalg.norm(ra_team - r_ac_k, axis=1))) if len(ra_team) > 1 else FORMATION_SPACING
        apothem_factor = 1.0 / np.cos(np.pi / max(n_def, 3))
        
        paper_rho = (rho_bar_ack + ENCLOSING_TOL + ENCLOSING_MARGIN) * apothem_factor
        def_dist = float(np.linalg.norm(def_center - r_ac_k))
        rho_sn_init = max(paper_rho, def_dist * 0.85)
        rho_sn_init = min(rho_sn_init, _rho_sn_cap(n_def))

        e_state.cluster_centers[cid]  = r_ac_k.copy()
        e_state.cluster_radii[cid]    = rho_sn_init
        e_state.cluster_stage[cid]    = 'open_semi'
        e_state.cluster_complete[cid] = False

        e_state.cluster_frozen_radii  = getattr(e_state, 'cluster_frozen_radii', {})
        e_state.cluster_frozen_radii[cid] = None

        print(f"  Sub-team {cid}: n_def={n_def}  rho_sn={rho_sn_init:.2f}  r_ac_k={r_ac_k.round(1)}")

    e_state.initialized = True
    print("===================================\n")


# ═════════════════════════════════════════════════════════════════════════════
# UPDATE ENCLOSING
# ═════════════════════════════════════════════════════════════════════════════

def update_enclosing(rd, vd, ra, va, s_state) -> np.ndarray:
    e_state = s_state.enclosing_state
    ud = np.zeros((Nd, 2))
    all_teams_complete = True

    if not hasattr(e_state, 'cluster_frozen_radii'):
        e_state.cluster_frozen_radii = {cid: None for cid in s_state.teams}

    if s_state.slot_order is None:
        order_lookup = {}
    else:
        order_lookup = {int(def_id): idx for idx, def_id in enumerate(s_state.slot_order)}

    for cid, raw_def_indices in s_state.teams.items():
        sorted_def_indices = sorted(raw_def_indices, key=lambda x: order_lookup.get(x, x))
        n_def = len(sorted_def_indices)

        st = s_state.sub_team_states[cid]
        if 'assigned_attackers' not in st:
            def_center = rd[sorted_def_indices].mean(axis=0)
            st['assigned_attackers'] = _assign_attackers_to_team_static(
                cid, s_state.cluster_labels, ra, def_center, max(1, len(s_state.teams))
            )

        atk_idx = st['assigned_attackers']
        ra_team = ra[atk_idx]
        va_team = va[atk_idx]

        r_ac_k  = ra_team.mean(axis=0)
        v_ac_k  = va_team.mean(axis=0)
        stage = e_state.cluster_stage[cid]

        if stage == 'open_semi':
            prev_rho = e_state.cluster_radii.get(cid, 20.0)
            rho_sn   = _compute_rho_sn(ra_team, r_ac_k, n_def, prev_rho)
            e_state.cluster_radii[cid] = rho_sn
        else:
            frozen = e_state.cluster_frozen_radii.get(cid)
            if frozen is None:
                frozen = e_state.cluster_radii[cid]
                e_state.cluster_frozen_radii[cid] = frozen
                print(f"[ENCLOSING] Sub-team {cid}: ring radius FROZEN at {frozen:.2f} m")
            rho_sn = frozen

        e_state.cluster_centers[cid] = r_ac_k.copy()
        theta_star = float(st['theta_df_star'])
        rd_team_sorted = rd[sorted_def_indices]

        if stage == 'open_semi':
            goals = _compute_open_slots(r_ac_k, theta_star, n_def, rho_sn)
        else:
            goals = _compute_closed_slots(r_ac_k, theta_star, n_def, rho_sn)

        if n_def > 1:
            tangent_vector = goals[-1] - goals[0]
            chain_vector   = rd[sorted_def_indices[-1]] - rd[sorted_def_indices[0]]
            if np.dot(tangent_vector, chain_vector) < 0:
                goals = goals[::-1]

        if stage == 'open_semi':
            tips_ready = _check_open_complete(rd_team_sorted, goals)
            attackers_inside = _check_containment(ra_team, r_ac_k, rho_sn)

            if tips_ready and attackers_inside:
                e_state.cluster_stage[cid] = 'closed_circle'
                stage = 'closed_circle'
                e_state.cluster_frozen_radii[cid] = rho_sn
                print(f"[PAPER III-C] Sub-team {cid}: F^eop -> F^ecl | radius FROZEN at {rho_sn:.2f} m")

                goals = _compute_closed_slots(r_ac_k, theta_star, n_def, rho_sn)
                if n_def > 1:
                    tangent_vector = goals[-1] - goals[0]
                    if np.dot(tangent_vector, chain_vector) < 0:
                        goals = goals[::-1]
        else:
            if _check_closed_complete(rd_team_sorted, goals) and _check_containment(ra_team, r_ac_k, rho_sn):
                if not e_state.cluster_complete[cid]:
                    e_state.cluster_complete[cid] = True
                    print(f"[ENCLOSING] Sub-team {cid}: closed ring achieved. Holding position.")

        e_state.cluster_goals[cid] = goals

        if not e_state.cluster_complete[cid]:
            all_teams_complete = False

        for local_idx, j in enumerate(sorted_def_indices):
            goal_l  = goals[local_idx]
            u_track = _tracking_law(rd[j], vd[j], goal_l, v_ac_k)
            u_inter = np.zeros(2)
            for j2 in sorted_def_indices:
                if j2 != j:
                    u_inter += _inter_agent_force(rd[j], vd[j], rd[j2], vd[j2])
            ud[j] = _sat(u_track + u_inter, u_max_goal)

    if all_teams_complete and s_state.phase != 'herding':
        e_state.assigned_sa = {}
        for c_id in s_state.teams.keys():
            center_pos = e_state.cluster_centers[c_id]
            best_sa = min(SAFE_AREAS.keys(), key=lambda m: float(np.linalg.norm(center_pos - SAFE_AREAS[m])))
            e_state.assigned_sa[c_id] = best_sa
            print(f"[HERDING TARGET] Sub-team {c_id} assigned to closest {SA_LABELS[best_sa]} at {SAFE_AREAS[best_sa]}")

        s_state.phase = "herding"
        print("\n[PHASE] All sub-swarms enclosed. Closed-StringNets formed. -> Herding phase.\n")

    e_state.enc_frames += 1
    return ud


# ═════════════════════════════════════════════════════════════════════════════
# UPDATE HERDING
# ═════════════════════════════════════════════════════════════════════════════

def update_herding(rd, vd, ra, va, s_state) -> np.ndarray:
    e_state = s_state.enclosing_state
    ud = np.zeros((Nd, 2))

    if s_state.slot_order is None:
        order_lookup = {}
    else:
        order_lookup = {int(def_id): idx for idx, def_id in enumerate(s_state.slot_order)}

    for cid, raw_def_indices in s_state.teams.items():
        sorted_def_indices = sorted(raw_def_indices, key=lambda x: order_lookup.get(x, x))
        n_def = len(sorted_def_indices)

        rho_sn_fixed = e_state.cluster_frozen_radii[cid]
        sa_idx = e_state.assigned_sa[cid]
        sa_target = SAFE_AREAS[sa_idx]
        
        current_center = e_state.cluster_centers[cid]
        dir_to_sa = sa_target - current_center
        dist_to_sa = np.linalg.norm(dir_to_sa)

        if dist_to_sa > 2.0:
            v_vc_des = 8.0 * (dir_to_sa / dist_to_sa)
        else:
            v_vc_des = np.zeros(2)

        e_state.cluster_centers[cid] += v_vc_des * dt
        theta_star = float(s_state.sub_team_states[cid]['theta_df_star'])
        goals = _compute_closed_slots(e_state.cluster_centers[cid], theta_star, n_def, rho_sn_fixed)

        if n_def > 1:
            tangent_vector = goals[-1] - goals[0]
            chain_vector = rd[sorted_def_indices[-1]] - rd[sorted_def_indices[0]]
            if np.dot(tangent_vector, chain_vector) < 0:
                goals = goals[::-1]

        e_state.cluster_goals[cid] = goals

        for local_idx, j in enumerate(sorted_def_indices):
            goal_l = goals[local_idx]
            u_track = _tracking_law(rd[j], vd[j], goal_l, v_vc_des)
            u_inter = np.zeros(2)
            for j2 in sorted_def_indices:
                if j2 != j:
                    u_inter += _inter_agent_force(rd[j], vd[j], rd[j2], vd[j2])
            ud[j] = _sat(u_track + u_inter, u_max_goal)

    return ud