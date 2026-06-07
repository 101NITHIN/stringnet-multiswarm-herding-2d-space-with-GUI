"""
position_loader.py — Load initial attacker/defender positions from JSON files.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def load_positions_from_json(
    path: str | Path,
    na: int,
    nd: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load up to `na` attacker and `nd` defender positions from a JSON file.

    Expected format (matches initial_positions.json):
        { "positions": { "attackers": [[x,y], ...], "defenders": [[x,y], ...] } }

    Returns
    -------
    ra, rd : (n, 2) float arrays (may be smaller than na/nd if file has fewer)
    warnings : list of warning strings
    """
    warnings: list[str] = []
    path = Path(path)

    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    positions = data.get("positions", data)
    atk_raw = positions.get("attackers", [])
    def_raw = positions.get("defenders", [])

    if not atk_raw:
        raise ValueError("No attacker positions found in file.")
    if not def_raw:
        raise ValueError("No defender positions found in file.")

    ra = _fit_count(np.array(atk_raw[:na], dtype=float), na, kind="attackers", warnings=warnings)
    rd = _fit_count(np.array(def_raw[:nd], dtype=float), nd, kind="defenders", warnings=warnings)
    return ra, rd, warnings


def _fit_count(
    positions: np.ndarray,
    target: int,
    kind: str,
    warnings: list[str],
) -> np.ndarray:
    """Trim or pad `positions` to exactly `target` rows."""
    n = len(positions)
    if n == target:
        return positions
    if n > target:
        warnings.append(f"File has {n} {kind}; using first {target} for requested count.")
        return positions[:target]

    extra = target - n
    warnings.append(
        f"File has {n} {kind}; generated {extra} additional position(s) to reach {target}."
    )
    if kind == "attackers":
        padded = _pad_attackers(positions, target)
    else:
        padded = _pad_defenders(positions, target)
    return padded


def _pad_attackers(ra: np.ndarray, target_n: int) -> np.ndarray:
    rng = np.random.default_rng(42 + target_n)
    center = ra.mean(axis=0)
    extras = center + rng.uniform(-25.0, 25.0, size=(target_n - len(ra), 2))
    return np.vstack([ra, extras])


def _pad_defenders(rd: np.ndarray, target_n: int) -> np.ndarray:
    pts = list(rd)
    j = len(rd)
    columns = max(int(np.ceil(np.sqrt(target_n))), 1)
    while len(pts) < target_n:
        row, col = divmod(j, columns)
        pts.append([-20.0 + col * 4.0, -20.0 + row * 4.0])
        j += 1
    return np.array(pts, dtype=float)


def generate_positions(na: int, nd: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate default attacker/defender positions for the requested counts."""
    np.random.seed(42)
    cluster_center = np.array([260.0, 180.0], dtype=float)
    ra = cluster_center + np.random.uniform(-25.0, 25.0, size=(na, 2))

    rd_list = []
    columns = int(np.ceil(np.sqrt(nd)))
    for j in range(nd):
        row = j // columns
        col = j % columns
        rd_list.append([-20.0 + col * 4.0, -20.0 + row * 4.0])
    rd = np.array(rd_list, dtype=float)
    return ra, rd


def load_positions(
    path: str | Path | None,
    na: int,
    nd: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load positions from JSON, or generate defaults if path is missing/invalid.
    """
    warnings: list[str] = []
    path = Path(path) if path else None

    if path is None or not path.is_file():
        warnings.append("No valid positions file — using generated default positions.")
        ra, rd = generate_positions(na, nd)
        return ra, rd, warnings

    try:
        return load_positions_from_json(path, na, nd)
    except (OSError, ValueError, json.JSONDecodeError, KeyError) as exc:
        warnings.append(f"Could not load '{path.name}': {exc}. Using generated positions.")
        ra, rd = generate_positions(na, nd)
        return ra, rd, warnings
