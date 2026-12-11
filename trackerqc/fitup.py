"""Fit-up planning for surveyed 1st-stage embed channels and the 2nd-stage parts they anchor.

Reads the site layout (columns of interchangeable pieces per gate slot, hole / slot presets, tolerances, slot frame
and piece axes) from a TOML layout config, and the surveyed pieces through trackerqc.embeds with the families config
named in [paths] families.

Subcommands:
  assign   Phase 2: Assign interchangeable 1st-stage pieces to slot positions, set each piece to its anchors (LP),
           check the channel end gap at every splice, and write an 11x17 PDF + Excel schedule, plus field set-out
           sheets (target position of every hole in the piece frame and the slot frame).
           Splice mode from the layout: "custom_plate" (field-drilled plates, splices do not couple the pieces;
           reports the expected plate offset) or "standard_plate" (shop plates, bolt-play chain; needs surveyed
           splice holes).
  match    Phase 3: Project post-pour installed rods to their connection planes, fit the 2nd-stage parts' holes
           (fixed match-marks or free swap), and write a fit-up summary + targeted hole-enlargement rework schedule.

Run:
  python -m trackerqc assign <layout.toml> [--out DIR]
  python -m trackerqc match <layout.toml> --rods rods.csv [--guides guides.csv] [--allow-swap] [--max-guide-shift MM]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import textwrap
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

from sheetwrap.xlsx import write_xlsx

from . import embeds

# Report labels. The layout config's [labels] overrides any of these (e.g. with the spec clause names).
LABEL_DEFAULTS = {
    "anchor_tol": "anchor position tolerance",   # name of the installed-anchor position limit
    "anchor_tol_short": "Tol",                   # short form used in column names ("Tol <=3mm")
    "guide_tol_short": "Shift",                  # short name of the 2nd-stage position budget
    "second_stage_holes": "",                    # header note on the 2nd-stage hole size
    "phase3_summary_sheet": "Fit-Up Summary",
    "origin_offset_to": "survey-sheet origin",
    "x_sign_note": "X sign unconfirmed",
}


def labels(cfg: dict[str, Any]) -> dict[str, str]:
    out = dict(LABEL_DEFAULTS)
    out.update(cfg.get("labels", {}))
    return out


def _tol_col(cfg: dict[str, Any]) -> str:
    """Name of the pass/fail column for the installed-anchor limit."""
    lim = float(cfg["tolerances"]["anchor_pos_mm"])
    return f"{labels(cfg)['anchor_tol_short']} <={lim:g}mm"


def _ref_presets(cfg: dict[str, Any]) -> tuple[str | None, str | None]:
    """(reference preset, design preset) names compared on the Phase 2 summary, from [report]."""
    rep = cfg.get("report", {})
    return rep.get("reference_preset"), rep.get("design_preset")

# 16-gon unit normals for accurate linearized Euclidean norm (<= 0.5% error)
_NGON = 16
_THETAS = np.linspace(0.0, 2.0 * math.pi, _NGON, endpoint=False)
_COS = np.cos(_THETAS)
_SIN = np.sin(_THETAS)


# ---------------------------------------------------------------------------
# Hole / slot clearance geometry (round hole or slot, rod diameter, washer)
# ---------------------------------------------------------------------------
def hole_clearance(dx: float, dy: float, preset: dict[str, Any]) -> dict[str, float]:
    """Exact signed radial clearance (mm) of a rod at offset (dx, dy) inside a hole or slot.

    Returns dict with:
      clearance_mm:   > 0 fits, < 0 interference (binding)
      washer_margin_mm: washer bearing overlap past hole/slot edge (Item 6)
      dist_to_seg_mm: distance from rod centre to hole centre / slot centreline segment
      rx, ry:         vector from closest centreline point to rod centre (direction of interference)
    """
    rod_r = preset["rod_dia_mm"] / 2.0
    hole_r = preset["width_mm"] / 2.0
    washer_r = preset.get("washer_od_mm", preset["width_mm"] + 20.0) / 2.0
    shape = preset.get("shape", "round")

    if shape == "slot":
        half_run = max(0.0, (preset["length_mm"] - preset["width_mm"]) / 2.0)
        axis = preset.get("slot_axis", "Y").upper()
        if axis == "Y":
            cy = max(-half_run, min(half_run, dy))
            rx, ry = dx, dy - cy
        else:
            cx = max(-half_run, min(half_run, dx))
            rx, ry = dx - cx, dy
    else:
        rx, ry = dx, dy

    dist = math.hypot(rx, ry)
    clearance = (hole_r - rod_r) - dist
    washer_margin = (washer_r - hole_r) - dist
    return {
        "clearance_mm": clearance,
        "washer_margin_mm": washer_margin,
        "dist_to_seg_mm": dist,
        "rx": rx,
        "ry": ry,
    }


def max_allowed_clearance(preset: dict[str, Any]) -> float:
    """Nominal radial clearance (mm) in the tightest direction (across hole/slot)."""
    return (preset["width_mm"] - preset["rod_dia_mm"]) / 2.0


# ---------------------------------------------------------------------------
# Minimax shift & bolted splice-chain LP (Phase 2)
# ---------------------------------------------------------------------------
def piece_minimax_shift(errors: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Find (dx, dy) minimizing max_j ||(ex_j + dx, ey_j + dy)||_2.

    Returns (dx, dy, exact_max_err).
    """
    if not errors:
        return 0.0, 0.0, 0.0
    # Variables: [dx, dy, t]
    c = np.array([0.0, 0.0, 1.0])
    A_rows, b_rows = [], []
    for ex, ey in errors:
        for cs, sn in zip(_COS, _SIN):
            A_rows.append([cs, sn, -1.0])
            b_rows.append(-(cs * ex + sn * ey))
    res = linprog(c, A_ub=np.array(A_rows), b_ub=np.array(b_rows),
                  bounds=[(None, None), (None, None), (0.0, None)], method="highs")
    if not res.success:
        mdx = -float(np.mean([e[0] for e in errors]))
        mdy = -float(np.mean([e[1] for e in errors]))
    else:
        mdx, mdy = float(res.x[0]), float(res.x[1])
    exact = max(math.hypot(ex + mdx, ey + mdy) for ex, ey in errors)
    return mdx, mdy, exact


def splice_end_error(piece: dict[str, Any], end: str, length_mm: float, flipped: bool = False) -> tuple[float, float] | None:
    """Mean (dx, dy) of measured splice hole(s) at 'bottom' (Y ~ 32) or 'top' (Y ~ L - 32)."""
    splices = piece.get("splice", [])
    if not splices:
        return None
    half = length_mm / 2.0
    pts = []
    for s in splices:
        yn = length_mm - s["yn"] if flipped else s["yn"]
        dx = -s["dx"] if flipped else s["dx"]
        dy = -s["dy"] if flipped else s["dy"]
        if (end == "bottom" and yn < half) or (end == "top" and yn >= half):
            pts.append((dx, dy))
    if not pts:
        return None
    return float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))


def piece_end_offsets(piece: dict[str, Any]) -> tuple[float | None, float | None]:
    """Where the piece's physical bottom (drawing 0) and top ends sit, along Y, relative to their drawing positions (mm).

    The survey origin (Y = 0) is the steel end the survey started from, and trackerqc.embeds turns pieces surveyed from
    the drawing far end 180 deg using the nominal length (Y -> L - Y). So:
      surveyed from the 0 end:   bottom at 0,   top at L_nom + dL
      surveyed from the far end: bottom at -dL, top at L_nom
    dL = true length - nominal (negative = short). Without a length shot the far end from the origin is unknown (None).
    """
    flip = bool(piece.get("flip"))
    if not piece.get("has_len"):
        return (None, 0.0) if flip else (0.0, None)
    dL = float(piece["dL"])
    return (-dL, 0.0) if flip else (0.0, dL)


def splice_plate_offset(
    p_lo: dict[str, Any] | None,
    p_hi: dict[str, Any] | None,
    t_lo: dict[str, float],
    t_hi: dict[str, float],
) -> tuple[float, float, str] | None:
    """Expected offset (dX, dY, basis) of the upper splice holes relative to the lower ones, versus a standard plate.

    For sizing field-drilled plates only: the final holes are drilled to match after both channels are set.
    Uses surveyed splice holes where shot; otherwise assumes the holes sit at their drawing distance from their own physical channel end
    (so dY then equals the change in end gap). None if a piece is missing or an end is unknown.
    """
    if p_lo is None or p_hi is None:
        return None
    st, sb = p_lo.get("splice_top"), p_hi.get("splice_bot")
    if st is not None:
        lo_x, lo_y = t_lo["dx"] + st[0], t_lo["dy"] + st[1]
    elif p_lo["end_top"] is not None:
        lo_x, lo_y = t_lo["dx"], t_lo["dy"] + p_lo["end_top"]
    else:
        return None
    if sb is not None:
        hi_x, hi_y = t_hi["dx"] + sb[0], t_hi["dy"] + sb[1]
    elif p_hi["end_bot"] is not None:
        hi_x, hi_y = t_hi["dx"], t_hi["dy"] + p_hi["end_bot"]
    else:
        return None
    n_meas = (st is not None) + (sb is not None)
    basis = {2: "surveyed splice holes", 1: "1 side surveyed, 1 side from channel end"}.get(
        n_meas, "channel ends (holes assumed at drawing distance from each end)")
    return hi_x - lo_x, hi_y - lo_y, basis


def piece_display_name(piece_name: str, fam: str) -> str:
    """Prefix the family where the survey file name does not carry it (family 'A', file 'points pt3.txt' -> 'A-pt3')."""
    return piece_name if piece_name.startswith(fam) else f"{fam}-{piece_name}"


def piece_anchor_errors(piece: dict[str, Any], flipped: bool = False) -> list[tuple[float, float]]:
    """Measured anchor (dx, dy) errors in drawing frame (negated if flipped 180 deg)."""
    out = []
    for h in piece.get("holes", []):
        if h.get("missing"):
            continue
        dx, dy = h["dx"], h["dy"]
        out.append((-dx, -dy) if flipped else (dx, dy))
    return out


def solve_column_chain(
    tiers: list[dict[str, Any]],
    splice_play_mm: float,
    joint_gap_base: list[float | None] | None = None,
    max_gap_mm: float | None = None,
) -> dict[str, Any]:
    """Solve the splice-chain LP for one vertical column of tiers.

    Each entry in `tiers` must have:
      - `errors`: list[(ex, ey)] anchor errors (empty if TBD/unsurveyed)
      - `splice_bot`: (sx, sy) or None   (None on both sides of a joint = joint does not couple the pieces,
      - `splice_top`: (sx, sy) or None    e.g. custom field-drilled splice plates)

    `joint_gap_base[j]` (optional) is the channel end gap at joint j (between tier j and j+1) with zero set shifts,
    in mm; the solved gap is dy_{j+1} - dy_j + base. The LP keeps 0 <= gap <= max_gap_mm (soft, heavy penalty).
    None means the gap is unknown (a piece without a length shot) and is not constrained.

    Returns dict with per-tier (dx, dy, max_err), per-joint (mismatch_mm, slack_mm, constrained, gap_mm,
    gap_slack_mm), and column worst anchor error.
    """
    K = len(tiers)
    n_joints = max(0, K - 1)
    gap_base = list(joint_gap_base) if joint_gap_base is not None else [None] * n_joints
    # Variables: [dx_0, dy_0, ..., dx_{K-1}, dy_{K-1}, t_col, t_0..t_{K-1}, s_0..s_{n_joints-1}, ax_0, ay_0, ...,
    #             g_0..g_{n_joints-1}]
    # Minimizing t_col + 0.1 * sum(t_k) minimizes the column worst tier AND pushes every other tier to its own minimum.
    idx_tcol = 2 * K
    idx_tk = idx_tcol + 1
    idx_s = idx_tk + K
    idx_a = idx_s + n_joints
    idx_g = idx_a + 2 * K
    n_vars = idx_g + n_joints

    c = np.zeros(n_vars)
    c[idx_tcol] = 1.0
    for k in range(K):
        c[idx_tk + k] = 0.1
    for j in range(n_joints):
        c[idx_s + j] = 1000.0  # heavy penalty: never violate splice bolt play unless impossible
        c[idx_g + j] = 1000.0  # heavy penalty: never overlap channel ends / exceed max gap unless impossible
    for k in range(2 * K):
        c[idx_a + k] = 1e-3    # tiny tie-breaker preferring smaller shifts

    A_rows, b_rows = [], []

    # t_k <= t_col
    for k in range(K):
        row = np.zeros(n_vars); row[idx_tk + k] = 1.0; row[idx_tcol] = -1.0
        A_rows.append(row); b_rows.append(0.0)

    # L1 tie-breaker bounds: dx_k - ax_k <= 0, -dx_k - ax_k <= 0
    for k in range(K):
        for axis in (0, 1):
            row1 = np.zeros(n_vars); row1[2 * k + axis] = 1.0; row1[idx_a + 2 * k + axis] = -1.0
            row2 = np.zeros(n_vars); row2[2 * k + axis] = -1.0; row2[idx_a + 2 * k + axis] = -1.0
            A_rows.extend([row1, row2]); b_rows.extend([0.0, 0.0])

    # Anchor minimax constraints per tier
    has_any_anchor = False
    for k, td in enumerate(tiers):
        for ex, ey in td["errors"]:
            has_any_anchor = True
            for cs, sn in zip(_COS, _SIN):
                row = np.zeros(n_vars)
                row[2 * k] = cs
                row[2 * k + 1] = sn
                row[idx_tk + k] = -1.0
                A_rows.append(row)
                b_rows.append(-(cs * ex + sn * ey))

    # Bolted splice coupling constraints between tier k (top) and tier k+1 (bottom)
    joint_constrained = []
    for j in range(n_joints):
        s_top = tiers[j].get("splice_top")
        s_bot = tiers[j + 1].get("splice_bot")
        if s_top is not None and s_bot is not None:
            joint_constrained.append(True)
            dsx = s_bot[0] - s_top[0]
            dsy = s_bot[1] - s_top[1]
            for cs, sn in zip(_COS, _SIN):
                row = np.zeros(n_vars)
                row[2 * (j + 1)] = cs
                row[2 * (j + 1) + 1] = sn
                row[2 * j] = -cs
                row[2 * j + 1] = -sn
                row[idx_s + j] = -1.0
                A_rows.append(row)
                b_rows.append(splice_play_mm - (cs * dsx + sn * dsy))
        else:
            joint_constrained.append(False)

    # Channel end gap: 0 <= (dy_{j+1} - dy_j + base_j) <= max_gap  (soft via g_j)
    for j in range(n_joints):
        base = gap_base[j]
        if base is None:
            continue
        row = np.zeros(n_vars)          # -(dy_{j+1} - dy_j) - g_j <= base_j   (no overlap)
        row[2 * (j + 1) + 1] = -1.0
        row[2 * j + 1] = 1.0
        row[idx_g + j] = -1.0
        A_rows.append(row); b_rows.append(base)
        if max_gap_mm is not None:
            row = np.zeros(n_vars)      # (dy_{j+1} - dy_j) - g_j <= max_gap - base_j
            row[2 * (j + 1) + 1] = 1.0
            row[2 * j + 1] = -1.0
            row[idx_g + j] = -1.0
            A_rows.append(row); b_rows.append(max_gap_mm - base)

    bounds = [(None, None)] * (2 * K) + [(0.0, None)] * (1 + K + n_joints + 2 * K + n_joints)
    if not has_any_anchor:
        shifts = [(0.0, 0.0)] * K
        slacks = [0.0] * n_joints
    else:
        res = linprog(c, A_ub=np.array(A_rows), b_ub=np.array(b_rows), bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"Column chain LP failed: {res.message}")
        shifts = [(float(res.x[2 * k]), float(res.x[2 * k + 1])) for k in range(K)]
        slacks = [float(res.x[idx_s + j]) for j in range(n_joints)]

    tier_out = []
    for k, td in enumerate(tiers):
        dx, dy = shifts[k]
        if td["errors"]:
            raw_max = max(math.hypot(ex, ey) for ex, ey in td["errors"])
            set_max = max(math.hypot(ex + dx, ey + dy) for ex, ey in td["errors"])
        else:
            raw_max, set_max = float("nan"), float("nan")
        tier_out.append({"dx": dx, "dy": dy, "raw_max": raw_max, "set_max": set_max})

    joints_out = []
    for j in range(n_joints):
        if joint_constrained[j]:
            s_top = tiers[j]["splice_top"]
            s_bot = tiers[j + 1]["splice_bot"]
            mx = (shifts[j + 1][0] + s_bot[0]) - (shifts[j][0] + s_top[0])
            my = (shifts[j + 1][1] + s_bot[1]) - (shifts[j][1] + s_top[1])
            mm = math.hypot(mx, my)
            jo = {"constrained": True, "mismatch_mm": mm, "slack_mm": max(0.0, mm - splice_play_mm)}
        else:
            jo = {"constrained": False, "mismatch_mm": float("nan"), "slack_mm": 0.0}
        base = gap_base[j]
        if base is None:
            jo["gap_mm"] = float("nan")
            jo["gap_slack_mm"] = 0.0
        else:
            gap = shifts[j + 1][1] - shifts[j][1] + base
            jo["gap_mm"] = gap
            over = max(0.0, gap - max_gap_mm) if max_gap_mm is not None else 0.0
            jo["gap_slack_mm"] = max(0.0, -gap, over)
        joints_out.append(jo)

    valid_max = [t["set_max"] for t in tier_out if not math.isnan(t["set_max"])]
    return {
        "tiers": tier_out,
        "joints": joints_out,
        "col_max_err": max(valid_max) if valid_max else float("nan"),
    }


# ---------------------------------------------------------------------------
# Loading surveyed pieces & expanding the layout
# ---------------------------------------------------------------------------
def load_layout(path: str | Path) -> dict[str, Any]:
    """Read a layout TOML. Relative paths in [paths] are taken from the layout file's folder."""
    path = Path(path)
    cfg = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    cfg["_base"] = path.parent
    return cfg


def _layout_path(cfg: dict[str, Any], key: str, default: str | None = None) -> Path | None:
    p = cfg.get("paths", {}).get(key, default)
    return None if p is None else Path(os.path.abspath(Path(cfg.get("_base", ".")) / p))


def load_surveyed_pieces(cfg: dict[str, Any], families: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Check every surveyed piece with trackerqc.embeds, using the families config named in [paths] families."""
    fam_cfg = _layout_path(cfg, "families")
    if fam_cfg is None:
        raise ValueError("layout config needs [paths] families = \"<families.toml>\"")
    embeds.load_config(fam_cfg)
    return embeds.load_pieces(families)


def _vec3(v: Any) -> np.ndarray | None:
    if v is None:
        return None
    a = np.asarray([float(x) for x in v], dtype=float)
    if a.shape != (3,):
        raise ValueError(f"design position {v} needs 3 values [X, Y, Z] (nan = unknown)")
    return a


def _column_origin(cfg: dict[str, Any], col: dict[str, Any], wall: str, el_bot: float) -> np.ndarray | None:
    """Slot-frame design position of a column tier's bottom end on the channel CL.

    Column key `origin_mm = { <wall> = [X, Y] }` (mm, slot frame); Z comes from the tier's el_bot (m) less
    [slot_frame] datum_el_m (the elevation of the slot origin).
    """
    spec = col.get("origin_mm", {}).get(wall)
    if spec is None:
        return None
    datum = cfg.get("slot_frame", {}).get("datum_el_m")
    z = float("nan") if datum is None else (float(el_bot) - float(datum)) * 1000.0
    return np.array([float(spec[0]), float(spec[1]), z])


def _standalone_origin(st: dict[str, Any], pos: str) -> np.ndarray | None:
    """Standalone key `origin_mm = [X, Y, Z]`, or a table { "<text in the position name>" = [X, Y, Z] }."""
    spec = st.get("origin_mm")
    if isinstance(spec, dict):
        hits = [v for k, v in spec.items() if k in pos]
        if len(hits) > 1:
            raise ValueError(f"position {pos!r} matches more than one origin_mm key")
        return _vec3(hits[0]) if hits else None
    return _vec3(spec)


def expand_layout(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand slot_groups into concrete vertical columns and standalone positions."""
    columns = []
    for grp_name, grp in cfg.get("slot_groups", {}).items():
        grp_prio = float(grp.get("priority", 1.0))
        for slot in grp["slots"]:
            for wall in grp["walls"]:
                for col in grp["columns"]:
                    col_id = f"{slot} {wall} {col['name']}"
                    tiers = []
                    for t in col["tiers"]:
                        tiers.append({
                            "origin": _column_origin(cfg, col, wall, t["el_bot"]),
                            "pos_id": f"{col_id} T{t['tier']}",
                            "slot": slot,
                            "wall": wall,
                            "column": col["name"],
                            "col_id": col_id,
                            "tier": t["tier"],
                            "family": t["family"],
                            "el_bot": t["el_bot"],
                            "el_top": t["el_top"],
                            "hole_preset": t["hole_preset"],
                            "connection_z_mm": col["connection_z_mm"],
                            "priority": grp_prio * float(t.get("priority", 1.0)),
                            "ref": t.get("ref", ""),
                        })
                    columns.append({
                        "col_id": col_id,
                        "axes_key": col.get("axes", ""),
                        "assumption": col.get("assumption", ""),
                        "group": grp_name,
                        "slot": slot,
                        "wall": wall,
                        "column": col["name"],
                        "connection_z_mm": col["connection_z_mm"],
                        "tiers": tiers,
                    })

    standalones = []
    for st in cfg.get("standalone", []):
        for idx, pos in enumerate(st["positions"]):
            standalones.append({
                "origin": _standalone_origin(st, pos),
                "pos_id": pos,
                "axes_key": st.get("axes", ""),
                "family": st["family"],
                "hole_preset": st["hole_preset"],
                "connection_z_mm": st.get("connection_z_mm", 0.0),
                "priority": 1.0 + 0.01 * (len(st["positions"]) - idx),
                "ref": st.get("ref", ""),
            })
    return columns, standalones


# ---------------------------------------------------------------------------
# Phase 2: Pool Assignment + Splice-Chain Optimization
# ---------------------------------------------------------------------------
def layout_assumptions(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Every assumption in the layout that is not a drawing value, for the report and workbook.

    Site-specific assumptions are listed in the layout as [[assumptions]] (Item, Assumption, Effect); the rest are
    derived from the settings.
    """
    tols = cfg["tolerances"]
    rows = [dict(a) for a in cfg.get("assumptions", [])]
    if tols.get("splice_mode") == "custom_plate" and not any("splice plate" in a.get("Item", "").lower()
                                                               for a in rows):
        rows.insert(0, {"Item": "Splice plates",
                        "Assumption": "Custom plates drilled to match in the field after both channels are set",
                        "Effect": "Splices do not limit where each channel is set"})
    if "max_end_gap_mm" in tols:
        rows.append({"Item": "Max channel end gap",
                     "Assumption": f"{tols['max_end_gap_mm']:.0f} mm" + (f" ({tols['max_end_gap_note']})"
                                                                        if tols.get("max_end_gap_note") else ""),
                     "Effect": "Joints above this are flagged"})
    rows.append({"Item": "Channel end positions",
                 "Assumption": "Survey origin Y = 0 at the steel end the survey started from; drawing 0 end = bottom",
                 "Effect": "End gaps come from the length shots and set shifts"})
    for grp_name, grp in cfg.get("slot_groups", {}).items():
        for col in grp["columns"]:
            if col.get("assumption"):
                rows.append({"Item": f"{grp_name} {col['name']}", "Assumption": col["assumption"],
                             "Effect": "Positions flagged ASSUMED position"})
    for fam, pcfg in cfg["pools"].items():
        if pcfg.get("assign_flag"):
            rows.append({"Item": f"Pool {fam}", "Assumption": pcfg["assign_flag"],
                         "Effect": f"Pieces flagged {pcfg.get('assign_flag_short', 'CHECK pool note')}"})
    for name, pr in cfg["hole_presets"].items():
        if pr.get("assumption"):
            rows.append({"Item": f"Hole preset {name}", "Assumption": pr.get("source", ""),
                         "Effect": "Positions flagged ASSUMED hole size"})
    return rows


def _sheet_spec(rows: list[dict[str, Any]], title: str) -> dict[str, Any]:
    cols = list(rows[0].keys()) if rows else ["Note"]
    return {"title": title, "columns": cols, "rows": rows or [{"Note": "No rows"}]}


def run_phase2(cfg: dict[str, Any], by_fam: dict[str, list[dict[str, Any]]], out_dir: Path) -> dict[str, Any]:
    """Assign all surveyed 1st-stage pieces to slots and solve bolted splice chains."""
    out_dir.mkdir(parents=True, exist_ok=True)
    presets = cfg["hole_presets"]
    tols = cfg["tolerances"]
    pools_cfg = cfg["pools"]
    columns, standalones = expand_layout(cfg)

    # Precompute each piece's minimax shift/error (best of normal / 180 flip where allowed)
    piece_stats: dict[str, list[dict[str, Any]]] = {}
    for fam, pcfg in pools_cfg.items():
        plist = []
        for p in by_fam.get(fam, []):
            flips = [False, True] if pcfg.get("allow_flip", False) else [False]
            best = None
            for fl in flips:
                errs = piece_anchor_errors(p, flipped=fl)
                dx, dy, mm = piece_minimax_shift(errs)
                bot_off, top_off = piece_end_offsets(p)
                cand = {
                    "piece": piece_display_name(p["piece"], fam),
                    "end_bot": bot_off,
                    "end_top": top_off,
                    "fam": fam,
                    "raw": p,
                    "flipped": fl,
                    "errors": errs,
                    "opt_dx": dx,
                    "opt_dy": dy,
                    "minimax_err": mm,
                    "raw_max": p["max_d"],
                    "dL": p["dL"],
                    "has_len": p["has_len"],
                    "missing": p["missing"],
                    "splice_bot": splice_end_error(p, "bottom", pcfg["length_mm"], flipped=fl),
                    "splice_top": splice_end_error(p, "top", pcfg["length_mm"], flipped=fl),
                }
                if best is None or cand["minimax_err"] < best["minimax_err"]:
                    best = cand
            assert best is not None
            plist.append(best)
        plist.sort(key=lambda x: x["minimax_err"])
        piece_stats[fam] = plist

    # Gather all positions per family (from columns + standalones)
    pos_by_fam: dict[str, list[dict[str, Any]]] = {}
    for col in columns:
        for t in col["tiers"]:
            pos_by_fam.setdefault(t["family"], []).append(t)
    for st in standalones:
        pos_by_fam.setdefault(st["family"], []).append(st)

    # Optimal pool assignment via linear_sum_assignment:
    # Cost(piece i, pos j) = priority_j * minimax_err_i (+ small penalty for missing holes)
    # High-priority / tighter-preset positions receive the cleanest pieces first.
    assigned: dict[str, dict[str, Any] | None] = {}
    for fam, positions in pos_by_fam.items():
        pieces = piece_stats.get(fam, [])
        # Sort positions highest priority first so if fewer pieces than positions exist,
        # the highest-priority slots get filled and lower-priority slots are marked TBD.
        pos_sorted = sorted(positions, key=lambda x: -x["priority"])
        n_p, n_pos = len(pieces), len(pos_sorted)
        if n_p == 0:
            for pos in pos_sorted:
                assigned[pos["pos_id"]] = None
            continue
        n_fill = min(n_p, n_pos)
        cost = np.zeros((n_p, n_fill))
        for i, pc in enumerate(pieces):
            miss_pen = 5.0 * len(pc["missing"])
            for j in range(n_fill):
                pr = presets[pos_sorted[j]["hole_preset"]]
                tight_mult = 2.0 if max_allowed_clearance(pr) < 6.0 else 1.0
                cost[i, j] = pos_sorted[j]["priority"] * tight_mult * (pc["minimax_err"] + miss_pen)
        r_ind, c_ind = linear_sum_assignment(cost)
        filled_pos = set()
        for i, j in zip(r_ind, c_ind):
            assigned[pos_sorted[j]["pos_id"]] = pieces[i]
            filled_pos.add(j)
        for j in range(n_pos):
            if j not in filled_pos:
                assigned[pos_sorted[j]["pos_id"]] = None

    # Solve the splice-chain LP for each column
    splice_mode = str(tols.get("splice_mode", "standard_plate"))
    custom_plate = splice_mode == "custom_plate"
    splice_play = float(tols["splice_joint_play_mm"])
    nominal_gap = float(tols.get("nominal_end_gap_mm", 0.0))
    max_gap = float(tols["max_end_gap_mm"]) if "max_end_gap_mm" in tols else None
    anchor_lim = float(tols["anchor_pos_mm"])
    perp_lim = float(tols["perp_mm"])
    ref_name, _design_name = _ref_presets(cfg)
    pre_fi_preset = presets.get(ref_name) if ref_name else None
    ref_col = f"{cfg.get('report', {}).get('reference_label', 'Reference')} Clear (mm)"
    tol_col = _tol_col(cfg)
    lab = labels(cfg)

    col_results = []
    schedule_rows = []
    chain_rows = []

    for col in columns:
        chain_in = []
        pcs = [assigned.get(t["pos_id"]) for t in col["tiers"]]
        for pc in pcs:
            if pc is None:
                chain_in.append({"errors": [], "splice_bot": None, "splice_top": None})
            else:
                chain_in.append({
                    "errors": pc["errors"],
                    # custom field-drilled plates: the splice does not couple the pieces
                    "splice_bot": None if custom_plate else pc["splice_bot"],
                    "splice_top": None if custom_plate else pc["splice_top"],
                })
        gap_base: list[float | None] = []
        for j in range(len(pcs) - 1):
            lo, hi = pcs[j], pcs[j + 1]
            if lo is None or hi is None or lo["end_top"] is None or hi["end_bot"] is None:
                gap_base.append(None)
            else:
                gap_base.append(nominal_gap + hi["end_bot"] - lo["end_top"])
        sol = solve_column_chain(chain_in, splice_play, joint_gap_base=gap_base, max_gap_mm=max_gap)
        col_results.append({"col": col, "sol": sol})

        for k, t in enumerate(col["tiers"]):
            pc = assigned.get(t["pos_id"])
            tr = sol["tiers"][k]
            pr = presets[t["hole_preset"]]
            nom_clear = max_allowed_clearance(pr)
            if pc is None:
                schedule_rows.append({
                    "Position": t["pos_id"], "Slot": t["slot"], "Wall": t["wall"], "Column": t["column"],
                    "Tier": f"T{t['tier']} ({t['el_bot']:.3f}-{t['el_top']:.3f})", "Family": t["family"],
                    "Piece": "TBD (unsurveyed)", "Flip": "-", "Set dX (mm)": "", "Set dY (mm)": "",
                    "Raw Max (mm)": "", "Set Max (mm)": "", tol_col: "TBD",
                    "Hole Preset": t["hole_preset"], "Clear @0 Lean (mm)": "", "Clear @3mm Lean (mm)": "",
                    ref_col: "", "Flags": "Piece not yet surveyed",
                })
                continue

            clear_0 = nom_clear - tr["set_max"]
            clear_3 = nom_clear - (tr["set_max"] + perp_lim)
            prefi_0 = (max_allowed_clearance(pre_fi_preset) - tr["set_max"]
                       if pre_fi_preset and pr["rod_dia_mm"] == pre_fi_preset["rod_dia_mm"] else float("nan"))
            flags = []
            if tr["set_max"] > anchor_lim:
                flags.append(f"Anchor >{anchor_lim:.1f}mm")
            if pc["missing"]:
                flags.append("MISSING " + ",".join(pc["missing"]))
            if pr.get("assumption"):
                flags.append("ASSUMED hole size")
            if col.get("assumption"):
                flags.append("ASSUMED position")
            if pools_cfg.get(pc["fam"], {}).get("assign_flag"):
                flags.append(pools_cfg[pc["fam"]].get("assign_flag_short", "CHECK pool note"))
            if not pc["has_len"]:
                flags.append("No length shot")
            if k > 0 and sol["joints"][k - 1]["slack_mm"] > 0.05:
                flags.append(f"Bot splice +{sol['joints'][k - 1]['slack_mm']:.2f}mm")
            if k < len(col["tiers"]) - 1 and sol["joints"][k]["slack_mm"] > 0.05:
                flags.append(f"Top splice +{sol['joints'][k]['slack_mm']:.2f}mm")
            if k > 0 and sol["joints"][k - 1]["gap_slack_mm"] > 0.05:
                flags.append(f"Bot end gap {sol['joints'][k - 1]['gap_mm']:+.1f}mm")
            if k < len(col["tiers"]) - 1 and sol["joints"][k]["gap_slack_mm"] > 0.05:
                flags.append(f"Top end gap {sol['joints'][k]['gap_mm']:+.1f}mm")

            schedule_rows.append({
                "Position": t["pos_id"], "Slot": t["slot"], "Wall": t["wall"], "Column": t["column"],
                "Tier": f"T{t['tier']} ({t['el_bot']:.3f}-{t['el_top']:.3f})", "Family": t["family"],
                "Piece": pc["piece"], "Flip": "180°" if pc["flipped"] else "0°",
                "Set dX (mm)": round(tr["dx"], 2), "Set dY (mm)": round(tr["dy"], 2),
                "Raw Max (mm)": round(tr["raw_max"], 2), "Set Max (mm)": round(tr["set_max"], 2),
                tol_col: "PASS" if tr["set_max"] <= anchor_lim else "FAIL",
                "Hole Preset": t["hole_preset"],
                "Clear @0 Lean (mm)": round(clear_0, 2),
                "Clear @3mm Lean (mm)": round(clear_3, 2),
                ref_col: "" if math.isnan(prefi_0) else round(prefi_0, 2),
                "Flags": "; ".join(flags) if flags else "OK",
            })

        for j, jinfo in enumerate(sol["joints"]):
            t_lo, t_hi = col["tiers"][j], col["tiers"][j + 1]
            p_lo = assigned.get(t_lo["pos_id"])
            p_hi = assigned.get(t_hi["pos_id"])
            row = {
                "Column": col["col_id"],
                "Joint": f"T{t_lo['tier']}-T{t_hi['tier']} (EL {t_lo['el_top']:.3f})",
                "Lower Piece": p_lo["piece"] if p_lo else "TBD",
                "Upper Piece": p_hi["piece"] if p_hi else "TBD",
            }
            gap = jinfo["gap_mm"]
            row["End Gap (mm)"] = "" if math.isnan(gap) else round(gap, 2)
            if custom_plate:
                plate = splice_plate_offset(p_lo, p_hi, sol["tiers"][j], sol["tiers"][j + 1])
                row["Plate Offset dX (mm)"] = "" if plate is None else round(plate[0], 2)
                row["Plate Offset dY (mm)"] = "" if plate is None else round(plate[1], 2)
                row["Plate Offset Basis"] = "" if plate is None else plate[2]
                if p_lo is None or p_hi is None:
                    status = "TBD (piece not surveyed)"
                elif math.isnan(gap):
                    status = "NOT CHECKED (no length shot)"
                elif gap < -0.05:
                    status = f"OVERLAP ({gap:.1f} mm)"
                elif max_gap is not None and gap > max_gap + 0.05:
                    status = f"GAP > {max_gap:.0f} mm"
                else:
                    status = "OK"
            else:
                row["Splice Measured"] = "Yes" if jinfo["constrained"] else "No"
                row["Mismatch (mm)"] = "" if math.isnan(jinfo["mismatch_mm"]) else round(jinfo["mismatch_mm"], 2)
                row["Play Limit (mm)"] = splice_play
                if p_lo is None or p_hi is None:
                    status = "TBD (piece not surveyed)"
                elif not jinfo["constrained"]:
                    status = "NOT MEASURED"
                elif jinfo["slack_mm"] > 0.05:
                    status = f"SLOT PLATE (+{jinfo['slack_mm']:.2f}mm)"
                else:
                    status = "PASS"
                if status in ("PASS", "NOT MEASURED") and jinfo["gap_slack_mm"] > 0.05:
                    status = f"END GAP {gap:+.1f} mm"
            row["Status"] = status
            chain_rows.append(row)

    # Standalone positions (e.g. sills, lintels)
    for st in standalones:
        pc = assigned.get(st["pos_id"])
        pr = presets[st["hole_preset"]]
        nom_clear = max_allowed_clearance(pr)
        if pc is None:
            schedule_rows.append({
                "Position": st["pos_id"], "Slot": st["pos_id"].split()[0], "Wall": "-", "Column": "Standalone",
                "Tier": "-", "Family": st["family"], "Piece": "TBD (unsurveyed)", "Flip": "-",
                "Set dX (mm)": "", "Set dY (mm)": "", "Raw Max (mm)": "", "Set Max (mm)": "",
                tol_col: "TBD", "Hole Preset": st["hole_preset"],
                "Clear @0 Lean (mm)": "", "Clear @3mm Lean (mm)": "", ref_col: "",
                "Flags": "Piece not yet surveyed",
            })
            continue
        clear_0 = nom_clear - pc["minimax_err"]
        clear_3 = nom_clear - (pc["minimax_err"] + perp_lim)
        prefi_0 = (max_allowed_clearance(pre_fi_preset) - pc["minimax_err"]
                   if pre_fi_preset and pr["rod_dia_mm"] == pre_fi_preset["rod_dia_mm"] else float("nan"))
        flags = []
        if pc["minimax_err"] > anchor_lim:
            flags.append(f"Anchor >{anchor_lim:.1f}mm")
        if pools_cfg.get(pc["fam"], {}).get("assign_flag"):
            flags.append(pools_cfg[pc["fam"]].get("assign_flag_short", "CHECK pool note"))
        schedule_rows.append({
            "Position": st["pos_id"], "Slot": st["pos_id"].split()[0], "Wall": "-", "Column": "Standalone",
            "Tier": "-", "Family": st["family"], "Piece": pc["piece"], "Flip": "180°" if pc["flipped"] else "0°",
            "Set dX (mm)": round(pc["opt_dx"], 2), "Set dY (mm)": round(pc["opt_dy"], 2),
            "Raw Max (mm)": round(pc["raw_max"], 2), "Set Max (mm)": round(pc["minimax_err"], 2),
            tol_col: "PASS" if pc["minimax_err"] <= anchor_lim else "FAIL",
            "Hole Preset": st["hole_preset"],
            "Clear @0 Lean (mm)": round(clear_0, 2),
            "Clear @3mm Lean (mm)": round(clear_3, 2),
            ref_col: "" if math.isnan(prefi_0) else round(prefi_0, 2),
            "Flags": "; ".join(flags) if flags else "OK",
        })

    # Pool summary rows
    pool_rows = []
    for fam, pcfg in pools_cfg.items():
        plist = piece_stats.get(fam, [])
        n_pass_raw = sum(1 for x in plist if x["raw_max"] <= anchor_lim)
        n_pass_opt = sum(1 for x in plist if x["minimax_err"] <= anchor_lim)
        pool_rows.append({
            "Family": fam, "Part": pcfg["part"], "Surveyed / Req": f"{len(plist)} / {pcfg['req']}",
            "Allow Flip": "Yes" if pcfg.get("allow_flip") else "No",
            "Raw <=3mm": f"{n_pass_raw}/{len(plist)}",
            "Shifted <=3mm": f"{n_pass_opt}/{len(plist)}",
            "Best Minimax (mm)": round(min((x["minimax_err"] for x in plist), default=float("nan")), 2) if plist else "",
            "Worst Minimax (mm)": round(max((x["minimax_err"] for x in plist), default=float("nan")), 2) if plist else "",
            "Note": pcfg.get("note", ""),
        })

    preset_rows = [
        {
            "Preset": name, "Shape": pr["shape"], "Rod (mm)": pr["rod_dia_mm"],
            "Width (mm)": pr["width_mm"], "Length (mm)": pr["length_mm"],
            "Radial Clear (mm)": round(max_allowed_clearance(pr), 2),
            "Washer OD (mm)": pr.get("washer_od_mm", ""),
            "Assumption": "YES - REVIEW" if pr.get("assumption") else "Confirmed",
            "Source": pr.get("source", ""),
        }
        for name, pr in presets.items()
    ]

    assumption_rows = layout_assumptions(cfg)

    # Write Excel via sheetwrap.xlsx.write_xlsx
    xlsx_path = out_dir / "phase2_assignment_schedule.xlsx"
    joints_title = ("1st-Stage Splice Joints (custom field-drilled plates: end gap and expected plate offset)"
                    if custom_plate else "1st-Stage Splice Joints (standard plates, bolt play)")
    write_xlsx(
        xlsx_path,
        sheets={
            "Assignment Schedule": _sheet_spec(schedule_rows, "Phase 2: 1st-Stage Piece Assignment Schedule"),
            "Splice Joints": _sheet_spec(chain_rows, joints_title),
            "Layout Assumptions": _sheet_spec(assumption_rows, "Assumptions to confirm (not from a drawing value)"),
            "Pool Summary": _sheet_spec(pool_rows, "Interchangeable Pool Summary"),
            "Hole Presets & Assumptions": _sheet_spec(preset_rows, "Hole / Slot Presets"),
        },
    )

    # Write 11x17 landscape PDF report
    pdf_path = out_dir / "phase2_assignment_report.pdf"
    _write_phase2_pdf(cfg, col_results, assigned, piece_stats, schedule_rows, pdf_path,
                      chain_rows=chain_rows, assumption_rows=assumption_rows)

    return {
        "xlsx": xlsx_path,
        "pdf": pdf_path,
        "schedule_rows": schedule_rows,
        "chain_rows": chain_rows,
        "pool_rows": pool_rows,
        "col_results": col_results,
        "assigned": assigned,
        "standalones": standalones,
        "piece_stats": piece_stats,
    }


def _write_phase2_pdf(
    cfg: dict[str, Any],
    col_results: list[dict[str, Any]],
    assigned: dict[str, dict[str, Any] | None],
    piece_stats: dict[str, list[dict[str, Any]]],
    schedule_rows: list[dict[str, Any]],
    pdf_path: Path,
    chain_rows: list[dict[str, Any]] | None = None,
    assumption_rows: list[dict[str, str]] | None = None,
) -> None:
    """Render 2-page 11x17 landscape PDF for Phase 2."""
    tols = cfg["tolerances"]
    anchor_lim = float(tols["anchor_pos_mm"])
    presets = cfg["hole_presets"]
    tol_col = _tol_col(cfg)
    lab = labels(cfg)
    ref_name, design_name = _ref_presets(cfg)
    custom_plate = tols.get("splice_mode") == "custom_plate"
    max_gap = tols.get("max_end_gap_mm")
    chain_rows = chain_rows or []
    assumption_rows = assumption_rows or []
    n_joint_ok = sum(1 for r in chain_rows if r["Status"] in ("OK", "PASS"))
    n_joint_bad = sum(1 for r in chain_rows if r["Status"].startswith(("OVERLAP", "GAP", "SLOT", "END GAP")))
    n_joint_unk = len(chain_rows) - n_joint_ok - n_joint_bad

    with PdfPages(pdf_path) as pdf:
        # ---- Page 1: Gate-Slot Column Assignment & Splice-Chain Map ----
        fig = plt.figure(figsize=(17, 11), dpi=150)
        fig.suptitle(
            f"{cfg['project']['name']} — Phase 2: 1st-Stage Piece Assignment & Splice-Chain Map",
            fontsize=13, fontweight="bold", y=0.97,
        )
        n_assigned = sum(1 for r in schedule_rows if r["Piece"] != "TBD (unsurveyed)")
        n_total = len(schedule_rows)
        n_pass_raw = sum(1 for r in schedule_rows if isinstance(r["Raw Max (mm)"], (int, float)) and r["Raw Max (mm)"] <= anchor_lim)
        n_pass_set = sum(1 for r in schedule_rows if r[tol_col] == "PASS")
        fig.text(
            0.5, 0.938,
            f"Surveyed pieces assigned: {n_assigned}/{n_total}   |   "
            f"Within {lab['anchor_tol_short']} ±{anchor_lim:.1f} mm: {n_pass_raw}/{n_assigned} as surveyed → {n_pass_set}/{n_assigned} after set shift"
            + (f"   |   {lab['second_stage_holes']}" if lab["second_stage_holes"] else "") + "\n"
            + (f"Splices: custom plates drilled to fit in the field; end gap 0–{max_gap:.0f} mm   |   " if custom_plate
               else f"Splices: standard plates, bolt play ±{tols['splice_joint_play_mm']:.1f} mm   |   ")
            + f"Joints: {n_joint_ok} OK, {n_joint_bad} need action, {n_joint_unk} not checkable "
            "(piece not surveyed or no length shot)",
            ha="center", va="center", fontsize=9.5, color="#333333", linespacing=1.5,
        )

        # Plot only the 16 main C310 columns (A-1 and A-2 across 4 slots x 2 walls)
        c310_cols = [cr for cr in col_results if "A-4" not in cr["col"]["column"]]
        ax = fig.add_axes([0.045, 0.08, 0.93, 0.80])
        ax.set_xlim(-0.6, len(c310_cols) - 0.4)
        ax.set_ylim(199.0, 230.5)
        ax.set_ylabel("Elevation (m)", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.4)

        for x_i, cr in enumerate(c310_cols):
            col = cr["col"]
            sol = cr["sol"]
            for k, t in enumerate(col["tiers"]):
                pc = assigned.get(t["pos_id"])
                tr = sol["tiers"][k]
                y0, h = t["el_bot"], t["el_top"] - t["el_bot"]
                if pc is None:
                    fc, ec = "#EEEEEE", "#999999"
                    lbl = f"{t['family']}\nTBD"
                else:
                    if tr["set_max"] <= anchor_lim:
                        fc, ec = "#D8F0DC", "#2B7A3B"
                    else:
                        fc, ec = "#F8D7DA", "#B02A37"
                    lbl = (
                        f"{pc['piece']}\n"
                        f"dX{tr['dx']:+.1f} dY{tr['dy']:+.1f}\n"
                        f"max {tr['set_max']:.2f}mm"
                        + ("" if pc["has_len"] else "\nno length shot")
                    )
                no_len = pc is not None and not pc["has_len"]
                rect = FancyBboxPatch(
                    (x_i - 0.42, y0 + 0.12), 0.84, h - 0.24,
                    boxstyle="round,pad=0.05", facecolor=fc, edgecolor=ec,
                    linewidth=1.6 if no_len else 1.2, linestyle=(0, (4, 3)) if no_len else "-",
                )
                ax.add_patch(rect)
                ax.text(x_i, y0 + h / 2.0, lbl, ha="center", va="center", fontsize=6.8, fontweight="bold")

            # Splice joint badges: end gap (custom plates) or bolt play (standard plates)
            for j, jinfo in enumerate(sol["joints"]):
                y_j = col["tiers"][j]["el_top"]
                lo_pc = assigned.get(col["tiers"][j]["pos_id"])
                hi_pc = assigned.get(col["tiers"][j + 1]["pos_id"])
                if lo_pc is None or hi_pc is None:
                    continue
                gap = jinfo["gap_mm"]
                bad = jinfo["gap_slack_mm"] > 0.05 or (not custom_plate and jinfo["slack_mm"] > 0.05)
                if custom_plate and math.isnan(gap):
                    jcol, jtxt = "#888888", "not checked"
                elif not custom_plate and not jinfo["constrained"]:
                    jcol, jtxt = "#888888", "not meas."
                else:
                    jcol = "#C00000" if bad else "#2B7A3B"
                    jtxt = f"gap {gap:.1f}" if not math.isnan(gap) else ""
                ax.plot(x_i, y_j, "o", markersize=5, color=jcol, zorder=5)
                if jtxt:
                    ax.text(x_i + 0.06, y_j + 0.15, jtxt, fontsize=5.8, color=jcol, ha="left", va="bottom", zorder=6)

        ax.set_xticks(range(len(c310_cols)))
        ax.set_xticklabels(
            [f"{cr['col']['slot']}\n{cr['col']['wall']}\n{cr['col']['column'].split()[0]}" for cr in c310_cols],
            fontsize=7.5,
        )
        # Group divider lines between gate slots
        for div in (3.5, 7.5, 11.5):
            ax.axvline(div, color="#666666", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_title("C310 Main Columns (A-1 U/S & A-2 D/S) — Assigned Piece, Install Offset (mm), Worst Anchor Residual", fontsize=10.5, pad=8)

        # Legend
        fig.text(
            0.045, 0.025,
            f"Green: worst anchor after set shift ≤ {anchor_lim:.1f} mm ({lab['anchor_tol']} pass)   |   Red: > {anchor_lim:.1f} mm ({lab['anchor_tol_short']} fail)   |   "
            "Grey: piece not yet surveyed   |   Dashed outline: no length shot   |   "
            + (f"Splice dot = channel end gap in mm: green 0–{max_gap:.0f}, red overlap or too wide, "
               "grey = not checked (no length shot)"
               if custom_plate else
               f"Splice dot: green within ±{tols['splice_joint_play_mm']:.1f} mm bolt play, red needs slotting, grey not measured"),
            fontsize=8.2, color="#444444",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 2: Clearance comparison (reference vs design hole preset) + pool summary ----
        fig = plt.figure(figsize=(17, 11), dpi=150)
        fig.suptitle(
            f"{cfg['project']['name']} — Phase 2: Anchor Error & Clearance Margin Summary",
            fontsize=13, fontweight="bold", y=0.97,
        )

        ax1 = fig.add_axes([0.06, 0.52, 0.89, 0.38])
        fams = list(piece_stats.keys())
        x = np.arange(len(fams))
        raw_maxes = [max((p["raw_max"] for p in piece_stats[f]), default=0.0) for f in fams]
        opt_maxes = [max((p["minimax_err"] for p in piece_stats[f]), default=0.0) for f in fams]
        w = 0.36
        b1 = ax1.bar(x - w / 2, raw_maxes, w, label="Worst raw 2D error (as surveyed)", color="#7A9BC2")
        b2 = ax1.bar(x + w / 2, opt_maxes, w, label="Worst shifted 2D error (optimal set)", color="#2B6CB0")
        ax1.axhline(anchor_lim, color="#D62728", linestyle="-", linewidth=1.3,
                    label=f"{lab['anchor_tol']} installed anchor (±{anchor_lim:.1f} mm)")
        rep = cfg.get("report", {})
        if ref_name in presets:
            c_ref = max_allowed_clearance(presets[ref_name])
            ax1.axhline(c_ref, color="#E69F00", linestyle="--", linewidth=1.2,
                        label=f"{rep.get('reference_label', ref_name)} radial clearance ({c_ref:.2f} mm @ 0 lean)")
        if design_name in presets:
            c_des = max_allowed_clearance(presets[design_name]) - tols["perp_mm"]
            ax1.axhline(c_des, color="#2B7A3B", linestyle="--", linewidth=1.2,
                        label=f"{rep.get('design_label', design_name)} clearance minus {tols['perp_mm']:g} mm lean ({c_des:.1f} mm)")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            if h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{f}\n({len(piece_stats[f])}/{cfg['pools'][f]['req']})" for f in fams], fontsize=8.5)
        ax1.set_ylabel("Max 2D Anchor Error (mm)", fontsize=9.5)
        ax1.set_ylim(0, max(raw_maxes + [8.2]) * 1.24)
        ax1.legend(loc="upper right", fontsize=8, ncol=2)
        ax1.set_title("Worst Piece per Pool: Raw Survey vs. Optimal Set Shift vs. Clearance Budgets", fontsize=10.5)
        ax1.grid(axis="y", linestyle=":", alpha=0.4)

        # Bottom table: pieces still > 3.0 mm even after optimal shift + standalone summary
        ax2 = fig.add_axes([0.04, 0.17, 0.92, 0.28])
        ax2.axis("off")
        flagged = [r for r in schedule_rows
                   if r[tol_col] == "FAIL" or any(k in r["Flags"] for k in ("MISSING", "splice", "end gap"))]
        if assumption_rows:
            txt = "Assumptions to confirm (not drawing values; full list in the workbook):\n" + "\n".join(
                textwrap.fill(f"•  {a['Item']}: {a['Assumption']}", width=125, subsequent_indent="    ")
                for a in assumption_rows)
            fig.text(0.045, 0.165, txt, fontsize=7.0, va="top", color="#333333")
        not_checked = [r for r in chain_rows if r["Status"].startswith("NOT CHECKED")]
        if not_checked:
            txt = ("Splice joints not checked (no length shot on a piece at this joint;\n"
                   "end gap and overlap unknown, no length assumed):\n" + "\n".join(
                       f"•  {r['Column']} {r['Joint']}: {r['Lower Piece']} / {r['Upper Piece']}" for r in not_checked))
            fig.text(0.62, 0.165, txt, fontsize=7.0, va="top", color="#555555")
        if not flagged:
            ax2.text(0.5, 0.5, f"All assigned pieces are within {lab['anchor_tol_short']} ±{anchor_lim:.1f} mm and all checkable splice joints are OK.",
                     ha="center", va="center", fontsize=11, color="#2B7A3B")
        else:
            cols_t = ["Position", "Family", "Piece", "Set dX", "Set dY", "Raw Max", "Set Max", "Clear @0", "Clear @3mm", "Flags"]
            cell_txt = [
                [r["Position"], r["Family"], r["Piece"], r["Set dX (mm)"], r["Set dY (mm)"],
                 r["Raw Max (mm)"], r["Set Max (mm)"], r["Clear @0 Lean (mm)"], r["Clear @3mm Lean (mm)"], r["Flags"]]
                for r in flagged[:14]
            ]
            col_w = [0.16, 0.08, 0.10, 0.06, 0.06, 0.07, 0.07, 0.07, 0.08, 0.25]
            tbl = ax2.table(cellText=cell_txt, colLabels=cols_t, colWidths=col_w, loc="upper center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.6)
            tbl.scale(1.0, 1.35)
            for (row_i, col_i), cell in tbl.get_celld().items():
                if row_i == 0:
                    cell.set_facecolor("#2B4C7E")
                    cell.set_text_props(color="white", fontweight="bold")
                elif row_i % 2 == 0:
                    cell.set_facecolor("#F4F6FA")
            ax2.set_title(f"Flagged pieces ({len(flagged)}; showing up to 14): over {lab['anchor_tol_short']} ±{anchor_lim:.1f} mm after set shift, "
                          "missing holes, or splice end gap out of range", fontsize=10, pad=6)

        pdf.savefig(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Field set-out sheets: target offset of every feature, in the gate-slot frame
# ---------------------------------------------------------------------------
_AXIS_IDX = {"X": 0, "Y": 1, "Z": 2}
SLOT_COLS = ("Right+ / Left- (mm)", "D/S+ / U/S- (mm)", "Up+ / Down- (mm)")


def axes_matrix(spec: dict[str, str] | None) -> np.ndarray | None:
    """3x3 matrix whose columns are the slot-frame directions of the piece's +X, +Y, +Z.

    Slot frame (looking downstream): +X right, +Y downstream, +Z up. Raises if the mapping is not a proper rotation
    (a mirror image would mean a wrong entry in slot_layout.toml [axes]).
    """
    if not spec:
        return None
    m = np.zeros((3, 3))
    for j, k in enumerate("xyz"):
        s = spec[k]
        if isinstance(s, str):                       # "+X" / "-Z" ...
            s = s.strip().upper()
            m[_AXIS_IDX[s[1]], j] = -1.0 if s[0] == "-" else 1.0
        else:                                        # exact unit vector [right, downstream, up], e.g. tilted anchors
            m[:, j] = np.asarray(s, dtype=float)
    if not np.allclose(m.T @ m, np.eye(3), atol=1e-4) or np.linalg.det(m) < 0:
        raise ValueError(f"axes {spec} is not a proper rotation (det {np.linalg.det(m):.3f})")
    return m


def resolve_axes(cfg: dict[str, Any], key: str, wall: str | None) -> np.ndarray | None:
    if not key:
        return None
    if key == "LAT":
        key = f"LAT_{wall}"
    return axes_matrix(cfg.get("axes", {}).get(key))


def _end_names(m: np.ndarray | None) -> tuple[str, str]:
    """Names of the piece's station-0 end and far end once installed."""
    if m is None:
        return "Sta 0 end", "Far end"
    d = m[:, 1]                                     # piece +Y in the slot frame
    i = int(np.argmax(np.abs(d)))
    pos = d[i] > 0
    names = {0: ("Left end", "Right end"), 1: ("U/S end", "D/S end"), 2: ("Bottom end", "Top end")}[i]
    return names if pos else (names[1], names[0])


def _num(v: float) -> float | str:
    """Rounded number for a sheet cell; blank when not known (NaN)."""
    return "" if v is None or not math.isfinite(v) else round(float(v), 1) + 0.0


def piece_field_rows(pc: dict[str, Any], shift: tuple[float, float], m: np.ndarray | None,
                     length_mm: float, origin: np.ndarray | None = None,
                     ref_offset: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Design and target position of every feature of an installed piece.

    Target = design + surveyed fabrication error + set shift, in the installed piece frame (a piece installed turned
    180 deg has its errors and stations reversed). Converted to the slot frame with `m`; the component along the
    piece's own Z (face position, out from the wall) is not covered by this survey: it stays at design.

    `origin` = slot-frame design position (mm) of the installed station-0 end (bottom / left end) on the channel
    centreline; NaN components are unknown and give blank cells. With it, every feature also gets slot coordinates
    (Design / Target X Y Z), less `ref_offset` (position of the reporting origin in the slot frame).
    """
    raw = pc["raw"]
    flip = bool(pc.get("flipped"))
    tx, ty = shift
    rows: list[dict[str, Any]] = []
    ref = np.zeros(3) if ref_offset is None else np.asarray(ref_offset, dtype=float)

    def add(feature: str, station: float, off: tuple[float, float] | None, note: str = "",
            design_x: float = 0.0) -> None:
        # Station is reported in drawing terms (from the drawing 0 end, H1 side) even for a piece installed turned.
        dwg_y = length_mm - station if flip else station
        r: dict[str, Any] = {"Feature": feature, "Station (mm)": round(dwg_y)}
        r["Piece X (mm)"] = "" if off is None else round(off[0], 1) + 0.0
        r["Piece Y (mm)"] = "" if off is None else round(off[1], 1) + 0.0
        # Piece frame (as in the shop survey and QC report): 0,0 = design position of the drawing 0 end on the
        # channel centreline, +Y toward the far end, +X toward the +X hole row. Target = design + offset.
        off_dwg = None if off is None else ((-off[0], -off[1]) if flip else off)
        r["Piece design X (mm)"] = round(design_x, 1) + 0.0
        r["Piece design Y (mm)"] = round(dwg_y, 1) + 0.0
        r["Piece target X (mm)"] = "" if off_dwg is None else round(design_x + off_dwg[0], 1) + 0.0
        r["Piece target Y (mm)"] = "" if off_dwg is None else round(dwg_y + off_dwg[1], 1) + 0.0
        face_axis = None if m is None else int(np.argmax(np.abs(m[:, 2])))   # slot axis along the piece's Z
        if off is None or m is None:
            for c in SLOT_COLS:
                r[c] = ""
        else:
            v = m @ np.array([off[0], off[1], 0.0])
            for i, c in enumerate(SLOT_COLS):
                r[c] = "face" if i == face_axis else round(float(v[i]), 1) + 0.0
        # Slot frame coordinates from the reporting origin (sill centre unless offset).
        des = tgt = None
        if m is not None and origin is not None:
            x_inst = -design_x if flip else design_x
            des = np.asarray(origin, dtype=float) + m @ np.array([x_inst, station, 0.0]) - ref
            if off is not None:
                tgt = des + m @ np.array([off[0], off[1], 0.0])
        for i, a in enumerate("XYZ"):
            r[f"Design {a} (mm)"] = "" if des is None else _num(des[i])
            r[f"Target {a} (mm)"] = "" if tgt is None else _num(tgt[i])
        r["_face_axis"] = face_axis
        r["Note"] = note
        rows.append(r)

    for h in raw["holes"]:
        st = length_mm - h["yn"] if flip else h["yn"]
        if h.get("missing"):
            add(h["id"], st, None, "not surveyed")
            continue
        ex, ey = (-h["dx"], -h["dy"]) if flip else (h["dx"], h["dy"])
        add(h["id"], st, (ex + tx, ey + ty), design_x=h["xn"])
    for s in raw.get("splice", []):
        st = length_mm - s["yn"] if flip else s["yn"]
        ex, ey = (-s["dx"], -s["dy"]) if flip else (s["dx"], s["dy"])
        side = "" if s["xn"] == 0 else ("+X" if s["xn"] > 0 else "-X")
        add(f"Splice hole{side}", st, (ex + tx, ey + ty), "surveyed", design_x=s["xn"])
    if m is not None:
        lo_name, hi_name = _end_names(m)              # physical names of installed station-0 / far ends
    else:                                             # no directions: name the ends in drawing terms
        lo_name, hi_name = ("Drawing far end", "Drawing 0 end") if flip else ("Drawing 0 end", "Drawing far end")
    bot, top = pc["end_bot"], pc["end_top"]          # survey-frame (drawing) ends
    if flip:                                          # installed turned: drawing far end is at station 0
        bot, top = (None if top is None else -top), (None if bot is None else -bot)
    add(f"{lo_name} (CL)", 0.0, None if bot is None else (tx, ty + bot), "" if bot is not None else "no length shot")
    add(f"{hi_name} (CL)", length_mm, None if top is None else (tx, ty + top),
        "" if top is not None else "no length shot")
    rows.sort(key=lambda r: -r["Station (mm)"])     # top / far end first
    return rows


def _dir_word(v: np.ndarray) -> str:
    """Plain direction of a slot-frame vector: its main component (looking downstream)."""
    i = int(np.argmax(np.abs(v)))
    word = (("right", "left"), ("downstream", "upstream"), ("up", "down"))[i][0 if v[i] > 0 else 1]
    return word if abs(v[i]) > 0.999 else f"mostly {word}"


def _piece_axes_words(m: np.ndarray | None, flip: bool) -> str:
    """Where the piece frame's +X and +Y point once installed (the drawing frame; reversed if installed turned)."""
    if m is None:
        return "piece frame directions not set"
    s = -1.0 if flip else 1.0
    return f"piece +X = {_dir_word(s * m[:, 0])}, +Y = {_dir_word(s * m[:, 1])}"


def _shift_words(m: np.ndarray | None, tx: float, ty: float) -> str:
    if m is None:
        return f"piece X {tx:+.1f}, Y {ty:+.1f} mm"
    v = m @ np.array([tx, ty, 0.0])
    words = []
    for i, (pos, neg) in enumerate((("right", "left"), ("downstream", "upstream"), ("up", "down"))):
        if abs(v[i]) >= 0.05:
            words.append(f"{abs(v[i]):.1f} {pos if v[i] > 0 else neg}")
    return ", ".join(words) if words else "none"


def build_field_sheets(cfg: dict[str, Any], p2: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Write field_setout_offsets.pdf (11x17, one sheet per column / slot) and .xlsx from a Phase 2 result."""
    pools = cfg["pools"]
    frame = cfg.get("slot_frame", {})
    assigned = p2["assigned"]
    blocks: list[dict[str, Any]] = []      # one per page: {"title", "tables": [...]}
    xrows: list[dict[str, Any]] = []

    ref = np.array([float(frame.get(f"origin_offset_{a}_mm", 0.0)) for a in "xyz"])

    def piece_table(pos_id: str, fam: str, pc: dict[str, Any] | None, shift: tuple[float, float],
                    set_max: float, m: np.ndarray | None, extra_flags: list[str],
                    origin: np.ndarray | None = None) -> dict[str, Any]:
        L = float(pools[fam]["length_mm"])
        if pc is None:
            return {"pos": pos_id, "head": f"{fam}: piece not yet surveyed", "rows": [], "flags": []}
        flags = list(extra_flags)
        if m is None:
            flags.append("directions not set: piece frame only")
        elif origin is None:
            flags.append("design position not set: no coordinates")
        elif not np.all(np.isfinite(origin)):
            missing = "/".join(a for a, v in zip("XYZ", origin) if not math.isfinite(v))
            flags.append(f"design {missing} not set: blank")
        uncertain = pools[fam].get("x_sign_unconfirmed", [])
        if any(pc["piece"].endswith(f"-{u}") or pc["piece"] == u for u in uncertain):
            flags.append(pools[fam].get("x_sign_note", labels(cfg)["x_sign_note"]))
        if pools[fam].get("assign_flag"):
            flags.append(pools[fam].get("assign_flag_short", "CHECK pool note"))
        if pc.get("flipped"):
            flags.append("installed turned 180 deg: drawing 0 end (H1) at the "
                         + (_end_names(m)[1].split()[0].lower() if m is not None else "far") + " end; "
                         "piece X / Y in the installed direction")
        rows = piece_field_rows(pc, shift, m, L, origin, ref)
        o_row = next((r for r in rows if "end" in r["Feature"].lower() and r["Piece design Y (mm)"] == 0), None)
        if o_row is None or o_row["Piece target X (mm)"] == "":
            o_txt = "drawing 0 end: no length shot"
        elif o_row["Target X (mm)"] == "" and o_row["Target Y (mm)"] == "" and o_row["Target Z (mm)"] == "":
            o_txt = (f"drawing 0 end target (piece frame): X {o_row['Piece target X (mm)']:+.1f}, "
                     f"Y {o_row['Piece target Y (mm)']:+.1f}")
        else:
            o_txt = "drawing 0 end target: " + ", ".join(
                f"{a} {o_row[f'Target {a} (mm)']:+.1f}" for a in "XYZ" if o_row[f"Target {a} (mm)"] != "")
        head = (f"{pc['piece']}  ({fam}, L {L:.0f})   {o_txt}   [{_piece_axes_words(m, bool(pc.get('flipped')))}]   "
                f"set shift: {_shift_words(m, *shift)}   "
                f"worst anchor after shift {set_max:.2f} mm{' (over 3.0)' if set_max > 3.0 + 1e-9 else ''}")
        for r in rows:
            xrows.append({"Position": pos_id, "Piece": pc["piece"], "Family": fam,
                          **{k: v for k, v in r.items() if not k.startswith("_")},
                          "Flags": "; ".join(flags)})
        return {"pos": pos_id, "head": head, "rows": rows, "flags": flags}

    for cr in p2["col_results"]:
        col, sol = cr["col"], cr["sol"]
        m = resolve_axes(cfg, col.get("axes_key", ""), col["wall"])
        tables = []
        for k, t in enumerate(col["tiers"]):
            pc = assigned.get(t["pos_id"])
            tr = sol["tiers"][k]
            flags = ["ASSUMED position"] if col.get("assumption") else []
            tables.append(piece_table(t["pos_id"], t["family"], pc, (tr["dx"], tr["dy"]),
                                      tr["set_max"], m, flags, t.get("origin")))
        blocks.append({"title": f"{col['col_id']}   (wall: {col['wall']}, looking downstream)", "tables": tables})

    by_slot: dict[str, list[dict[str, Any]]] = {}
    for st in p2["standalones"]:
        pc = assigned.get(st["pos_id"])
        m = resolve_axes(cfg, st.get("axes_key", ""), None)
        shift = (pc["opt_dx"], pc["opt_dy"]) if pc else (0.0, 0.0)
        set_max = pc["minimax_err"] if pc else float("nan")
        by_slot.setdefault(st["pos_id"].split()[0], []).append(
            piece_table(st["pos_id"], st["family"], pc, shift, set_max, m, [], st.get("origin")))
    for slot, tables in by_slot.items():
        blocks.append({"title": f"{slot}   sill and lintel", "tables": tables})

    xlsx_path = out_dir / "field_setout_offsets.xlsx"
    write_xlsx(xlsx_path, sheets={
        "Field Offsets": _sheet_spec(xrows, "Design and target coordinates of each feature (slot frame from the origin, "
                                            "and piece frame), and target offset from design, looking downstream"),
    })
    pdf_path = out_dir / "field_setout_offsets.pdf"
    _write_field_pdf(cfg, frame, blocks, pdf_path)
    return {"pdf": pdf_path, "xlsx": xlsx_path, "rows": xrows, "pages": len(blocks)}


def _write_field_pdf(cfg: dict[str, Any], frame: dict[str, Any], blocks: list[dict[str, Any]], pdf_path: Path) -> None:
    slot_head = ["Feature", "Target\nX\nRight+", "Target\nY\nD/S+", "Target\nZ\nUp+",
                 "Offset\nRight+\nLeft-", "Offset\nD/S+\nU/S-", "Offset\nUp+\nDown-", "Note"]
    piece_head = ["Feature", "Piece\ntarget\nX", "Piece\ntarget\nY", "",
                  "Offset\nRight+\nLeft-", "Offset\nD/S+\nU/S-", "Offset\nUp+\nDown-", "Note"]
    off = [float(frame.get(f"origin_offset_{a}_mm", 0.0)) for a in "xyz"]
    moved = any(abs(v) > 1e-9 for v in off)
    origin = (f"Origin 0,0,0: {frame.get('origin_note', 'slot frame origin')}"
              + (f", moved to the {labels(cfg)['origin_offset_to']} by X {off[0]:+.0f} / Y {off[1]:+.0f} / "
                 f"Z {off[2]:+.0f} mm" if moved else "")
              + ".  Each slot has its own origin (its own sill).")
    with PdfPages(pdf_path) as pdf:
        for b in blocks:
            fig = plt.figure(figsize=(17, 11), dpi=150)
            fig.suptitle(f"{cfg['project']['name']}: 1st-stage embed field set-out   |   {b['title']}",
                         fontsize=12.5, fontweight="bold", y=0.975)
            fig.text(0.5, 0.950,
                     "Target X / Y / Z = where each feature should read on the tracker when the piece is set right "
                     "(mm, looking downstream: +X right, +Y downstream, +Z up). Grey = out from the wall: not covered "
                     "by this survey, design value.",
                     ha="center", fontsize=8.4, color="#333333")
            fig.text(0.5, 0.936,
                     "Offset columns = target minus design position (the set shift plus the piece's own fabrication "
                     "error). Shot minus target = move still needed.",
                     ha="center", fontsize=8.0, color="#555555")
            fig.text(0.5, 0.922, origin, ha="center", fontsize=7.6, color="#777777")
            n = max(1, len(b["tables"]))
            gap = 0.012
            w = (0.97 - gap * (n - 1)) / n
            for i, tb in enumerate(b["tables"]):
                x0 = 0.015 + i * (w + gap)
                fig.text(x0, 0.905, tb["pos"], fontsize=9.5, fontweight="bold", va="top")
                head_txt = textwrap.fill(tb["head"], width=int(w * 17 * 72 / 4.0))
                fig.text(x0, 0.888, head_txt, fontsize=7.4, va="top")
                if tb["flags"]:
                    y_flags = 0.888 - 0.0135 * (head_txt.count("\n") + 1) - 0.003
                    fig.text(x0, y_flags, textwrap.fill("Flags: " + "; ".join(tb["flags"]), width=int(w * 17 * 72 / 4.0)),
                             fontsize=7.4, va="top", color="#B02A37")
                ax = fig.add_axes([x0, 0.03, w, 0.785])
                ax.axis("off")
                if not tb["rows"]:
                    ax.text(0.5, 0.95, "Piece not yet surveyed", ha="center", va="top", fontsize=10, color="#777777")
                    continue
                has_slot = any(r[f"Design {a} (mm)"] != "" for r in tb["rows"] for a in "XYZ")
                hdr = slot_head if has_slot else piece_head
                tcols = (["Target X (mm)", "Target Y (mm)", "Target Z (mm)"] if has_slot else
                         ["Piece target X (mm)", "Piece target Y (mm)", None])
                cells, grey = [], []
                for r in tb["rows"]:
                    vals = []
                    for i, c in enumerate(tcols):
                        v = "" if c is None else r[c]
                        if has_slot and v == "" and r[f"Design {'XYZ'[i]} (mm)"] != "":
                            # face: design value; otherwise not surveyed / no length shot: no target
                            v = r[f"Design {'XYZ'[i]} (mm)"] if r["_face_axis"] == i else "-"
                        vals.append(v if isinstance(v, str) else f"{v:.1f}")
                    cells.append([r["Feature"], *vals, r[SLOT_COLS[0]], r[SLOT_COLS[1]], r[SLOT_COLS[2]], r["Note"]])
                    grey.append(r["_face_axis"] if has_slot else None)
                widths = ([0.14, 0.11, 0.11, 0.11, 0.09, 0.09, 0.09, 0.20] if n <= 3 else
                          [0.19, 0.12, 0.12, 0.12, 0.09, 0.09, 0.09, 0.14])
                tbl = ax.table(cellText=cells, colLabels=hdr, loc="upper center", cellLoc="center", colWidths=widths)
                tbl.auto_set_font_size(False)
                fs = 6.8 if len(cells) <= 34 else 6.2
                tbl.set_fontsize(fs)
                row_h = min(0.045, 0.98 / (len(cells) + 1.6))
                for (ri, ci), cell in tbl.get_celld().items():
                    cell.set_height(row_h * (2.3 if ri == 0 else 1.0))
                    if ri == 0:
                        cell.set_facecolor("#2B4C7E")
                        cell.set_text_props(color="white", fontweight="bold")
                    elif "end" in str(cells[ri - 1][0]).lower() or "Splice" in str(cells[ri - 1][0]):
                        cell.set_facecolor("#EEF3E8")
                    elif ri % 2 == 0:
                        cell.set_facecolor("#F4F6FA")
                    if ri > 0 and grey[ri - 1] is not None and ci == 1 + grey[ri - 1]:
                        cell.set_text_props(color="#9A9A9A", fontstyle="italic")
            pdf.savefig(fig)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 3: Post-Pour Rod Projection & 2nd-Stage Fit-Up Matcher
# ---------------------------------------------------------------------------
@dataclass
class RodShot:
    slot_id: str
    rod_id: str
    x_nom: float
    y_nom: float
    x_conn: float
    y_conn: float
    lean_mm: float
    hole_preset: str


def read_postpour_rods(path: Path, default_z_conn: float = 0.0, default_preset: str = "") -> list[RodShot]:
    """Read post-pour installed 1st-stage rod survey CSV.

    Required columns:
      slot_id, rod_id, x_nom, y_nom
    And either:
      x_base, y_base, z_base, x_top, y_top, z_top  (projected linearly to z_conn)
    or:
      x_conn, y_conn
    Optional columns: z_conn, hole_preset
    """
    rods: list[RodShot] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            slot_id = row["slot_id"].strip()
            rod_id = row["rod_id"].strip()
            x_nom = float(row["x_nom"])
            y_nom = float(row["y_nom"])
            z_conn = float(row["z_conn"]) if row.get("z_conn") else default_z_conn
            preset = row.get("hole_preset", "").strip() or default_preset

            if row.get("x_base") and row.get("x_top"):
                xb, yb, zb = float(row["x_base"]), float(row["y_base"]), float(row["z_base"])
                xt, yt, zt = float(row["x_top"]), float(row["y_top"]), float(row["z_top"])
                dz = zt - zb
                if abs(dz) < 1e-6:
                    xc, yc = xb, yb
                else:
                    t = (z_conn - zb) / dz
                    xc = xb + t * (xt - xb)
                    yc = yb + t * (yt - yb)
                lean = math.hypot(xc - xb, yc - yb)
            else:
                xc, yc = float(row["x_conn"]), float(row["y_conn"])
                lean = float(row.get("lean_mm") or 0.0)

            rods.append(RodShot(slot_id, rod_id, x_nom, y_nom, xc, yc, lean, preset))
    return rods


def read_guide_holes(path: Path) -> dict[str, dict[str, tuple[float, float]]]:
    """Read optional 2nd-stage guide hole survey CSV: guide_id, hole_id, dx_hole, dy_hole (or x_meas, y_meas, x_nom, y_nom)."""
    guides: dict[str, dict[str, tuple[float, float]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gid = row["guide_id"].strip()
            hid = row["hole_id"].strip()
            if row.get("dx_hole") not in (None, ""):
                dxh, dyh = float(row["dx_hole"]), float(row["dy_hole"])
            else:
                dxh = float(row["x_meas"]) - float(row["x_nom"])
                dyh = float(row["y_meas"]) - float(row["y_nom"])
            guides.setdefault(gid, {})[hid] = (dxh, dyh)
    return guides


def fit_guide_to_rods(
    rods: list[RodShot],
    guide_hole_offsets: dict[str, tuple[float, float]],
    presets: dict[str, dict[str, Any]],
    max_shift_mm: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a 2nd-stage guide segment against a slot's installed rods.

    If max_shift_mm > 0, solves a small LP for rigid guide shift (gx, gy) within
    || (gx, gy) ||_2 <= max_shift_mm maximizing minimum rod clearance.
    """
    # Relative rod offset vs guide hole when guide shift is (gx, gy):
    # rod_rel = (x_conn - x_nom) - (dx_hole + gx) = base_dx - gx
    base_rels = []
    for r in rods:
        dxh, dyh = guide_hole_offsets.get(r.rod_id, (0.0, 0.0))
        base_rels.append((r, (r.x_conn - r.x_nom) - dxh, (r.y_conn - r.y_nom) - dyh))

    if max_shift_mm <= 1e-9 or not base_rels:
        gx, gy = 0.0, 0.0
    else:
        # Maximize m (minimum clearance) subject to ||(gx, gy)|| <= max_shift_mm
        # For each rod, approximate clearance with 16-gon on (base_dx - gx, base_dy - gy)
        # (for slots, project onto across-slot and along-slot bounds directly)
        # Variables: [gx, gy, m] -> minimize -m
        c = np.array([0.0, 0.0, -1.0])
        A_rows, b_rows = [], []
        for cs, sn in zip(_COS, _SIN):
            A_rows.append([cs, sn, 0.0])
            b_rows.append(max_shift_mm)
        for r, bdx, bdy in base_rels:
            pr = presets[r.hole_preset]
            rc = max_allowed_clearance(pr)
            if pr.get("shape") == "slot":
                half_run = max(0.0, (pr["length_mm"] - pr["width_mm"]) / 2.0)
                axis = pr.get("slot_axis", "Y").upper()
                for cs, sn in zip(_COS, _SIN):
                    # Support function of stadium: rc + half_run * |sn| (for Y-slot)
                    supp = rc + half_run * (abs(sn) if axis == "Y" else abs(cs))
                    # cs*(bdx - gx) + sn*(bdy - gy) + m <= supp
                    A_rows.append([-cs, -sn, 1.0])
                    b_rows.append(supp - (cs * bdx + sn * bdy))
            else:
                for cs, sn in zip(_COS, _SIN):
                    A_rows.append([-cs, -sn, 1.0])
                    b_rows.append(rc - (cs * bdx + sn * bdy))
        res = linprog(c, A_ub=np.array(A_rows), b_ub=np.array(b_rows),
                      bounds=[(-max_shift_mm, max_shift_mm), (-max_shift_mm, max_shift_mm), (None, None)],
                      method="highs")
        gx, gy = (float(res.x[0]), float(res.x[1])) if res.success else (0.0, 0.0)

    rod_results = []
    for r, bdx, bdy in base_rels:
        pr = presets[r.hole_preset]
        rel_x, rel_y = bdx - gx, bdy - gy
        cl = hole_clearance(rel_x, rel_y, pr)
        rod_results.append({
            "rod": r,
            "rel_x": rel_x,
            "rel_y": rel_y,
            **cl,
        })

    min_cl = min((rr["clearance_mm"] for rr in rod_results), default=float("nan"))
    worst_rr = min(rod_results, key=lambda rr: rr["clearance_mm"]) if rod_results else None
    return {
        "gx": gx,
        "gy": gy,
        "shift_mag": math.hypot(gx, gy),
        "min_clearance_mm": min_cl,
        "worst_rod": worst_rr["rod"].rod_id if worst_rr else "-",
        "rods": rod_results,
    }


def run_phase3(
    cfg: dict[str, Any],
    rods_csv: Path,
    out_dir: Path,
    guides_csv: Path | None = None,
    allow_swap: bool = False,
    max_guide_shift_mm: float | None = None,
) -> dict[str, Any]:
    """Run Phase 3 post-pour & 2nd-stage fit-up matching and generate reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    presets = cfg["hole_presets"]
    tols = cfg["tolerances"]
    shift_budget = float(tols["guide_shift_mm"])
    lab = labels(cfg)
    min_margin = float(tols["min_field_margin_mm"])
    shift_lim = float(tols["default_guide_shift_mm"]) if max_guide_shift_mm is None else float(max_guide_shift_mm)

    rep = cfg.get("report", {})
    rods = read_postpour_rods(rods_csv, default_z_conn=float(rep.get("default_connection_z_mm", 0.0)),
                              default_preset=rep.get("design_preset", ""))
    by_slot: dict[str, list[RodShot]] = {}
    for r in rods:
        by_slot.setdefault(r.slot_id, []).append(r)
    slot_ids = sorted(by_slot.keys())

    if guides_csv is not None:
        guides = read_guide_holes(guides_csv)
        guide_ids = sorted(guides.keys())
    else:
        guides = {sid: {} for sid in slot_ids}
        guide_ids = list(slot_ids)

    # Pairing: fixed 1-to-1 (shop match-marks) or global optimal swap across guides
    if allow_swap and len(slot_ids) == len(guide_ids) and len(slot_ids) > 1:
        n = len(slot_ids)
        fits_cache = {}
        cost = np.zeros((n, n))
        for i, sid in enumerate(slot_ids):
            for j, gid in enumerate(guide_ids):
                fit = fit_guide_to_rods(by_slot[sid], guides[gid], presets, max_shift_mm=shift_lim)
                fits_cache[(sid, gid)] = fit
                # Strongly penalize binding (<0) and tight (<min_margin), then maximize min_clearance
                mc = fit["min_clearance_mm"]
                pen = 0.0
                if mc < 0:
                    pen += 1000.0 * abs(mc)
                elif mc < min_margin:
                    pen += 50.0 * (min_margin - mc)
                cost[i, j] = pen - mc
        r_ind, c_ind = linear_sum_assignment(cost)
        pairs = [(slot_ids[i], guide_ids[j], fits_cache[(slot_ids[i], guide_ids[j])]) for i, j in zip(r_ind, c_ind)]
    else:
        pairs = []
        for idx, sid in enumerate(slot_ids):
            gid = sid if sid in guides else guide_ids[idx % len(guide_ids)]
            fit = fit_guide_to_rods(by_slot[sid], guides[gid], presets, max_shift_mm=shift_lim)
            pairs.append((sid, gid, fit))

    summary_rows = []
    rod_rows = []
    rework_rows = []

    for sid, gid, fit in pairs:
        n_bind = sum(1 for rr in fit["rods"] if rr["clearance_mm"] < 0.0)
        n_tight = sum(1 for rr in fit["rods"] if 0.0 <= rr["clearance_mm"] < min_margin)
        status = "FAIL (BIND)" if n_bind else ("TIGHT" if n_tight else "PASS")
        pct_budget = (fit["shift_mag"] / shift_budget * 100.0) if shift_budget > 0 else 0.0
        summary_rows.append({
            "Slot": sid, "Guide Segment": gid, "Rods": len(fit["rods"]),
            "Guide Shift dX (mm)": round(fit["gx"], 2), "Guide Shift dY (mm)": round(fit["gy"], 2),
            f"{lab['guide_tol_short']} Budget Used (%)": round(pct_budget, 1),
            "Min Clearance (mm)": round(fit["min_clearance_mm"], 2),
            "Worst Rod": fit["worst_rod"],
            "Binding (<0)": n_bind, f"Tight (<{min_margin:.0f}mm)": n_tight,
            "Status": status,
        })

        for rr in fit["rods"]:
            r = rr["rod"]
            cl = rr["clearance_mm"]
            wm = rr["washer_margin_mm"]
            st = "BIND" if cl < 0 else ("TIGHT" if cl < min_margin else "PASS")
            rod_rows.append({
                "Slot": sid, "Guide": gid, "Rod ID": r.rod_id, "Hole Preset": r.hole_preset,
                "Offset X (mm)": round(rr["rel_x"], 2), "Offset Y (mm)": round(rr["rel_y"], 2),
                "Lean (mm)": round(r.lean_mm, 2),
                "Clearance (mm)": round(cl, 2), "Washer Margin (mm)": round(wm, 2),
                "Status": st,
            })
            if cl < min_margin:
                need_mm = max(0.0, min_margin - cl)
                ang_deg = math.degrees(math.atan2(rr["ry"], rr["rx"])) if rr["dist_to_seg_mm"] > 1e-6 else 0.0
                # Check if a shift within the 2nd-stage position budget would fix this segment if not already used
                action = "Targeted hole enlargement / slotting (RFI)" if cl < 0 else "Monitor / verify washer bearing"
                if shift_lim == 0.0 and cl < 0:
                    alt = fit_guide_to_rods(by_slot[sid], guides[gid], presets, max_shift_mm=shift_budget)
                    if alt["min_clearance_mm"] >= 0:
                        action = f"Resolves with guide shift ({alt['gx']:+.1f}, {alt['gy']:+.1f} mm; {alt['shift_mag']/shift_budget*100:.0f}% of {lab['guide_tol_short']} ±{shift_budget:g}mm)"
                rework_rows.append({
                    "Slot": sid, "Guide": gid, "Rod ID": r.rod_id, "Hole Preset": r.hole_preset,
                    "Clearance (mm)": round(cl, 2),
                    "Enlarge to Reach 2mm Margin (mm)": round(need_mm, 2),
                    "Direction (dX, dY)": f"({rr['rx']:+.1f}, {rr['ry']:+.1f})",
                    "Angle (deg)": round(ang_deg, 1),
                    "Recommended Action": action,
                })

    xlsx_path = out_dir / "phase3_fitup_schedule.xlsx"
    write_xlsx(
        xlsx_path,
        sheets={
            labels(cfg)["phase3_summary_sheet"]: _sheet_spec(summary_rows, "Phase 3: Post-Pour 2nd-Stage Fit-Up Summary"),
            "Per-Rod Clearances": _sheet_spec(rod_rows, "Per-Rod Clearances at Connection Plane"),
            "Rework & Hole Enlargement": _sheet_spec(
                rework_rows or [{"Note": "No rods below minimum field margin."}],
                "Targeted Rework & Hole-Enlargement Schedule",
            ),
        },
    )

    pdf_path = out_dir / "phase3_fitup_report.pdf"
    _write_phase3_pdf(cfg, pairs, summary_rows, rework_rows, allow_swap, shift_lim, pdf_path)

    return {
        "xlsx": xlsx_path,
        "pdf": pdf_path,
        "summary_rows": summary_rows,
        "rod_rows": rod_rows,
        "rework_rows": rework_rows,
    }


def _write_phase3_pdf(
    cfg: dict[str, Any],
    pairs: list[tuple[str, str, dict[str, Any]]],
    summary_rows: list[dict[str, Any]],
    rework_rows: list[dict[str, Any]],
    allow_swap: bool,
    shift_lim: float,
    pdf_path: Path,
) -> None:
    """Render 11x17 landscape PDF for Phase 3 post-pour / 2nd-stage fit-up."""
    min_margin = float(cfg["tolerances"]["min_field_margin_mm"])
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(17, 11), dpi=150)
        mode = "FREE SWAP" if allow_swap else "FIXED MATCH-MARKS"
        fig.suptitle(
            f"{cfg['project']['name']} — Phase 3: Post-Pour 2nd-Stage Fit-Up Report ({mode}, max shift {shift_lim:.1f} mm)",
            fontsize=13, fontweight="bold", y=0.97,
        )
        # Bar chart of min clearance per slot
        ax1 = fig.add_axes([0.06, 0.56, 0.89, 0.34])
        labels = [f"{sid}\n← {gid}" for sid, gid, _ in pairs]
        mins = [fit["min_clearance_mm"] for _, _, fit in pairs]
        colors = ["#D62728" if m < 0 else ("#E6B800" if m < min_margin else "#2B7A3B") for m in mins]
        bars = ax1.bar(range(len(pairs)), mins, color=colors, width=0.55)
        ax1.axhline(0.0, color="#000000", linewidth=1.2)
        ax1.axhline(min_margin, color="#E69F00", linestyle="--", linewidth=1.1, label=f"Min field margin ({min_margin:.1f} mm)")
        for b, m in zip(bars, mins):
            va = "bottom" if m >= 0 else "top"
            dy = 0.25 if m >= 0 else -0.25
            ax1.text(b.get_x() + b.get_width() / 2, m + dy, f"{m:+.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
        ax1.set_xticks(range(len(pairs)))
        ax1.set_xticklabels(labels, fontsize=8.5)
        ax1.set_ylabel("Worst Rod Clearance (mm)", fontsize=9.5)
        ax1.set_title("Minimum Rod-to-Hole Clearance per Gate Segment", fontsize=10.5)
        ax1.legend(loc="upper right", fontsize=8.5)
        ax1.grid(axis="y", linestyle=":", alpha=0.4)

        # Rework table
        ax2 = fig.add_axes([0.04, 0.06, 0.92, 0.42])
        ax2.axis("off")
        if not rework_rows:
            ax2.text(0.5, 0.5, "ALL RODS PASS — Zero binding and all clearances ≥ 2.0 mm.", ha="center", va="center",
                     fontsize=12, fontweight="bold", color="#2B7A3B")
        else:
            cols_t = list(rework_rows[0].keys())
            cell_txt = [[r[c] for c in cols_t] for r in rework_rows[:16]]
            col_w = [0.16, 0.08, 0.10, 0.06, 0.06, 0.07, 0.07, 0.07, 0.08, 0.25]
            tbl = ax2.table(cellText=cell_txt, colLabels=cols_t, colWidths=col_w, loc="upper center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.5)
            tbl.scale(1.0, 1.4)
            for (row_i, _), cell in tbl.get_celld().items():
                if row_i == 0:
                    cell.set_facecolor("#8B1E1E")
                    cell.set_text_props(color="white", fontweight="bold")
                elif row_i % 2 == 0:
                    cell.set_facecolor("#FDF2F2")
            ax2.set_title(f"Rework / Hole-Enlargement Schedule ({len(rework_rows)} rod(s) below {min_margin:.1f} mm margin)", fontsize=10.5, pad=6)
        pdf.savefig(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trackerqc", description="Embed fit-up planning")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("assign", help="Phase 2: piece assignment, splice joints, field set-out sheets")
    p2.add_argument("layout", type=Path, help="Layout TOML")
    p2.add_argument("--out", type=Path, default=None, help="Output folder (default: [paths] out_dir in the layout)")

    p3 = sub.add_parser("match", help="Phase 3: post-pour rod projection & 2nd-stage fit-up matching")
    p3.add_argument("layout", type=Path, help="Layout TOML")
    p3.add_argument("--rods", type=Path, required=True, help="Post-pour installed rod CSV")
    p3.add_argument("--guides", type=Path, default=None, help="Optional 2nd-stage guide hole survey CSV")
    p3.add_argument("--allow-swap", action="store_true", help="Allow reassigning 2nd-stage guides across slots")
    p3.add_argument("--max-guide-shift", type=float, default=None, help="Max rigid 2nd-stage shift (mm; default from config)")
    p3.add_argument("--out", type=Path, default=None, help="Output folder (default: [paths] out_dir in the layout)")

    args = ap.parse_args(argv)
    cfg = load_layout(args.layout)
    out = args.out or _layout_path(cfg, "out_dir", "out")
    out.mkdir(parents=True, exist_ok=True)
    tol_col = _tol_col(cfg)

    if args.cmd == "assign":
        by_fam = load_surveyed_pieces(cfg, list(cfg["pools"].keys()))
        res = run_phase2(cfg, by_fam, out)
        n_assigned = sum(1 for r in res["schedule_rows"] if r["Piece"] != "TBD (unsurveyed)")
        n_pass = sum(1 for r in res["schedule_rows"] if r[tol_col] == "PASS")
        n_fail = sum(1 for r in res["schedule_rows"] if r[tol_col] == "FAIL")
        joint_status: dict[str, int] = {}
        for r in res["chain_rows"]:
            key = r["Status"].split(" (")[0]
            joint_status[key] = joint_status.get(key, 0) + 1
        print(f"Phase 2 complete: {n_assigned}/{len(res['schedule_rows'])} positions assigned "
              f"({n_pass} PASS, {n_fail} FAIL on {tol_col}).")
        print("  Splice joints: " + ", ".join(f"{v} {k}" for k, v in sorted(joint_status.items())))
        print(f"  PDF:   {res['pdf']}")
        print(f"  Excel: {res['xlsx']}")
        fs = build_field_sheets(cfg, res, out)
        print(f"Field set-out sheets: {fs['pages']} sheets, {len(fs['rows'])} feature rows.")
        print(f"  PDF:   {fs['pdf']}")
        print(f"  Excel: {fs['xlsx']}")
        return 0

    if args.cmd == "match":
        res = run_phase3(cfg, args.rods, out, guides_csv=args.guides,
                         allow_swap=args.allow_swap, max_guide_shift_mm=args.max_guide_shift)
        print(f"Phase 3 complete: {len(res['summary_rows'])} segments, {len(res['rework_rows'])} rework/tight rods.")
        print(f"  PDF:   {res['pdf']}")
        print(f"  Excel: {res['xlsx']}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
