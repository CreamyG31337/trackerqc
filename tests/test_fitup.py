"""Tests for trackerqc.fitup on the example layout and made-up survey files."""
from __future__ import annotations

import csv
import math
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest

from trackerqc import fitup as ft

from synth import write_example_data

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _cfg():
    return ft.load_layout(EXAMPLES / "layout.example.toml")


@pytest.fixture()
def layout_dir(tmp_path: Path) -> Path:
    for name in ("families.example.toml", "layout.example.toml"):
        shutil.copy(EXAMPLES / name, tmp_path / name)
    write_example_data(tmp_path / "data")
    return tmp_path


def test_layout_counts_match_pools():
    cfg = _cfg()
    cols, standalones = ft.expand_layout(cfg)
    counts: dict[str, int] = {}
    for col in cols:
        for t in col["tiers"]:
            assert t["hole_preset"] in cfg["hole_presets"]
            counts[t["family"]] = counts.get(t["family"], 0) + 1
    for st in standalones:
        counts[st["family"]] = counts.get(st["family"], 0) + 1
    for fam, pcfg in cfg["pools"].items():
        assert counts[fam] == pcfg["req"], f"Pool {fam}: layout has {counts[fam]}, pool req={pcfg['req']}"


def test_hole_and_slot_clearances():
    presets = _cfg()["hole_presets"]
    p46 = presets["round_46"]                       # 46 mm hole, 25.4 mm rod -> 10.3 mm radial clearance
    assert ft.hole_clearance(0.0, 0.0, p46)["clearance_mm"] == pytest.approx(10.3, abs=1e-6)
    assert ft.hole_clearance(10.3, 0.0, p46)["clearance_mm"] == pytest.approx(0.0, abs=1e-6)
    assert ft.hole_clearance(11.3, 0.0, p46)["clearance_mm"] == pytest.approx(-1.0, abs=1e-6)
    s = presets["slot_46x71"]                       # 46 x 71.4 slot along Y: 10.3 across, 23.0 along
    assert ft.hole_clearance(10.3, 0.0, s)["clearance_mm"] == pytest.approx(0.0, abs=1e-6)
    assert ft.hole_clearance(0.0, 23.0, s)["clearance_mm"] == pytest.approx(0.0, abs=1e-6)
    assert ft.hole_clearance(0.0, 12.7, s)["clearance_mm"] == pytest.approx(10.3, abs=1e-6)
    s2 = presets["slot_59x97"]                      # 58.7 x 96.8 slot, 38.1 rod: 10.3 across, 29.35 along
    assert ft.hole_clearance(10.3, 0.0, s2)["clearance_mm"] == pytest.approx(0.0, abs=1e-6)
    assert ft.hole_clearance(0.0, 29.35, s2)["clearance_mm"] == pytest.approx(0.0, abs=1e-6)
    a = presets["round_59_assumed"]
    assert a["assumption"] is True
    assert ft.hole_clearance(0.0, 0.0, a)["clearance_mm"] == pytest.approx(10.3, abs=1e-6)


def test_column_chain_lp_respects_splice_play():
    # Tier 1 wants dy = +2.0; Tier 2 wants dy = -2.0; splice play = 1.6 mm -> coupled
    tiers = [
        {"errors": [(0.0, -2.0), (0.0, -2.0)], "splice_bot": None, "splice_top": (0.0, 0.0)},
        {"errors": [(0.0, +2.0), (0.0, +2.0)], "splice_bot": (0.0, 0.0), "splice_top": None},
    ]
    sol = ft.solve_column_chain(tiers, splice_play_mm=1.6)
    assert sol["joints"][0]["constrained"] is True
    assert sol["joints"][0]["mismatch_mm"] <= 1.6 + 1e-3
    assert sol["joints"][0]["slack_mm"] <= 1e-3
    assert sol["col_max_err"] == pytest.approx(1.2, abs=0.05)   # dy +0.8 / -0.8 -> 1.2 mm left on both tiers


def test_custom_plate_decouples_but_keeps_end_gap():
    tiers = [
        {"errors": [(0.0, -2.0)], "splice_bot": None, "splice_top": None},
        {"errors": [(0.0, +2.0)], "splice_bot": None, "splice_top": None},
    ]
    sol = ft.solve_column_chain(tiers, splice_play_mm=1.6, joint_gap_base=[5.0], max_gap_mm=20.0)
    assert sol["col_max_err"] == pytest.approx(0.0, abs=0.05)
    assert sol["joints"][0]["gap_mm"] == pytest.approx(1.0, abs=0.05)
    assert sol["joints"][0]["gap_slack_mm"] == pytest.approx(0.0, abs=1e-6)
    sol = ft.solve_column_chain(tiers, splice_play_mm=1.6, joint_gap_base=[1.0], max_gap_mm=20.0)
    assert sol["joints"][0]["gap_mm"] >= -1e-6                   # ends must not overlap
    assert sol["col_max_err"] == pytest.approx(1.5, abs=0.05)


def test_piece_end_offsets_and_names():
    assert ft.piece_end_offsets({"flip": False, "has_len": True, "dL": -4.0}) == (0.0, -4.0)
    assert ft.piece_end_offsets({"flip": True, "has_len": True, "dL": -4.0}) == (4.0, 0.0)
    assert ft.piece_end_offsets({"flip": False, "has_len": False, "dL": float("nan")}) == (0.0, None)
    assert ft.piece_end_offsets({"flip": True, "has_len": False, "dL": float("nan")}) == (None, 0.0)
    assert ft.piece_display_name("pt9", "A") == "A-pt9"
    assert ft.piece_display_name("A-3", "A") == "A-3"


def test_axes_are_rotations_and_directions():
    cfg = _cfg()
    for key, spec in cfg["axes"].items():
        assert ft.axes_matrix(spec) is not None, key
    us = ft.resolve_axes(cfg, "US", "Left")
    assert list(us @ [0, 1, 0]) == [0, 0, 1]          # piece +Y up
    assert list(us @ [1, 0, 0]) == [-1, 0, 0]         # piece +X left
    with pytest.raises(ValueError):
        ft.axes_matrix({"x": "+X", "y": "+Y", "z": "-Z"})   # mirror image
    tilted = {"x": [0.0, 0.984808, 0.173648], "y": [1.0, 0.0, 0.0], "z": [0.0, 0.173648, -0.984808]}
    z = ft.axes_matrix(tilted) @ [0, 0, 1]
    assert math.degrees(math.atan2(z[1], -z[2])) == pytest.approx(10.0, abs=0.01)


def test_piece_field_rows_targets():
    pc = {"raw": {"holes": [{"id": "H1+X", "yn": 300.0, "xn": 80.0, "dx": 1.0, "dy": -2.0, "missing": False},
                            {"id": "H2+X", "yn": 700.0, "xn": 80.0, "missing": True}],
                  "splice": []},
          "flipped": False, "end_bot": 0.0, "end_top": -3.0}
    m = ft.resolve_axes(_cfg(), "US", "Left")
    rows = {r["Feature"]: r for r in ft.piece_field_rows(pc, (0.5, 2.0), m, 1000.0)}
    h1 = rows["H1+X"]
    assert h1["Piece X (mm)"] == 1.5 and h1["Piece Y (mm)"] == 0.0
    assert h1[ft.SLOT_COLS[0]] == -1.5                # piece +X = left
    assert h1[ft.SLOT_COLS[1]] == "face"
    assert h1[ft.SLOT_COLS[2]] == 0.0
    assert rows["H2+X"]["Note"] == "not surveyed"
    assert rows["Top end (CL)"][ft.SLOT_COLS[2]] == -1.0
    assert rows["Bottom end (CL)"][ft.SLOT_COLS[2]] == 2.0
    assert (h1["Piece design X (mm)"], h1["Piece design Y (mm)"]) == (80.0, 300.0)
    assert (h1["Piece target X (mm)"], h1["Piece target Y (mm)"]) == (81.5, 300.0)
    assert h1["Design X (mm)"] == "" and h1["Target X (mm)"] == ""        # no design position given
    b = rows["Bottom end (CL)"]
    assert (b["Piece target X (mm)"], b["Piece target Y (mm)"]) == (0.5, 2.0)
    rf = {r["Feature"]: r for r in ft.piece_field_rows(dict(pc, flipped=True), (-0.5, -2.0), m, 1000.0)}
    assert (rf["H1+X"]["Piece design Y (mm)"], rf["H1+X"]["Piece target X (mm)"],
            rf["H1+X"]["Piece target Y (mm)"]) == (300.0, 81.5, 300.0)


def test_piece_field_rows_slot_coordinates():
    """Coordinates from the slot origin: design position of the piece's bottom end + rotated piece offsets."""
    pc = {"raw": {"holes": [{"id": "H1+X", "yn": 300.0, "xn": 80.0, "dx": 1.0, "dy": -2.0, "missing": False},
                            {"id": "H2+X", "yn": 700.0, "xn": 80.0, "missing": True}],
                  "splice": []},
          "flipped": False, "end_bot": 0.0, "end_top": None}
    m = ft.resolve_axes(_cfg(), "US", "Left")          # piece +X = left, +Y = up, rods downstream
    origin = np.array([2500.0, -550.0, 8175.0])
    rows = {r["Feature"]: r for r in ft.piece_field_rows(pc, (0.5, 2.0), m, 1000.0, origin, np.array([0.0, 10.0, 0.0]))}
    h1 = rows["H1+X"]
    assert [h1[f"Design {a} (mm)"] for a in "XYZ"] == [2420.0, -560.0, 8475.0]
    assert [h1[f"Target {a} (mm)"] for a in "XYZ"] == [2418.5, -560.0, 8475.0]   # 1.5 toward piece +X = left
    assert rows["H2+X"]["Design Z (mm)"] == 8875.0 and rows["H2+X"]["Target Z (mm)"] == ""
    assert rows["Top end (CL)"]["Target Z (mm)"] == ""                             # no length shot
    assert rows["Bottom end (CL)"]["Target Z (mm)"] == 8177.0
    nan_y = {r["Feature"]: r for r in ft.piece_field_rows(pc, (0.5, 2.0), m, 1000.0,
                                                         np.array([2500.0, float("nan"), 8175.0]))}
    assert nan_y["H1+X"]["Design Y (mm)"] == "" and nan_y["H1+X"]["Target X (mm)"] == 2418.5


def test_assign_end_to_end(layout_dir: Path):
    out = layout_dir / "out"
    assert ft.main(["assign", str(layout_dir / "layout.example.toml"), "--out", str(out)]) == 0
    for name in ("phase2_assignment_schedule.xlsx", "phase2_assignment_report.pdf",
                 "field_setout_offsets.xlsx", "field_setout_offsets.pdf"):
        assert (out / name).exists(), name
    cfg = ft.load_layout(layout_dir / "layout.example.toml")
    res = ft.run_phase2(cfg, ft.load_surveyed_pieces(cfg), out)
    placed = [r for r in res["schedule_rows"] if r["Piece"] != "TBD (unsurveyed)"]
    assert len(placed) == 4
    tol_col = "Tol <=3mm"
    assert all(r[tol_col] == "PASS" for r in placed)
    # Every joint is either checked OK or not checkable (a piece without a length shot at that end); none overlap.
    assert all(r["Status"] in ("OK", "NOT CHECKED (no length shot)") for r in res["chain_rows"])
    # Field sheets: coordinates from the slot origin; UPPER tier bottom at EL 103.000 -> Z 3000 above the datum.
    fs = ft.build_field_sheets(cfg, res, out)
    upper_right = [r for r in fs["rows"] if r["Position"] == "S1 Right US T2" and r["Feature"].startswith("H")]
    assert upper_right and all(r["Design X (mm)"] == 1500.0 - r["Piece design X (mm)"] for r in upper_right)
    assert all(r["Design Z (mm)"] == 3000.0 + r["Piece design Y (mm)"] for r in upper_right)
    assert all(r["Design Y (mm)"] == -400.0 for r in upper_right)


def test_phase3_postpour_swap_and_rework(tmp_path: Path):
    cfg = _cfg()
    rods_csv = tmp_path / "rods.csv"
    guides_csv = tmp_path / "guides.csv"
    with rods_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slot_id", "rod_id", "x_nom", "y_nom", "x_base", "y_base", "z_base", "x_top", "y_top", "z_top", "z_conn", "hole_preset"])
        w.writerow(["Slot-A", "R1", 80.0, 500.0, 82.0, 500.0, 0.0, 92.0, 500.0, 218.0, 218.0, "round_46"])
        w.writerow(["Slot-A", "R2", -80.0, 500.0, -80.0, 500.0, 0.0, -80.0, 500.0, 218.0, 218.0, "round_46"])
        w.writerow(["Slot-B", "R1", 80.0, 500.0, 76.0, 500.0, 0.0, 76.0, 500.0, 218.0, 218.0, "round_46"])
        w.writerow(["Slot-B", "R2", -80.0, 500.0, -80.0, 500.0, 0.0, -80.0, 500.0, 218.0, 218.0, "round_46"])
    with guides_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["guide_id", "hole_id", "dx_hole", "dy_hole"])
        w.writerow(["Guide-1", "R1", -4.0, 0.0])
        w.writerow(["Guide-1", "R2", 0.0, 0.0])
        w.writerow(["Guide-2", "R1", +6.0, 0.0])
        w.writerow(["Guide-2", "R2", 0.0, 0.0])
    # Fixed pairing (Slot-A -> Guide-1): 12 - (-4) = 16 mm off -> clearance 10.3 - 16 = -5.7 mm (binds)
    res_fixed = ft.run_phase3(cfg, rods_csv, tmp_path / "fixed", guides_csv=guides_csv, allow_swap=False, max_guide_shift_mm=0.0)
    assert any(r["Status"] == "FAIL (BIND)" for r in res_fixed["summary_rows"])
    assert res_fixed["rework_rows"][0]["Clearance (mm)"] == pytest.approx(-5.7, abs=0.05)
    # Free swap (Slot-A -> Guide-2, Slot-B -> Guide-1): no binding
    res_swap = ft.run_phase3(cfg, rods_csv, tmp_path / "swap", guides_csv=guides_csv, allow_swap=True, max_guide_shift_mm=0.0)
    assert all(r["Status"] == "PASS" for r in res_swap["summary_rows"])
    assert len(res_swap["rework_rows"]) == 0
    assert res_swap["pdf"].exists() and res_swap["xlsx"].exists()
