"""Tests for trackerqc.embeds on made-up survey files."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from trackerqc import embeds

from synth import write_example_data

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture()
def cfg_dir(tmp_path: Path) -> Path:
    shutil.copy(EXAMPLES / "families.example.toml", tmp_path / "families.toml")
    write_example_data(tmp_path / "data")
    return tmp_path


def test_known_shift_and_length(cfg_dir: Path):
    embeds.load_config(cfg_dir / "families.toml")
    pieces = {p["piece"]: p for ps in embeds.load_pieces().values() for p in ps}
    p = pieces["LOWER-1"]
    assert not p["flip"]
    assert p["n_meas"] == 12 and not p["missing"]
    assert p["mean_dx"] == pytest.approx(0.4, abs=1e-6)
    assert p["mean_dy"] == pytest.approx(-1.0, abs=1e-6)
    assert p["true_len"] == pytest.approx(2998.0, abs=1e-6)      # Y 3001 - 3.0 length offset
    assert p["dL"] == pytest.approx(-2.0, abs=1e-6) and not p["len_ok"]
    assert p["max_d"] == pytest.approx((0.4 ** 2 + 1.0 ** 2) ** 0.5, abs=1e-6)
    assert p["bf_max"] == pytest.approx(0.0, abs=1e-6)            # all holes moved together
    assert len(p["splice"]) == 2


def test_one_bad_hole_shows_in_best_fit(cfg_dir: Path):
    embeds.load_config(cfg_dir / "families.toml")
    p = {p["piece"]: p for p in embeds.load_pieces(["LOWER"])["LOWER"]}["LOWER-2"]
    assert p["max_d_hole"] == "H2-X"                               # 3rd shot = station 2, -X side
    assert p["max_d"] == pytest.approx(((2.5 - 0.3) ** 2 + 0.5 ** 2) ** 0.5, abs=1e-6)
    assert p["n_gt3_raw"] == 0 and p["bf_max"] > 2.0


def test_reversed_survey_is_turned_into_drawing_frame(cfg_dir: Path):
    embeds.load_config(cfg_dir / "families.toml")
    p = {p["piece"]: p for p in embeds.load_pieces(["UPPER"])["UPPER"]}["UPPER-1"]
    assert p["flip"]                                               # asymmetric pattern matched both ways
    assert p["mean_dx"] == pytest.approx(0.2, abs=1e-6)
    assert p["mean_dy"] == pytest.approx(-0.6, abs=1e-6)
    assert p["dL"] == pytest.approx(-1.5, abs=1e-6)


def test_missing_hole_and_no_length_shot(cfg_dir: Path):
    embeds.load_config(cfg_dir / "families.toml")
    p = {p["piece"]: p for p in embeds.load_pieces(["UPPER"])["UPPER"]}["UPPER-2"]
    assert p["missing"] == ["H2+X"] and p["n_meas"] == 7
    assert not p["has_len"]


def test_full_report_run(cfg_dir: Path):
    assert embeds.cli([str(cfg_dir / "families.toml")]) == 0
    out = cfg_dir / "out" / "embeds"
    for name in ("embeds_check.xlsx", "embeds_check.pdf", "index.html", "LOWER/LOWER_report.html",
                 "UPPER/UPPER_check.pdf"):
        assert (out / name).exists(), name
