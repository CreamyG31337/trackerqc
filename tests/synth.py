"""Write made-up survey point files for the example families (no real data in this repo)."""
from __future__ import annotations

from pathlib import Path

FAMS = {
    "LOWER": {"length": 3000.0, "xs": [-80.0, 80.0], "ys": [250.0 + 500 * i for i in range(6)],
              "splice": [(-57.0, 2968.0), (57.0, 2968.0)]},
    "UPPER": {"length": 2000.0, "xs": [-80.0, 80.0], "ys": [300.0 + 500 * i for i in range(4)],
              "splice": [(-57.0, 32.0), (57.0, 32.0)]},
}


def write_piece(path: Path, fam: str, shift=(0.0, 0.0), dL: float | None = 0.0, reversed_survey: bool = False,
                skip: tuple[int, ...] = (), extra=None, length_offset: float = 3.0) -> None:
    """One piece: every hole at nominal + shift (+ extra[i]), length L + dL, splice holes at nominal + shift.

    reversed_survey: the survey started at the drawing far end, so a drawing point (x, y) is recorded at (-x, L - y),
    and the length shot is taken at the drawing 0 end.
    """
    f = FAMS[fam]
    L = f["length"]
    lines = []
    i = 0
    for y in f["ys"]:
        for x in f["xs"]:
            i += 1
            if i in skip:
                continue
            ex, ey = shift
            if extra and i in extra:
                ex, ey = ex + extra[i][0], ey + extra[i][1]
            xd, yd = x + ex, y + ey
            sx, sy = ((-xd, L - yd) if reversed_survey else (xd, yd))
            lines.append(f"a{i}, {sx:.3f}, {sy:.3f}, 20.000")
    for k, (x, y) in enumerate(f["splice"], 1):
        xd, yd = x + shift[0], y + shift[1]
        sx, sy = ((-xd, L - yd) if reversed_survey else (xd, yd))
        lines.append(f"hole{k}, {sx:.3f}, {sy:.3f}, -7.000")
    if dL is not None:
        lines.append(f"length, 0.000, {L + dL + length_offset:.3f}, 0.000")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_example_data(data_dir: Path) -> None:
    """Two pieces per example family."""
    write_piece(data_dir / "lower" / "LOWER-1.txt", "LOWER", shift=(0.4, -1.0), dL=-2.0)
    write_piece(data_dir / "lower" / "LOWER-2.txt", "LOWER", shift=(-0.3, 0.5), dL=-1.0,
                extra={3: (2.5, 0.0)})
    write_piece(data_dir / "upper" / "UPPER-1.txt", "UPPER", shift=(0.2, -0.6), dL=-1.5, reversed_survey=True)
    write_piece(data_dir / "upper" / "UPPER-2.txt", "UPPER", shift=(-0.5, -0.2), dL=None, skip=(4,))
