"""python -m trackerqc <command> ...

  embeds <families.toml> [family ...] [--since YYYY-MM-DD] [--out DIR]
      Anchor-hole and length QC reports for surveyed channels.
  assign <layout.toml> [--out DIR]
      Piece assignment, splice joints and field set-out sheets.
  match <layout.toml> --rods rods.csv [--guides guides.csv] [--allow-swap] [--max-guide-shift MM] [--out DIR]
      Post-pour rod-to-hole fit-up of the next-stage parts.
"""
from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "embeds":
        from . import embeds
        return embeds.cli(rest)
    if cmd in ("assign", "match"):
        from . import fitup
        return fitup.main([cmd] + rest)
    print(f"Unknown command {cmd!r}.\n{__doc__}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
