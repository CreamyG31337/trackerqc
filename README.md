# trackerqc

Laser-tracker QC of fabricated embed channels, and fit-up planning for installing them.

Typical use: straight steel channels with rows of anchor holes (for example the 1st-stage embedded anchor channels of
gate slots) are surveyed one by one with a laser tracker before installation. `trackerqc` checks every hole and the
length against the drawing, then plans where each interchangeable piece goes, how to set it, and what every hole
should read in the field.

## Commands

```
python -m trackerqc embeds <families.toml> [family ...] [--since YYYY-MM-DD] [--out DIR]
python -m trackerqc assign <layout.toml> [--out DIR]
python -m trackerqc match  <layout.toml> --rods rods.csv [--guides guides.csv] [--allow-swap] [--max-guide-shift MM]
```

- **embeds**: one point file per piece (`label, X, Y, Z` in mm; Y along the channel from the end the survey started
  at, X across from the centreline, Z off the face). Matches shots to drawing holes, turns pieces surveyed from the
  far end into drawing orientation, and reports hole errors, piece mean shift, best-fit residuals, pitch, length and
  splice holes as HTML, PDF (11x17), PNG and Excel.
- **assign**: assigns interchangeable pieces to positions (per-piece minimax set shift, assignment by
  `scipy.optimize.linear_sum_assignment`), checks the channel end gap at each splice (field-drilled or standard splice
  plates), and writes an assignment report plus field set-out sheets: for every hole and channel end, its design and
  target position in the piece frame and the offset in slot directions (right/left, downstream/upstream, up/down).
- **match**: after the 1st-stage pour, projects surveyed rods to the connection plane and checks them against the
  2nd-stage parts' holes or slots (fixed pairing or free swap, optional rigid shift budget), with a targeted
  hole-enlargement list.

## Configs

Everything site-specific lives in two TOML files kept with the project data, not in this repo:

- `families.toml`: part families (length, hole pattern, splice holes, where the point files are), tolerances and
  their sources, report wording, input and output folders. See `examples/families.example.toml`.
- `layout.toml`: slots, walls, columns of tiers, interchangeable pools, hole / slot presets, tolerances, the slot
  frame and each column's piece axes, site assumptions. See `examples/layout.example.toml`.

Relative paths in a config are taken from the config's own folder.

## Tests

`python -m pytest` (tests write their own made-up survey files; no real data in this repo).

## License

AGPL-3.0-or-later.
