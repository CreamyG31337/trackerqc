"""trackerqc: laser-tracker QC of fabricated embed channels (hole position, length) and fit-up planning.

Modules
  embeds  anchor-hole and length check of surveyed channels -> HTML / PDF / PNG / Excel reports
  fitup   assign interchangeable pieces to positions, splice-joint checks, field set-out sheets,
          post-pour rod-to-hole fit-up of the next-stage parts

All site specifics (parts, tolerances, report wording, input / output folders) come from TOML configs; see examples/.
"""
__version__ = "0.1.0"
