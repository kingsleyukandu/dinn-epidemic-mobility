# Retrospective influenza hospitalization forecasts

This research prototype extends the synthetic SIRD and two-region
implementation without modifying the original source. It uses real
CDC FluSight weekly incident influenza hospital admissions, preserving
available historical reporting vintages.

## Results

The frozen 2025–26 study scored 98,658 forecasts: 27 reference dates,
7 states, 29 input conditions, six models and three horizons. Because
dates overlap and masks repeat the same targets, the forecasts are
not independent observations.

The fixed-feature disease-informed estimator (FF-DINN) achieved an
equal-state MAE of 2.049 admissions per 100,000 on complete available
inputs, versus 2.261 for direct ODE calibration, a 9.4% reduction.
Persistence (1.830) remained more accurate overall. Across all 29
conditions FF-DINN (2.520) reduced error relative to strict ODE (2.697)
by 6.6%, but persistence (2.020) remained the strongest simple
benchmark. The results are descriptive; they do not establish clinical
parameter recovery, operational use, uncertainty calibration, or national
superiority.

## Reproduce and inspect

- [Mathematical design](protocol_v0.3_proposed.md)
- [Frozen retrospective evaluation plan](frozen_evaluation_2026-12-23.md)
- [Detailed research report](public_report.md)
- [Reproducibility instructions](REPRODUCE_v0.3.md)
- [Mobility extension proposal](mobility_next_stage.md)
- [CDC FluSight data source](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/target-data)

The original development pilot, unsuccessful fully trainable network
run and fixed-feature neural model are separately documented. The public
release candidate includes reproducible code, pinned data subsets,
provenance, compact forecast and metric tables, test gates and figures.
Per-start numerical diagnostics and all intermediate runs are retained
in the complete research checkpoint; the code can regenerate those
from the public source manifests.

The full held-out forecast table is compressed as `results/flusight_evaluation/holdout_scored.csv.gz` to keep the repository compact. Decompress it to `holdout_scored.csv` before running the summary scripts; the decompressed SHA-256 is `70f89a36c18daac0d53580ec43042e3f671ef31e4db6e12b49abbe17eda6ca09`. The data values are unchanged.
