# Disease-Informed Neural Networks for Epidemic Dynamics and Population Mobility

**Kingsley Chimuanya Ukandu**

This repository studies how differential equation models and disease-informed neural networks (DINNs) can be combined with data to estimate epidemic parameters and forecast infectious disease dynamics.

The project has two parts: synthetic experiments on single- and two-region SIRD models, and a retrospective evaluation using real U.S. influenza hospitalization data.

## Influenza hospitalization forecasting (December 2026)

The new study evaluates forecasting performance under incomplete and delayed surveillance using historical weekly admissions from the [CDC FluSight Forecast Hub](https://github.com/cdcepi/FluSight-forecast-hub).

- Seven states: Nevada, California, Arizona, Utah, Texas, Florida and New York
- One-, two- and three-week forecast horizons
- 27 reference dates in the 2025–26 evaluation season
- 29 input conditions, including missing observations and earlier reporting snapshots
- Six forecasting methods, including direct ODE calibration, persistence and a fixed-feature disease-informed neural estimator (FF-DINN)

### Main findings

Mean absolute error (MAE), in weekly admissions per 100,000 residents, averaged equally across states. Lower values are better.

| Method | Complete available inputs | All 29 conditions |
| --- | ---: | ---: |
| Persistence | **1.830** | **2.020** |
| Regularized log trend | 5.668 | 6.365 |
| Strict ODE | 2.261 | 2.697 |
| Weak-constraint ODE | 2.085 | 2.582 |
| FF-DINN | 2.049 | 2.519 |
| Lagged MLP | 2.140 | 2.326 |

FF-DINN reduced error relative to strict ODE calibration by 9.4% with complete available inputs and 6.6% across all study conditions. It outperformed strict ODE in five of seven states on complete inputs. However, persistence performed better overall, and the official CDC ensemble was more accurate on fresh reporting windows.

![Forecast MAE by state](results/flusight_evaluation/holdout_mae_by_state.png)

The evaluation contains 98,658 scored point forecasts (567 distinct reference-date, state and horizon combinations) across repeated conditions and overlapping reference dates. These are not independent observations. Results are descriptive; no statistical superiority, clinical parameter recovery, or operational deployment is claimed.

### Reproduce the study

- [Study overview](docs/flusight_pilot/STUDY_README.md)
- [Full research report](docs/flusight_pilot/public_report.md)
- [Mathematical formulation and protocol](docs/flusight_pilot/protocol_v0.3_proposed.md)
- [Frozen evaluation plan](docs/flusight_pilot/frozen_evaluation_2026-12-23.md)
- [Reproduction instructions](docs/flusight_pilot/REPRODUCE_v0.3.md)
- [Forecasts, metrics and figures](results/flusight_evaluation/)

The pipeline preserves historical data vintages and separates forecast generation from scoring. Code, pinned input manifests, and output tables support reproduction. The unsuccessful fully trainable network and earlier development experiments are retained alongside the revised fixed-feature estimator.

## Synthetic SIRD and two-region experiments (October 2026)

The original project studies parameter recovery using single-region SIRD equations and a two-region model with directional population movement. The recorded experiments include clean, noisy and missing observations, as well as an initial synthetic forecast test. Direct ODE calibration was more accurate in these benchmarks. [Read the complete historical README](https://github.com/kingsleyukandu/dinn-epidemic-mobility/blob/1da036669a3f719ad9639343e459d10c16a14e53/README.md).

- [Original project report](docs/report/project_report.md)
- [Original SIRD notebook](notebooks/sird-dinn.ipynb)
- [Two-region SIRD notebook](notebooks/two-region-sird-dinn.ipynb)
- [Recorded results and figures](results/presentation/2026-10-11/)

The original implementation and results remain unchanged. To check them, follow the [reproduction instructions](docs/reproduction/environment.md) and run `python scripts/verify_recorded_results.py` after installing the dependencies.

## Limitations and next steps

The real-data evaluation uses separate state-level models rather than a coupled mobility model. Hospitalization counts alone do not identify individual infection or hospitalization rates. Further work will investigate population movement, predictive uncertainty and prospective evaluation. Independent human reproduction and peer review are still pending.

## References and attribution

- Shaier, S., Raissi, M., and Seshaiyer, P. (2022). [Data-driven approaches for predicting spread of infectious diseases through DINNs: Disease Informed Neural Networks](https://arxiv.org/abs/2110.05445v3).
- [CDC FluSight data and forecasting documentation](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/target-data)
- [Original repository checkpoint](https://github.com/kingsleyukandu/dinn-epidemic-mobility/tree/1da036669a3f719ad9639343e459d10c16a14e53)
