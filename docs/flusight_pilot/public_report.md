---
title: "Influenza Hospitalization Forecasting Under Incomplete and Delayed Surveillance"
subtitle: "Seven-state retrospective evaluation | Local research prototype"
date: "December 23, 2026"
geometry: margin=0.85in
fontsize: 10pt
urlcolor: blue
---

## 1. Executive summary

We developed and tested a disease-informed forecasting pipeline using real, historically available U.S. Centers for Disease Control and Prevention (CDC) FluSight hospital-admission counts. The original synthetic SIRD and population-mobility repository remains intact. This is retrospective research conducted after the original repository was established, not an operational CDC forecasting submission.

**Main finding.** In the frozen 2025–26 retrospective evaluation, the fixed-feature disease-informed neural estimator (FF-DINN) reduced state-average MAE per 100,000 relative to direct ODE calibration by **9.4% on complete available inputs** and **6.6% across the 29 study conditions**. It did not outperform persistence overall. New York was a notable example where the neural estimator beat both persistence and direct ODE calibration. These are descriptive, not statistically independent or causal, comparisons.

| Milestone | Status and scope |
|:--|:--|
| Original local pilot, Dec. 22 | Seven Nevada dates; synthetic checks and five methods |
| Revised estimator, Dec. 23 | 19 correctness tests; 6,090 primary forecasts, plus sensitivity runs and MLP diagnostics |
| Nevada seasonal validation | 18 dates; 9,396 forecasts; zero fallback |
| Seven-state seasonal holdout | 27 dates in each of seven states; **98,658 scored forecasts** |
| Population movement | Census commuting flows prepared; coupled model not yet fitted |
| Independent assessment | AI methodological critique received; human reproduction outstanding |

### Nevada development and validation

MAE in weekly admissions (lower is better); complete-input estimates use the same historical target dates within each study stage.

| Method | Development: 2023–24, 7 dates | Validation: 2024–25, 18 dates |
|:--|--:|--:|
| Persistence | 31.38 | 26.11 |
| Strict ODE | 36.21 | 25.01 |
| Weak ODE | 54.74 | 26.24 |
| FF-DINN | 53.33 | 25.80 |

The December 22 neural pilot had complete-input MAE 74.04. The revised number of 53.33 is encouraging on the same seven dates but is not independent evidence of an improvement: the model and loss changed during development. In validation, the FF-DINN had condition-average MAE 28.95, versus 29.08 for strict ODE and 33.27 for persistence. The difference from strict ODE was small.

The frozen evaluation used data and settings selected without inspecting the later-season forecast errors. No repository changes have been published.

\newpage

## 2. Mathematical and computational approach

Weekly hospital admissions are a *flow*, not the number of infectious individuals. Let $U$ represent an effective transmission-susceptibility coordinate, $V$ an admission-scaled infection coordinate, $D$ an effective depletion scale, and $s$ time in weeks. With consistent positive parameters, the reduced SIR equations are

$$
\frac{dU}{ds}=-\frac{b(s)UV}{D},\qquad
\frac{dV}{ds}=7\gamma\bigl(b(s)U-1\bigr)V,
\qquad
\mu_j=\int_j^{j+1}b(s)U(s)V(s)\,ds.
$$

The constant-transmission case ($b=1$) was frozen for validation and holdout. A bounded log-linear transmission alternative was assessed on the development dates only, with its fitted transmission held fixed beyond the last available observation. Individual infection, hospitalization and susceptible-population parameters are not separately identifiable from these counts.

All three mechanistic estimators use the same expected admissions, count residual and depletion prior:

- **Strict ODE:** integrate the equations without drift.
- **Weak-constraint ODE:** add continuous piecewise-constant weekly drift to the log states and penalize its squared integral.
- **FF-DINN:** use seeded fixed tanh hidden features with a fitted linear readout; penalize the difference between the neural log-state derivative and the ODE field. This is a fixed-feature neural collocation method, distinct from the original fully trainable network.

The fully trainable revised network had a convergence problem: only 6 of 42 regular complete-window starts across the two transmission families passed the acceptance rules, and 5 of 7 complete-input origins for each family fell back to persistence. Those results are retained; they were not treated as neural skill. The fixed-feature variant passed all 42 corresponding starts. It uses conditioned features and an explicit least-squares Jacobian. We retained identical acceptance thresholds and the same development dates.

Other comparators are last-observation persistence, regularized log-count trend, and a four-unit lagged-count MLP trained only on observed values in each 12-week window. The MLP is a small diagnostic comparator, not a pretrained state-of-the-art method.

**Data and timing.** A forecast at reference Saturday uses the preceding 12 weeks ending seven days before the reference, from a public GitHub merge verified to precede the Wednesday 23:00 Eastern cutoff. Only observations available in that snapshot are used. Target weeks are horizons 1, 2 and 3 relative to reference Saturday. Earlier archived snapshots and artificial masks test delayed or incomplete information without shifting target dates. A December 27, 2025 conservative snapshot was one week stale across all seven states; it remains in the all-origin analysis and is excluded from the fresh-only CDC comparison.

For geographic comparison, models use a fixed population ratio from the pinned pre-evaluation CDC location file. The count loss is mathematically preserved under this coordinate transformation. The original count-scale forecast is recovered by multiplying by the population ratio. This does not identify epidemiological rates.

\newpage

## 3. Frozen holdout: seven states, 2025–26

All 27 reference dates (November 22, 2025 to May 23, 2026) were evaluated in Nevada, California, Arizona, Utah, Texas, Florida and New York. The 567 reference-state-horizon target combinations are repeated across six methods and 29 conditions, giving 98,658 forecast comparisons. The overlapping targets and repeated masks are **not** independent observations.

### Complete available inputs

MAE in weekly admissions, by state.

| State | Persistence | Strict ODE | Weak ODE | FF-DINN | Lagged MLP |
|:--|--:|--:|--:|--:|--:|
| Nevada | 50.02 | 100.50 | 90.53 | 89.52 | 71.30 |
| California | 390.11 | 464.42 | 452.02 | 429.90 | 404.43 |
| Arizona | 94.51 | 157.31 | 198.44 | 194.33 | 103.57 |
| Utah | 50.37 | 64.72 | 68.46 | 68.89 | 57.19 |
| Texas | 434.96 | 631.56 | 481.98 | 479.46 | 525.82 |
| Florida | 549.51 | 664.83 | 566.95 | 564.07 | 600.56 |
| New York | 690.89 | 450.80 | 329.73 | 309.79 | 809.48 |

FF-DINN beat strict ODE in five of seven states on these complete available inputs. It beat persistence only in New York, where the reduction was 55.2% versus persistence and 31.3% versus strict ODE. New York is a specific descriptive finding, not evidence that the method generally wins or that this state was chosen for favorable results.

![Population-normalized state-level comparison. Complete and condition-average MAE per 100,000 residents.](../../results/flusight_evaluation/holdout_mae_by_state.png){width=100%}

\newpage

## 4. Incomplete and delayed surveillance

We removed fixed interior observations, the most recent one to three observations and random sets of 10%, 20%, 30% and 50% using five shared seeds. Separately, we used actual older public reporting versions for one-, two- and three-week retrospective delay scenarios. These stress tests do not establish operational reporting-delay probabilities.

State-average MAE per 100,000 residents (equal state weights):

| Condition | Persistence | Strict ODE | Weak ODE | FF-DINN | MLP |
|:--|--:|--:|--:|--:|--:|
| Complete | 1.830 | 2.261 | 2.085 | 2.049 | 2.140 |
| Random 10% | 1.909 | 2.474 | 2.333 | 2.280 | 2.217 |
| Random 20% | 1.830 | 2.218 | 2.120 | 2.086 | 2.155 |
| Random 30% | 2.057 | 2.742 | 2.805 | 2.713 | 2.319 |
| Random 50% | 1.909 | 2.402 | 2.427 | 2.382 | 2.170 |
| Earlier snapshot, 1 wk | 2.128 | 2.857 | 2.598 | 2.559 | 2.457 |
| Earlier snapshot, 2 wks | 2.350 | 3.473 | 2.974 | 2.925 | 2.718 |
| Earlier snapshot, 3 wks | 2.589 | 4.036 | 3.324 | 3.269 | 2.978 |
| All 29 conditions | 2.020 | 2.697 | 2.582 | 2.520 | 2.326 |

Random-mask rows average five seeds within each percentage. The last row weights every preplanned condition equally, including 20 random-seed conditions; it is a study-design average, not a population estimate. Interior gap and simulated latest-week removals are also included in that row. All individual results are available in the accompanying tables. Mask effects need not be monotone; smoothing or removing extreme observations can reduce some errors.

![Condition-family comparisons averaged over states. The three panels distinguish random omissions, removing recent weeks, and using earlier verified snapshots.](../../results/flusight_evaluation/holdout_mae_conditions.png){width=100%}

For the 182 fresh reference-state windows, the official FluSight ensemble median achieved 1.336 MAE per 100,000, the official baseline and local persistence both 1.743, strict ODE 2.195, and FF-DINN 1.963. The official models were not exposed to our artificial masks; their medians are external reference comparisons, not matched stress-test competitors.

\newpage

## 5. Verification, limitations and next steps

**Implementation verification.** Nineteen initial tests passed, including numerical coordinate and horizon alignment, noise-free forecasts, detection of unfinished optimization and synthetic misspecification. Seven development input hashes were rechecked directly. The two reserved seasons used 51 distinct candidate PR merges with actual public merge times and matching commit SHAs. Separate prediction and scoring entry points saved forecast hashes first; development and geographic-scale truth-file canaries produced identical predictions when the truth file was absent versus replaced with fabricated data. There were no missing scoring targets in the later seasons.

In the holdout, strict ODE, weak ODE and FF-DINN used no persistence fallback. The lagged MLP fell back in 42 of 5,481 input-condition jobs. Independent score-blind checks in all seven states at three 2024–25 dates completed without fallback. Larger-state synthetic scale tests also passed. On a noisy synthetic test, reducing the drift scale from 0.5 to 0.01 reduced the maximum FF-DINN/strict-ODE forecast distance from 21.80 to 0.77 admissions; the weak ODE exhibited the same limiting behavior. Development feature-count, feature-scale, and SVD-cutoff sensitivities are also preserved.

**Provenance.** The frozen later-season scoring files were the July 19, 2025 CDC archive (SHA-256 starting 840081f6) and July 4, 2026 archive (SHA-256 starting 901f542a); the full hashes, input-specific publication times and raw public source URLs are in the manifests. Scoring data are dated snapshots, not guaranteed final surveillance counts. The study documents dated retrospective research progress.

**Limitations.** A single historical season plus overlapping origins does not support statistical significance, clinical parameter recovery, national superiority, surveillance adoption or operational forecasting readiness. Validation covered the late season in Nevada and not all onset situations. Independent drift relaxes strict SIR mass balance. Depletion may be weakly identified, and a fixed prior can drive some forecasts. Larger states may also have more influence relative to the same drift penalty. Point forecasts do not demonstrate calibration or public-health decision value. Persistence is the strongest simple benchmark overall; the CDC ensemble is an even stronger external benchmark on fresh inputs.

**Next work.** An independent researcher should inspect the manifests, reproduce a subset of forecasts and interpret both favorable and unfavorable comparisons. Claude supplied an AI-assisted critique; it did not independently run the revised code. The project includes a reproducibility guide and reviewer checklist. The Census 2011–2015 commuting matrix is downloaded, hashed and aggregated for a proposed future mobility model. It is not yet fitted or scored. Because 2025–26 has now been evaluated, a new mobility estimator needs separately frozen prospective or previously unused evaluation data; we should not call a retrospective re-test independent. A prospective point-forecast log and genuine uncertainty calibration are also worthwhile next steps.

### Sources and reproducibility

- [CDC FluSight forecast hub and target-data documentation](https://github.com/cdcepi/FluSight-forecast-hub/tree/main/target-data)
- [CDC 2023–24 and 2024–25 evaluation code](https://github.com/cdcepi/FluSight-manuscripts)
- [Census 2011–2015 ACS commuting flows](https://www.census.gov/data/tables/2015/demo/metro-micro/commuting-flows-2015.html)
- AI-assisted methodology critique was used; no independent human reproduction is claimed.

The complete research checkpoint includes the original pilot, the unsuccessful full-network run, revised model and test sources, freeze record, manifests, forecasts, sensitivity analyses and figures. The repository base is commit `1da0366`.
