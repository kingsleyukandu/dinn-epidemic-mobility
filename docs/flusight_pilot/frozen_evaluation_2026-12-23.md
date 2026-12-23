# Frozen retrospective evaluation plan — December 23, 2026

The original December 22 pilot and the first v0.3 fully trained neural
network run are preserved. The latter's optimizer rejected most complete
windows; persistence fallback made its apparent skill unsuitable as an
estimate of neural skill. We changed the optimizer/representation based
on that failure, not to select favorable forecast scores. The revised
DINN uses seeded fixed tanh hidden features, a conditioned readout and
an exact least-squares Jacobian. It is explicitly a fixed-feature
neural estimator, not the original full-network training procedure.
All 19 initial correctness checks pass with this variant; fresh-process
truth-file canary and seven pinned input hashes also pass.

The default constant family has lower equal-scenario MAE than log-linear
transmission in the seven Nevada development dates, averaged across the
three mechanistic methods. Both families are reported. The default phi=4,
sigma=0.2, gamma=1/4/day and broad depletion prior remain fixed for the
primary analysis; sensitivity alternatives are reported but were only
run on complete windows, so no selection from them is made for stress tests.
The DINN does not beat persistence or strict ODE on the primary development
aggregate. Keeping the simpler family is not a claim of superior skill.

## Reserved seasons and geography

- Validation: 18 reference Saturdays February 1–May 31, 2025, subject to
  pre-deadline observed data and CDC's published evaluation exclusions.
  The first training week begins November 3, 2024 or later. Arizona's
  excluded January dates and the January 25 communications pause are
  outside this window. Evaluate Nevada before opening holdout scoring.
- Holdout: 27 reference Saturdays November 22, 2025–May 23, 2026, as in
  the archived 2025–26 FluSight hub task configuration and README.
- Seven states: NV (32), CA (06), AZ (04), UT (49), TX (48), FL (12), NY (36).
  Keep validation Nevada-only; the six additional states plus Nevada will
  be evaluated on the same holdout dates without state-specific retuning.
  This is geographic generalization relative to Nevada development,
  not an evaluation of a migration-coupled model.
- At each date use the latest first-parent public PR merge known by the
  nominal Wednesday 23:00 Eastern cutoff (or an earlier official cutoff
  if documented). Verify actual PR merge timestamp and SHA. A conservative
  older verified merge is allowed if recent direct data updates cannot be
  tied to a pre-cutoff public merge; count those windows, note input age,
  and do not imply that the older version was the latest report available.
- Use only the 12 weeks ending reference minus seven days; missing counts
  stay missing. For actual prior-vintage experiments use verified snapshots
  from one, two, and three weeks earlier, clipped at that earlier window's
  nominal latest week. No truth enters fitting or forecast generation.
- Population ratios use the CDC hub locations file at the pinned October
  2023 commit (before all evaluation dates). Normalize mechanistic counts
  by each state's population/Nevada population ratio, fit common effective
  depletion prior in Nevada-equivalent counts, transform forecasts back.
  The count-variance residual is preserved exactly by dividing the 0.5
  offset and phi by the same ratio. Other baselines operate on raw counts.
  These are normalization denominators, not estimated susceptible counts.

## Forecasting and scoring

- Compare persistence, regularized count trend, strict ODE, weak ODE,
  fixed-feature DINN, and a small lagged-count MLP with fixed seeds fitted
  separately to each available 12-week window. MLP fallback is flagged.
  The official archived CDC baseline and ensemble medians will be secondary
  complete-data comparisons where available; not artificial missing-data
  competitors because they did not receive our masks.
- Mandatory conditions: complete available input, two fixed interior weeks,
  3-week interior gap, latest 1/2/3 weeks removed, 10/20/30/50% random
  missingness with seeds 103,211,307,401,503 using the nearest integer with
  half-up rounding, three actual earlier-vintage conditions. Apply masks
  per origin and state identically across methods. Report unavailable cases
  and fallback rates rather than score future information or zeros.
- Primary outcomes: raw count MAE by state, horizon and condition;
  equal-weight condition MAE in each state; paired absolute error relative
  to strict ODE and persistence, MAE per 100,000 for cross-state comparisons.
  Report complete-data MAE separately from stress aggregate; no pooled
  national-population claim. RMSE and successful-fit MAE are secondary.
  Report all conditions even if rankings differ. No statistical significance
  or interval calibration claims from overlapping forecast origins.
- Validate the exact forecast and truth keys separately, then score against
  CDC's 2024–25 evaluation archive dated July 19, 2025 and the 2025–26
  end-of-season July 4, 2026 archived data (not necessarily final truth).
  Retain predicted files and hashes before accessing evaluation values.
  If validation exposes a scientific error, stop; date a new protocol and
  preserve results, keeping holdout unscored. No outcome-based modifications
  are permitted after looking at holdout performance.

This is a frozen engineering study, not a prospective CDC submission or
independent human validation. No repository publication or expert outreach
is authorized by this experiment. Mobility model and uncertainty-calibrated
probabilistic forecasts remain later research extensions.
