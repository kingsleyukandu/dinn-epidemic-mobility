# Nevada influenza forecasting: proposed revision (v0.3)

December 23, 2026 — design for discussion; not implemented or validated yet.

## Why revise the pilot?

Yesterday's seven-origin development experiment is a useful first test, not a
successful forecasting claim. Persistence achieved MAE 31.38; strict ODE 42.69;
DINN 74.04 (weekly admissions, complete inputs). For the Dec. 23, 2023 origin,
the third target was 151 while strict ODE and DINN predicted about 430 and 812.
The strict-ODE depletion profile also supported materially different future
trajectories at nearly the same fitted loss. A plausible explanation is a
combination of uncertain depletion, recent growth extrapolation, and unequal
freedom in the fitted terminal state. These are hypotheses, not proven causes.
The original results and code will remain intact.

## 1. Model in common, count-based coordinates

Retain the SIR-inspired admission observation model rather than treating
hospital admissions as infectious prevalence. Write the transmission rate as
beta(t) = beta_0 b(t), with b(0)=1. Let x = beta_0 S, z = q N I and
kappa = beta_0/(q N), where time in these definitions is in days. Then

    dx/dt = -kappa b(t) x z
    dz/dt = (b(t) x - gamma) z
    admissions/day = b(t) x z

Equivalently let s measure weeks, U=x/gamma, V=7 gamma z and D=gamma/kappa.
For gamma in inverse days,

    dU/ds = -b U V / D
    dV/ds = 7 gamma (b U - 1) V
    mu_j = integral from j to j+1 of b U V ds.

Here mu_j is expected admissions in week j; D has units of counts. The
constant-transmission case is b=1. These coordinates avoid a prior that
changes simply because the observed median changes under a missingness mask.
As a preliminary mathematical check, independent daily and weekly ODE
integrations were compared for theta = 0, +0.10, -0.10 with transmission
held constant after week 10. The largest difference in weekly admissions
was 2.8e-8 counts. This checks the coordinate conversion, not model accuracy.

A numerical rescaling of V is fine provided physical bounds, count residuals
and all predictions are transformed consistently. D is an effective depletion
scale, not the population size, a hospitalization probability, or a recovered
clinical parameter. Weekly counts alone do not identify beta_0, q or true I.

Proposed Nevada development settings: gamma=1/4 per day (assumed, with
1/3 and 1/5 sensitivities); D in [100, 10^7] counts, with broad regularization
(log(D/10^4)/log(10))^2. These are transparent modeling assumptions, not
estimates from surveillance. Repeat at half/double the log-prior width and
profile on a log grid including boundaries. Flag if the bounds meaningfully
change fitted forecasts. For later multi-state work, explicitly put D and its
prior on a common per-capita scale using pre-cutoff population denominators;
freeze that mapping before validation. Record all bounds and units in config.

## 2. One additional transmission model, not a flexible curve search

Compare two prespecified families on every development origin:

- Constant: b(s)=1 (the existing family).
- Local log-linear: b(s)=exp(theta s) during the observed fitting interval,
  |theta| <= 0.10 per week, theta regularizer (theta/0.05)^2. At the end T of
  the most recent available observation, hold b(s)=exp(theta T) for all
  s>T. Do not extrapolate exponential changes in transmission indefinitely.

This gives one additional parameter and allows growth rates to change for
reasons besides depletion, without assuming the next turning point is known.
It may or may not improve forecasting. The training interval is anchored to
the same calendar window even when some observations are missing. A trailing
missing week moves T earlier; propagate the model without further fitted
corrections from T through the reporting gap and to the fixed forecast dates.
Profile D and theta together on development examples; they are potentially
confounded. Clinical lag remains a coordinate convention, not a zero-lag claim.

## 3. Fair comparison of physics constraints and terminal states

Fit log-state w=(log U, log V). Its exact ODE field in weekly time is
F(s,w)=(-b V/D, 7 gamma (b U-1)). In relaxed models, w'=F+r(s).
All mechanistic methods use the same observation integral, parameter bounds,
initial-state search range, reporting window and forward ODE after T.

- Strict ODE: r(s)=0; solve the equations during fitting and forecasting.
- Weak ODE: piecewise-constant log-state drift r(s) in each fitting week;
  integrate the corrected equations continuously, including the final week.
- DINN: neural log-state trajectory w(s), with r(s)=dw/ds-F(s,w).
  Compute the derivative and ODE defect at common quadrature nodes.

For both relaxed methods penalize the *same integrated squared log drift*
(no unobserved terminal jump, no separate unconstrained terminal parameter).
The neural trajectory may be smoother or more flexible than weekly drift;
this is the intended representation difference. Compare defect and endpoint
magnitude with finer quadrature and half-week weak-drift sensitivity. If a
large terminal discrepancy survives these checks, report it. Set all r=0
beyond T and use the same numerical forecast solver for all three.

Use a common objective (all terms are sums, not masked/scale-dependent means):

    J = sum over observed weeks [2(sqrt(mu_j+0.5)-sqrt(y_j+0.5))]^2 / phi
        + integral_0^T ||r(s)||^2 ds / sigma^2
        + (log(D/10^4)/log(10))^2 + (theta/0.05)^2.

The theta term is zero in the constant family. Missing weeks contribute no
data term, but the physical penalty still covers the elapsed interval before
T. Start with phi=4 and sigma=0.2 (log-state drift in weekly time), numerical
regularization choices, not measured dispersion/process variance. Compare
phi=1 and sigma=0.05, 0.5 as one-at-a-time development sensitivities. The
strict model has no process term. Use identical bounds for U,V at the initial
and terminal states (proposed U in [0.03,6], V in [10^-6,10^6] for Nevada);
reject nonfinite, invalid or numerically clipped trajectories rather than
silently replacing values. Report sensitivity to boundary hits. Check that
both relaxed methods approach the strict forecast as drift tends to zero on
an exactly generated trajectory. The count loss is variance-stabilized, not
an exact Poisson likelihood; no likelihood-based confidence intervals.

## 4. Data timing and development stress tests

Retain the pinned pre-deadline CDC input snapshots and separate scoring truth
from yesterday. Verify source hashes, timestamps, jurisdiction, weekly dates,
and reporting lag. All methods receive identical arrays; missing = NaN, not 0.
Use 12 nominal weeks ending reference Saturday minus 7 days. Score the same
one-, two-, and three-week-ahead targets relative to reference Saturday; the
latest fitting observation is earlier than the forecast reference date. Do not
shorten or shift target horizons when recent weeks are absent.

In development run both transmission families for the existing seven dates,
complete data, previous two interior omissions, latest 1/2/3 weeks removed,
and a 3-week interior gap. Then use reproducible random masks of 10,20,30,50%
(round to an explicit integer of available weeks) with 5 fixed seeds shared
across models. Allow a missing latest week and record the actual age of last
observation. Treat natural gaps separately. If all observations are absent,
record not forecastable, rather than substituting future data. For actual
reporting delays, recreate the fitting window using a genuinely older public
snapshot as of the earlier cutoff, align by week, retain real revisions, and
label the result separately from simulated removal. Verify timestamps for
those older files independently. Initial value choices and transformations
must use only available observations.

Benchmarks: last available observation persistence, regularized lag/trend with
calendar-correct extrapolation, strict and weak ODE, DINN; later add a lagged
MLP with development-only training and the archived CDC baseline at matching
origins. Persistence with the last available observation is especially
important under delayed data. Do not compare against a baseline computed
from revised future information. No mobility effects are claimed yet.

## 5. Correctness and optimizer gates before any broader scoring

- Run an exact nonempty test suite tied to hashes of current code and inputs;
  remove stale success markers. Verify the original SIRD tests as well.
- Check units and time conversion, incidence integration, scale invariance,
  constant-b equivalence, positive states and piecewise-b continuation. Test
  integration and quadrature convergence (half steps, tighter tolerances).
- Generate fresh synthetic trajectories (including pre-peak, waning growth,
  two waves and changes in reporting), exact and noisy, independent of
  estimator initializations. Test forecast recovery on identifiable examples;
  do not demand recovery of confounded clinical parameters. Include late
  missingness and deliberately poor starts.
- At each origin, use three fixed, recorded initial hypotheses spanning
  declining, near-threshold and growing disease, with D spread on its log
  grid. Run an additional independently seeded neural initialization in
  development to assess warm-start dependence. Handle failure per start.
  Record objective components, gradient/optimality or solver stop reason,
  convergence, state/bound hits, solver tolerances and runtime. Require valid
  integration, finite predictions, quadrature consistency and an accepted
  optimizer termination (projected-gradient/KKT check for bounded models;
  gradient and stability check for neural fits). Prespecify exact tolerance
  values in the implementation config before scoring; verify they detect
  deliberately unfinished optimization. Numerical finiteness is not proof
  of convergence. Never silently score a failed fit as successful.
- Aggregate the median of accepted starts, identical across methods, while
  recording their spread. If all fail, use explicitly flagged persistence
  fallback for operational MAE, and report fallback rates and successful-fit
  MAE separately. Include all origins in the operational comparison.
- Forecast in a separate entry point that cannot load truth. Rerun with the
  scoring file removed and with perturbed future values, verify forecast
  hashes unchanged. Verify exact expected key grid and nonempty input rows
  before scoring. Check every prediction date and count against manifests.
- Preserve the Dec. 22 pilot and every new run with timestamps, config and
  source hashes, logs, predictions, criteria, negative results and diagnostics.

## 6. Freeze evaluation before opening reserved seasons

Both constant and local-log-linear families will be reported on the original
2023–24 development dates. Evaluate sensitivity and drift penalties there;
choose one common transmission/penalty configuration for the primary
comparison on development evidence, prioritizing reproducible fitting, low
fallback rates and average absolute forecast error across complete and
stress scenarios (equal-weight scenario then horizon means). Ties favor the
simpler constant family. Report both families and all sensitivity results;
never discard an unfavorable result. Use priors/penalties chosen identically
for the corresponding comparisons, not target-specific or DINN-only tuning.

Before validation, write a dated frozen configuration, input manifests and
evaluation script. The reserved 2024–25 validation season uses only windows
beginning on or after November 3, 2024 to avoid the reporting transition.
Check eligible rounds and actual input availability before scoring. If the
validation season motivates a revision, record a new version and treat that
season as development for that revision; leave 2025–26 untouched. Only once
models, masks, date rules and metrics are frozen may the 2025–26 holdout be
scored in one planned run. Do not change the protocol after seeing holdout
results and continue to call them holdout results. Other states follow under
an explicitly frozen geographic evaluation plan; do not call Nevada national
validation.

Primary report: MAE at each horizon and overall, paired DINN-minus-baseline
absolute error, by observed/missing/delayed condition; report RMSE, scaled
MAE where denominators are well-defined, fallback fraction and diagnostics.
Overlapping origins are not independent. Do not claim significance from
seven development dates; use a prespecified block/season resampling plan only
when enough data support it. WIS/coverage require calibrated predictive
distributions; point forecasts alone do not establish uncertainty calibration.

## Decision before the next run

Approve this model and the fixed development-only test plan, then implement
and rerun locally. The first engineering release is a reproducible research
prototype regardless of whether DINN wins. We will review code and results
before a separate public GitHub branch is pushed; the original repository
history, first pilot, and untouched seasons remain preserved. Claude's
critique can help with code/math review; it is not independent human
validation. No claims of improved accuracy, adoption, or adjudication outcome
until the corresponding evidence actually exists.
