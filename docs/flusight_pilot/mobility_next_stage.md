# Population movement extension: input ready, model not yet fitted

December 23, 2026

The [Census 2011–2015 ACS commuting table](https://www.census.gov/data/tables/2015/demo/metro-micro/commuting-flows-2015.html)
is now downloaded, hashed and aggregated reproducibly from county of residence
to county of workplace into state-level flows. The period predates every
forecast origin in this study. It gives estimates of workers aged 16 and
over and their usual workplace, not daily trip counts, infections, a literal
migration process, or the contact matrix of the whole population. The
seven-state extract preserves an "other" destination so missing outside
flows are not silently absorbed into the seven selected states.

The 2016–2020 [ACS commuting product](https://www.census.gov/data/tables/2020/demo/metro-micro/commuting-flows-2020.html)
can be considered as a sensitivity after its actual publication date is
verified; a later-published dataset cannot be used as if available in 2023.

## A proposed mobility-informed observation model

For a network including all relevant residence and workplace states, let
C_ik be the estimated number of workers living in i and working in k.
Let P_ik=C_ik/sum_k C_ik. As a simplified contact proxy, define

    K_ij = sum_k P_ik P_jk N_j / (sum_l P_lk N_l).

When denominators are positive this K is a nonnegative row-stochastic
shared-workplace mixing matrix. It is not the generator of permanent
movement between patches. A work/home blend K_eta=(1-eta) I+eta K with
0<=eta<=1 can represent an uncertain contribution from this mixing proxy.
The eta=0 case is the uncoupled model.

For residence-level susceptible and infectious fractions S_i,I_i, use

    dS_i/dt = -beta_i S_i sum_j (K_eta)_ij I_j
    dI_i/dt = beta_i S_i sum_j (K_eta)_ij I_j - gamma I_i.

For illustration, with a common effective admission scale q as a reference
convention and a common reference population N_ref, set U_i=beta_i S_i/gamma,
V_i=7 gamma q N_ref I_i, D_i=gamma q N_ref/beta_i. In weekly time,

    U_i' = -(U_i/D_i) sum_j (K_eta)_ij V_j
    V_i' = 7 gamma [U_i sum_j (K_eta)_ij V_j - V_i].
    normalized weekly mean_i = integral U_i sum_j (K_eta)_ij V_j ds.

Actual state-count forecasts multiply the normalized mean by N_i/N_ref.
When eta=0, these equations reduce exactly to the frozen single-state
model. The common admission-scale assumption is strong; heterogeneous
ascertainment may be confounded with cross-state infection pressure. Do not
claim recovery of actual mobility, beta_i, q or true infection counts from
hospitalizations.

## Required next experiment

- Compare eta=0 against fixed prespecified weak mixing strengths; do not
  fit an unrestricted matrix from admission counts. Run synthetic invariance,
  positivity, row-sum and uncoupled-reduction tests.
- Use all state inputs for the network, or explicitly model an outside
  reservoir/aggregate. The seven-state subset is noncontiguous and does
  not constitute a closed physical movement system.
- Compare both a direct ODE and a weak/feature-neural formulation with the
  same inputs, physical penalty and model selection protocol. Evaluate
  whether external flow information improves forecast error; the existence
  of a Census table is not evidence of predictive benefit.
- The 2025–26 season has now been scored for the unconnected models, so it
  is no longer a clean holdout for a newly designed mobility model. Record
  any later comparison as exploratory and use a separately frozen
  prospective period for independent predictive evidence.

The included material prepares a concrete, publicly sourced next-stage
input without claiming to have evaluated a mobility-coupled forecasting
system. No mobility forecasting results have been produced yet.
