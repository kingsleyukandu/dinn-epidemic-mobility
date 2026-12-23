# Independent technical assessment: suggested scope

Project: retrospective forecasting of weekly influenza hospital admissions
from the public CDC FluSight repository, using a reduced SIR observation
model and fixed-feature disease-informed neural estimation.

The study is intended to compare approaches, not to establish that the
neural method necessarily wins. The original synthetic implementation and
later real-data experiments are distinct, dated contributions.

An independent reviewer could:

1. Verify the admissible information at a sample of forecasting cutoffs:
   use the public PR links, confirmed merge timestamp, pinned target data
   and SHA-256 in the input manifests.
2. Reproduce a subset of forecasts using the instructions in
   REPRODUCE_v0.3.md, including an ordinary window and a missing/delayed
   observation case.
3. Check the reduced equations and admissions observation integral,
   per-capita scaling, optimizer criteria and failure handling.
4. Independently interpret the comparative errors, including conditions
   in which simpler estimators outperform the neural one.
5. Identify any leakage or reproducibility problem, applicability limits,
   and improvements required before a real public-health pilot.
6. If relevant to the reviewer's own work, identify a concrete use case
   and the evidence needed to assess practical value.

A useful written assessment should state exactly which materials the
reviewer inspected, any computations they performed, the results of those
checks, and their own conclusions (including limitations). No particular
endorsement, favorable result, formal collaboration or official agency
approval is assumed. AI-assisted review does not qualify as independent
human validation.
