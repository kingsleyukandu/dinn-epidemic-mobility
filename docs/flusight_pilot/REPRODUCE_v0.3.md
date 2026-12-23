# Reproducing the influenza admission forecasts

This is a local extension of the original DINN repository at commit
`1da036669a3f719ad9639343e459d10c16a14e53`. The original SIRD and
mobility files are not modified. The extension is a retrospective
single-state model repeated across seven states, not a mobility-coupled
or prospective operational system.

The December 22 pilot lives in `results/flusight_pilot/`; the December 23
fully trainable neural attempt in `results/flusight_revision/`; the
revised fixed-feature estimator in `results/flusight_revision_stable/`;
the frozen two-season evaluation in `results/flusight_evaluation/`.
Retaining the unsuccessful runs is deliberate.

## Environment

Use Python 3.12, CPU, the versions in requirements-flusight.txt (the exact
environment is saved in results/flusight_evaluation/environment.json).
The tested PyTorch build was CPU-only; install the appropriate PyTorch
wheel for your system. The original full-network model needs PyTorch;
the fixed-feature estimator uses NumPy, SciPy and Numba; the independent
count-only MLP uses scikit-learn. Nothing was run using paid computation.

Install dependencies in an isolated virtual environment, then from the
repository root:

    python tests/check_sird_constraints.py
    python tests/check_two_region_model.py
    python tests/check_flusight_revision_stable.py

The historical tests use the included input CSVs. Verify sources from public
CDC data with:

    python scripts/verify_flusight_revision_inputs.py

For a full fresh reproduction, copy the repository to a new output workspace
and keep the included results as an immutable reference. The runners resume
when per-job outputs already exist and their manifests match; deleting
results is not necessary to inspect them. In a fresh copy, move the existing
results/flusight_revision_stable and results/flusight_evaluation directories
to a separate archive folder before recomputing the full study so old manifests
are not mistaken for outputs of the new environment. Keep the original
results in that archive for comparison. Run with a modest worker count
to avoid CPU oversubscription, for example:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python scripts/run_flusight_revision_stable.py --phase fixed --workers 4
    python scripts/score_flusight_revision_stable.py --phase fixed
    python scripts/run_flusight_revision_stable.py --phase random --workers 4
    python scripts/score_flusight_revision_stable.py --phase random
    python scripts/run_flusight_revision_stable.py --phase sensitivity --workers 4
    python scripts/score_flusight_revision_stable.py --phase sensitivity
    python scripts/run_flusight_actual_delays.py
    python scripts/diagnose_flusight_revision_stable.py
    python scripts/score_mlp_development.py

The pinned input manifests already contain verified public PR timestamps and
SHA hashes; you do not need GitHub access to the owner's account to use them.
Public raw CDC files can be retrieved independently using the listed URLs.
The GitHub PR metadata can also be checked against the linked public PRs.
Never replace pinned input with today's latest target file.

    python scripts/run_flusight_evaluation.py --season validation --workers 4
    python scripts/score_flusight_evaluation.py --season validation
    python scripts/run_flusight_evaluation.py --season holdout --workers 4
    python scripts/score_flusight_evaluation.py --season holdout
    python scripts/summarize_flusight_evaluation.py

Forecast and score scripts are intentionally separate. Forecasts read only
forecast-time input data and produce a hashed prediction manifest. Scoring
retrieves the pinned CDC evaluation archives, verifies the forecast
fingerprints, and joins actual target weeks. If you want to regenerate
the seasonal inputs from the public pinned merges, use:

    python scripts/prepare_flusight_evaluation.py --season validation
    python scripts/prepare_flusight_evaluation.py --season holdout

The original local planning script used a metadata-only clone of the public
CDC hub to enumerate first-parent merge candidates. The resulting
candidate_rounds.json and verified_rounds.json are included, so that clone
is not necessary to run the models. Fetching earlier development vintages
through the GitHub public API can encounter public request limits; the
verified 21 windows are already included.

## Where to review first

- Read protocol_v0.3_proposed.md and frozen_evaluation_2026-12-23.md.
- Check source metadata in data/flusight_evaluation/*_inputs.json.
- Inspect validation_gate.json and the forecast/failure fields in the scored
  tables. A fallback is not a genuine neural forecast.
- Compare absolute errors in *_paired.csv; positive DINN-minus-ODE means
  the neural estimator was worse.
- The experiments evaluate forecast error, not clinical parameters or proof
  of public-health use. Claude supplied AI-assisted methodological feedback;
  a human independent reproduction is still outstanding.
