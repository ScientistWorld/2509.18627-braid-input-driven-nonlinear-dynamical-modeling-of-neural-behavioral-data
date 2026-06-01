# Reproduction Checklist

## Briefing
- [x] Read paper and identify core BRAID algorithm and evaluation claim.
- [x] `briefing/problem.md` method-agnostic problem definition.
- [x] `briefing/evaluation.md` method-agnostic evaluation protocol.
- [x] `briefing/method.md` paper method summary.
- [x] `briefing/overview.md` short summary.

## Code
- [x] Synthetic input-driven neural-behavioral data generator in `data/`.
- [x] BRAID predictor/generative recurrent model and staged training in `method/`.
- [x] Residual stage-2 BRAID section implemented for higher-dimensional smoke testing.
- [x] No-input DPAD-style ablation baseline callable through `scripts/baseline.sh`.
- [x] Reusable evaluator in `eval/` that reads method prediction artifacts.

## Scoring
- [x] `scoring/reference.json` with paper-reported core synthetic metrics.
- [x] `scoring/scores.json` with reproduced core synthetic results.
- [x] `scoring/EXPERIMENTS.md` high-level experiment purpose.
- [x] `scoring/TARGETS.md` primary and constraint targets.
- [x] `scoring/CONSTRAINTS.md` benchmark constraints.
- [x] `scoring/DIRECTION.md` research direction scope.

## Scripts and Environment
- [x] `scripts/evaluate.sh`.
- [x] `scripts/reproduce.sh`.
- [x] `scripts/download.sh`.
- [x] `scripts/baseline.sh`.
- [x] `scripts/method.sh`.
- [x] `environment/container.def` and `environment/setup.sh`.

## Validation
- [x] Packaged pipeline runs end-to-end.
- [x] `python validate.py --compare` passes.
- [x] `method_runs` reached.
- [x] Fresh continuation rerun restores `core_claim` with off-scale diagnostics excluded from official scores.
- [x] Submitted expansion job covers the spiral intrinsic-dynamics simulation.
- [x] Keep official score file limited to reproduced entries that pass paper-consistency validation.
- [x] Final verification kept unvalidated trigonometric input-encoder support out of official scoring.
- [x] Final verifier confirmed official scores, split evaluators, and the run-script regeneration path.
