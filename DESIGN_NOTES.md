# Train/Test Evaluation Design Notes

## Checks Completed

- Confirmed `scripts/evaluate_train.sh` invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed train/test evaluators read saved prediction artifacts and do not import from `method/`.
- Confirmed `eval/train/` and `eval/test/` do not cross-import each other.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stub is present in the final workspace.
- Added descriptions to every metric in `scoring/reference.json`.

## Design Summary

The train/test gym slices split saved prediction rows deterministically with the same seed. This keeps the method interface identical across visible and held-out evaluation while making row-level overfitting visible as a train/test gap. The primary scientific quantities remain behavior/neural forecasting and intrinsic-transition recovery, not agreement with the paper's numbers.

## Runtime Concerns For Runner Iteration

- The eigenvalue error is a global artifact-level metric, so the train/test evaluators adjust it with a bounded forecast-MSE slice stress term. This is useful for anti-shortcut scoring but should be inspected after the first runner pass to ensure the adjustment is neither saturated nor too small to detect overfit.
- The official `scores.json` excludes compact diagnostic artifacts that were generated but did not match the paper's reported scale. Runner iterations should avoid reintroducing them as official scores unless they are rerun at a scale that supports the claim.
- The train/test scripts default to `checkpoints/braid_synthetic`; a future method must either write compatible `.npz` artifacts there or pass its artifact directory explicitly.
