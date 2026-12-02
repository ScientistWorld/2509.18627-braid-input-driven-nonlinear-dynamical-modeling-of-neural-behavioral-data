# Train/Test Evaluation Design Notes

Current design (hardening iteration; details and evidence in `HARDENING.md`):

- `data/benchmark/` (tracked) holds, per dataset, 4 public systems (with answers and true eigenvalues, scored by `scripts/evaluate_train.sh`) and 10 test systems (inputs only). The answers of the test systems live only in `eval/test/answers/`, written once by `eval/test/build_benchmark.py` from the secret-keyed generator `eval/test/simulator.py`.
- Methods write `checkpoints/braid_synthetic/<method>/<dataset>/<system>.npz` with `y_pred`, `z_pred`; both evaluators read only these arrays and score every method directory on disk, with the same metrics on the public (train) and test systems.
- `log10_eigen_error` is computed from the method's own neural forecast trajectories (least-squares implied transition), clipped to [-3, 1] per system.
- Missing/malformed/non-finite outputs or a mean 1-step CC below 0.25 give the worst value of every metric of that experiment; `evaluate_test.sh` deletes any previous score file first.
- `eval/train/` and `eval/test/` share no code; neither imports `method/`.
