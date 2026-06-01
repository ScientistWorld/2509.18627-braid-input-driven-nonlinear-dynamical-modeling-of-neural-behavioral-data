# Evaluation

Evaluation is artifact-based. A candidate method writes prediction files under `checkpoints/braid_synthetic/` using the expected `.npz` format, and `scripts/evaluate.sh` reads those files to produce `scoring/scores.json`. The evaluator does not import the reproduced method code.

## Metrics

- `behavior_cc_h*`: Pearson correlation between predicted and true behavior at forecast horizon `h`, averaged across behavior dimensions. Higher is better.
- `neural_cc_h*`: Pearson correlation between predicted and true neural activity at forecast horizon `h`, averaged across neural dimensions. Higher is better.
- `behavior_r2_h*` and `neural_r2_h*`: coefficient of determination for the same forecasts. Higher is better.
- `log10_eigen_error`: log10 normalized error between the true and estimated intrinsic transition eigenvalues for synthetic settings with known linear intrinsic dynamics. Lower is better.

## Protocol

Use the fixed synthetic data settings, seeds, train/validation/test split, forecast horizons, and state dimensions defined by the repository scripts. At inference time, methods may use past neural observations and measured inputs available for forecasting, but not future neural observations, future behavior labels, ground-truth latent states, ground-truth transition matrices, or hidden generator parameters.

The official reproduced scores are stored in `scoring/scores.json`. Visible and held-out slice evaluators are available through `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; these slice existing prediction artifacts and write `scoring/scores_train.json` and `scoring/scores_test.json`.
