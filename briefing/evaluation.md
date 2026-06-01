# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

Evaluation is method-agnostic. A method writes prediction artifacts under `checkpoints/braid_synthetic/`; `scripts/evaluate.sh` reads those artifacts and writes `scoring/scores.json`.

Metrics:

- `behavior_cc_h*`: Pearson correlation coefficient between predicted and true behavior at the specified forecast horizon, averaged across behavior dimensions.
- `neural_cc_h*`: Pearson correlation coefficient between predicted and true neural activity at the specified forecast horizon, averaged across neural dimensions.
- `behavior_r2_h*` and `neural_r2_h*`: coefficient of determination for the same predictions.
- `log10_eigen_error`: log10 normalized error between true and learned intrinsic generative transition eigenvalues for simulations with linear intrinsic `A_fw`.

The core claim requires BRAID to improve behavior forecasting over linear BRAID and no-input DPAD-style baselines on the trigonometric behavior simulation. The next expansion evaluates intrinsic-dynamics eigenvalue recovery on the paper's spiral simulation, where lower `log10_eigen_error` indicates better recovery of the latent transition.
