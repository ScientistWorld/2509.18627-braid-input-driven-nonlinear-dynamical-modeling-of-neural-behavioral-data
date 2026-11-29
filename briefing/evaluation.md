# Evaluation

## Data

`data/benchmark/<dataset>/<pool>_<NN>.npz` holds one system each (loader: `data/braid_benchmark.py`). The four datasets are `trig_behavior`, `spiral` (paper-scale data) and `trig_behavior_lowdata`, `spiral_lowdata` (8x less training data, other systems). Every file has:

| array | shape | content |
|---|---|---|
| `train_y`, `train_z`, `train_u` | (n_train, 128, d) | training sequences: neural, behavior, input |
| `valid_y`, `valid_z`, `valid_u` | (n_valid, 128, d) | validation sequences |
| `query_y` | (256, 64, n_y) | neural context of each of 256 query windows |
| `query_u` | (256, 80, n_u) | measured input over the context and the 16 steps after it |

All series are standardized. Dimensions (`data/benchmark/manifest.json`): `trig_*` n_x = n_y = n_z = n_u = 1; `spiral_*` n_x = n_y = n_z = n_u = 2. n_train/n_valid = 256/32 (paper-scale) or 32/8 (`*_lowdata`).

There are two pools of systems per dataset. The 4 `public_NN` systems also publish `answer_y` (256, 16, n_y), `answer_z` (256, 16, n_z) and `true_eigenvalues`; they are scored by `scripts/evaluate_train.sh`. The 10 `test_NN` systems publish no answers; they are scored by the hidden test. Public and test systems are independent draws from the same distribution.

## What a method writes

For every dataset and every system (public and test):

```
checkpoints/braid_synthetic/<method>/<dataset>/<system>.npz
    y_pred  (256, 16, n_y)   neural forecasts at steps 1..16 after the context
    z_pred  (256, 16, n_z)   behavior forecasts at steps 1..16 after the context
```

Step h of window i forecasts the sample at index 63 + h of that window (the context is indices 0..63). A forecast may use that window's neural context and its measured inputs (all 80 steps). It may not use behavior or neural samples after the context. Only `y_pred` and `z_pred` are read. Anything else in the file is ignored. `data/braid_benchmark.write_forecasts` writes this format.

## Metrics (per experiment, averaged over its systems)

- `behavior_cc_h{1,4,8,16}` / `neural_cc_h{1,4,8,16}`: Pearson correlation between forecast and truth at step h across the 256 windows, averaged over dimensions. Higher is better.
- `behavior_r2_h*` / `neural_r2_h*`: coefficient of determination at the same steps, clipped to [-1, 1] per system. Higher is better.
- `log10_eigen_error`: how well the method's forecasts follow the system's true intrinsic dynamics. The evaluator takes the method's own 16-step neural forecast trajectories and fits, by least squares, `y_{h+1} = M y_h + N1 u_h + N2 u_{h+1} + c` (h = 1..15). It pairs the eigenvalues of `M` with the true intrinsic eigenvalues so that the summed squared distance is minimal, and reports log10 of `||lambda - lambda_hat|| / ||lambda||`, clipped to [-3, 1] per system. Lower is better. Forecasts that propagate a latent state with the true input-free transition and add the input effects score low. Forecasts whose step-to-step evolution absorbs input dynamics, or ignores the input, score high.

## Failure handling

Each experiment fails as a whole if any of these happens: one of its system files is missing, unreadable, mis-shaped or non-finite; any value exceeds 1e4 in magnitude; or the mean 1-step behavior or neural CC is below 0.25. A failed experiment gets the worst value of every metric: CC = -1, R² = -1, `log10_eigen_error` = +1.

## Scripts

- `bash scripts/evaluate_train.sh`: scores every method directory under `checkpoints/braid_synthetic/` on the public systems and writes `scoring/scores_train.json`. `scripts/evaluate.sh` does the same into `scoring/scores.json`.
- `bash scripts/evaluate_test.sh`: hidden test. It scores every method directory under `checkpoints/braid_synthetic/` on the test systems against answers held only in `eval/test/`, and writes `scoring/scores_test.json`. It takes no arguments, deletes any previous score file first, and never retrains.

The evaluators never import method code and never trust anything a method writes except its forecasts.
