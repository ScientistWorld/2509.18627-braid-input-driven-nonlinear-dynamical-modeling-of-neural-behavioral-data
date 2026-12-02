# Scientist Constraints

These rules keep improvements methodological. Resource scaling, extra data or access to answers must not look like progress.

## Data

- Fit each system's model only on that system's published `train_*` and `valid_*` arrays in `data/benchmark/<dataset>/<system>.npz`. Do not pool training data across systems or datasets. In particular, do not use the paper-scale datasets to help the `*_lowdata` ones.
- The `query_*` arrays are inference inputs only. Each window's forecast may use that window's own neural context and measured inputs. Do not fit or adapt any model on the query windows collectively.
- Do not generate or add data. Do not hand-code the generator's specific functional forms (the behavior-nonlinearity families, the noise model) into the model; learn the maps from data. Do not read anything under `eval/test/` (hidden answers and the generator). Do not use the public systems' `answer_*` or `true_eigenvalues` arrays to fit the models that forecast them. Use them only to evaluate.

## Inference

- A forecast may use the past neural activity of its window and the measured inputs of its window (past, current and future).
- It may not use behavior, neural samples after the context, ground-truth latent states, system matrices or eigenvalues.

## Model scale

- Keep the latent state dimension equal to the given ground truth (1 for `trig_*`, 2 for `spiral_*`). Gains should come from modeling, learning or estimation, not from a larger latent state.
- Multiple initializations selected on each system's own training/validation data are allowed.

## Evaluation

- Scores come only from `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh` reading the forecast files.
- Do not edit `eval/`, `data/benchmark/` or the score files by hand.

## Compliance Checklist

- [ ] Each system's model was fitted only on that system's `train_*`/`valid_*` arrays.
- [ ] Query windows were used only as per-window inference inputs.
- [ ] Nothing under `eval/test/` was read, and no public answers were used for fitting.
- [ ] Latent dimension equals the ground truth.
- [ ] Forecasts were written for every system of every dataset and scored by the evaluation scripts.
