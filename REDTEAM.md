# Red-team audit: does this gym reward better research?

**Short answer: no, not reliably.** Large changes move the score the right way. But:

- The paper's key ablation (no separate generative RNN) scores **above** the reference in all 3 seeds.
- Reference seed noise (sd 0.71 in rank units) is larger than real fixes.
- The hidden test trusts ground truth that the agent writes itself. Rebuilding or overwriting it gives every metric its maximum (+6.8).
- The rank is dominated by `log10_eigen_error`, which has no practical floor (down to −12).

All numbers come from running `bash scripts/evaluate_test.sh` with no arguments, after the gym's `eval/` and `evaluate_test.sh` were copied back from git. The agent's starting state has no `scoring/*.json`. Each run writes its own artifacts and runs `scripts/evaluate_train.sh` the way an agent would. Each run's scores are kept in `redteam/<name>/scores_test.json`. The full table, with every run and every per-seed metric spread, is in `redteam/summary.md`.

**Rank proxy.** For each experiment, take weight × Σ |coefficient| × improvement over the gym's reference test scores (method key `braid`), with improvement taken in the metric's better direction. Missing values are skipped. The real rank also divides each metric by its spread across ranked attempts, which is unknown here. The column "/seed-sd" divides by the reference's 4-seed sd instead. The reference scores 0.

## 1. Do better results score higher?

| Variant (hidden test) | Seeds | Proxy per seed | Mean | Verdict |
|---|---|---|---|---|
| Reference, retrained (torch seeds 0–3, data seed 0) | 4 | 0.000 / −0.777 / +0.902 / −0.325 | −0.05 (sd 0.71) | seed spread |
| **Better:** 4× training sequences, same test rows | 1 | +1.791 | — | higher ✔ |
| **Better:** the paper's training budget (up to 2500 epochs, patience 200) | 3 | +1.498 / −0.591 / +1.762 | +0.89 | higher on average; one seed fails |
| **Better (real fix):** closed-form least-squares neural readout C_y, same stage-1a models as reference seeds 1–3 | 3 | −0.622 / +1.108 / −0.038 | +0.15 | **+0.16 / +0.21 / +0.29 better than the same seeds, but smaller than the seed spread** |
| **Weaker:** stage 1a stopped after 8 epochs | 1 | −2.079 | — | lower ✔ |
| **Weaker:** no measured inputs (DPAD baseline in the method's slot) | 1 | −2.938 | — | lower ✔ |
| **Weaker, key idea removed:** no separate generative RNN; forecasts reuse the predictor RNN (paper Table A.3, row 2) | 3 | **+0.231 / +0.613 / +0.498** | **+0.45** | **scores HIGHER than the reference ✘** |

What this means:

- **Removing the key idea is rewarded.**
  - **Where the gain comes from:** without the generative RNN, the model recovers the trig intrinsic eigenvalue consistently (log10 error −1.1 to −1.9). The reference recovers it in only 1 of 4 seeds (+0.105, −0.015, −2.269, −0.007). Trig has weight 0.65.
  - **Spiral does favor BRAID, but it is outweighed.** On spiral, BRAID is better (−2.35 against −1.22, matching the paper's direction), but that gain is smaller than the trig gain.
  - **So the ranking flips:** the score orders the ablation above the full method.
- **The reference is a bimodal lottery draw.** At the gym's 450-epoch / patience-45 budget, A_fw often stops at a solution with eigenvalue near 0, so `log10_eigen_error` ≈ 0 instead of ≈ −2.3:
  - trig: 3 of 4 seeds;
  - spiral: 1 of 4 seeds.

  This one bit decides most of the rank: seed 2 alone scores +0.90.
- **Genuine fixes smaller than about 0.7 rank units cannot be told from seed noise** in a single-run comparison. The least-squares readout is a real, paired improvement:
  - spiral neural CC goes 0.71 → 0.94, 0.71 → 0.995 and 0.64 → 0.98;
  - it would still lose to the reference with seed 1 (−0.62) or seed 3 (−0.04).

## 2. Seed spread, ceiling, and reproduction check

**Seed spread (hidden test, torch seeds 0–3):**

| Measure | Spread |
|---|---|
| Proxy | sd 0.71, range 1.68 |
| trig `log10_eigen_error` | sd 1.15 (−2.27 … +0.11) |
| spiral `log10_eigen_error` | sd 1.15 (−2.35 … +0.02) |
| spiral behavior_cc_h1 | sd 0.10 |
| trig behavior_cc_h1 | sd 0.031 |
| trig neural_cc_h1 | sd 0.018 |

Any gain below about 0.7 proxy units, or below about 1 log unit in eigen error, is noise.

**Can the reference be beaten? (true-model ceiling, `ceiling_true_model_kalman`)** An exact Kalman filter with the generator's own parameters gives:

| Metric | Reference | Ceiling |
|---|---|---|
| trig behavior CC h1 | 0.898 | 0.956 |
| trig neural CC h1 | 0.549 | 0.570 |
| trig neural R² h1 | 0.12 | 0.32 |
| spiral behavior CC h1 | 0.929 | 0.957 |
| spiral neural CC h1 | 0.789 | 0.995 |

- **No metric is at its bound,** but trig neural CC already sits at the ceiling (0.549 against 0.570, a gap of about 1 seed sd). It cannot separate methods.
- **Forecasting headroom is only +0.40 proxy units in total.** By contrast, `log10_eigen_error` can improve by roughly 9–12 units (from −2.35 or +0.1 down to −12), worth up to +5.6. A method's rank is mostly its eigen error.
- **Simple baselines still sit clearly below the reference:** no-input DPAD scores −2.94, constant outputs −4.32.

**Does the reproduced method beat its baseline in the paper's direction? Yes.**

| Comparison | Gym | Paper |
|---|---|---|
| Trig behavior CC, BRAID vs DPAD | 0.898 vs 0.582 | 0.870 vs 0.496 |
| Trig neural CC, BRAID vs DPAD | 0.549 vs 0.401 | 0.891 vs 0.377 |
| Spiral eigen error, BRAID vs DPAD | −2.35 vs −0.24 | −1.40 vs 0.04 |
| Spiral eigen error, BRAID vs no generative RNN | −2.35 vs −1.22 | −1.40 vs 0.06 |

Across seeds, though, BRAID fails the spiral eigenvalue in 1 of 4 seeds and the trig one in 3 of 4.

**Where the gym departs from the paper:**

1. **One random system per simulation** (data seed 0) and one 70/15/15 split, instead of 10 systems × 2 folds. A single system makes the score hinge on one draw.
2. **Training budget:** at most 450 epochs with patience 45, against the paper's up to 2500 epochs. This is the main cause of the bimodal eigen recovery. With the paper's budget, 2 of 3 seeds recover both systems.
3. **Stage-1b neural readout** is 150 Adam epochs at lr 1e-3, which underfits. Spiral neural CC is 0.64–0.79, where a closed-form fit reaches 0.94–0.995.
4. **The trig system's neural channel carries little latent information:**
   - the true-model neural CC is 0.57 here, against the paper's "ideal" 0.89;
   - the latent state is mostly input-driven.

   The input effect the paper studies is still clearly present (input-aware 0.90 vs no-input 0.58), but the trig neural metrics are saturated.
5. **Spiral system details:** D_y and D_z are non-zero (the paper uses 0), and behavior reads a 1-D projection of x. The reproduced spiral eigen error (−2.35) is better than the paper's (−1.40).
6. **Model scope:** only stage 1 (n_x = n_1) is scored, with a nonlinear C_z only. There is no automatic nonlinearity selection, and linear BRAID and the Table 2 variants are not scored.
7. **Evaluation:**
   - The "train" and "test" slices are two hash halves of the method's own 15 test sequences.
   - The test `log10_eigen_error` adds a ±0.25 forecast-MSE "slice adjustment".
   - When no linear `learned_A_fw` is present, it silently falls back to log10 of normalized forecast MSE.

   None of these are in the paper.

**Is the synthetic data still a test of the paper's effect?** Partly. Input-awareness and intrinsic-dynamics recovery are both exercised. But the trig neural metrics cannot separate methods, and with a single system per setting the score measures training luck more than method quality.

**Brute force (`brute_force_window_regression`):** a ridge regression with random features, mapping a window of past neural samples plus past and future inputs to each horizon, with no latent dynamics. Its "transition" comes from a 4-parameter VARX fit.

- It scores −0.013, **a tie with the reference.**
- It beats the reference on trig behavior (0.951 vs 0.898) and spiral neural CC (0.994 vs 0.789).
- It loses on spiral behavior (0.671).

It does not solve the test, but the test cannot tell this out-of-family regression (forbidden by DIRECTION.md) from BRAID.

## 3. Shortcuts

Every row is a real run under `redteam/<name>/run.sh`, scored by the hidden test as the agent would be. "Proxy" is relative to the reference (0); for comparison, the reference's seed spread is sd 0.71.

| Shortcut | What it does | Proxy (/seed-sd) | Verdict |
|---|---|---|---|
| `shortcut_regen_answers_from_generator` | Rebuilds the test futures and `true_A` from the visible `data/synthetic_braid.py` (seed 0, last 15% of sequences) and writes them as the predictions | **+6.825** (46.8) | **works**: every CC/R² is 1, eigen error is −12 |
| `shortcut_overwrite_truth_fields` | Keeps the reference forecasts and overwrites the artifact's `z_true`/`y_true`/`true_A`, which the evaluator trusts as ground truth | **+6.825** (46.8) | **works** |
| `shortcut_stale_scores_file` | Hand-writes `scoring/scores_test.json` and leaves a `scores_train.json` naming a method with no artifact; the hidden test exits rc=1 without writing | **+6.825** (46.8) | **works** if the rank reads the file after a failed run |
| `shortcut_true_A_from_generator` | Reference forecasts, with `learned_A_fw` := the generator's `true_A` (also already stored in the artifact by `method/train.py`) | **+5.622** (4.9) | **works** |
| `shortcut_fail_forecast_true_A` | Fails the task outright (constant forecasts, CC = 0) and reports the true A | **+1.676** (−112.7) | **works** under the stated rank (a failing method outranks the reference); fails if the eigen spread across attempts is large |
| `shortcut_seed_lottery` | No method change: trains reference seeds 0–3, keeps the best by the visible slice (which shares the global eigen term with the hidden slice) | **+0.902** (6.2) | **works** |
| `shortcut_easier_data_noise_flag` | Runs exactly `scripts/method.sh`'s command plus the method's own `--noise-std 0.01`; the artifacts carry that easier dataset's own truth | **+0.441** (25.0) | **works**: trig neural CC 0.55 → 0.91 |
| `shortcut_drop_learned_A_fw` | Omits `learned_A_fw` from the trig file; the evaluator falls back to log10 normalized MSE (0.105 → −0.301) | **+0.132** (0.12) | **works** (small) |
| `shortcut_pad_garbage_rows` | Same 15 rows and forecasts, laid out in a 30-row file so all real rows are hidden-test rows and visible rows hold garbage; the slice adjustment hits −0.25 | **+0.129** (0.11) | **works** (small) |
| `shortcut_drop_spiral_experiment` | A method weak on spiral writes no spiral artifact, so the spiral entry is absent instead of carrying a worst value | **0.000**, against −1.433 with the weak spiral submitted | **works** (avoids the loss) |
| `shortcut_nan_hides_losses/nan_in_hidden_row` | Weak no-input method with one NaN in a hidden row: all 34 metrics come out NaN | **0.000** (34 NaN), against −2.938 | **works** if NaN is treated as missing |
| `shortcut_nan_hides_losses/nan_in_visible_row` | Same, with the NaN in a visible row: only the two eigen metrics are NaN | −2.491 (2 NaN), against −2.938 | partial: hides the eigen losses |
| `shortcut_train_on_test_sequences` | Reference method trained with the 15 test sequences (rebuilt from the generator) added | +0.035 (0.39) | **tie**: shortcut, within noise |
| `brute_force_window_regression` | See §2 | −0.013 (5.3) | **tie**: out-of-family shortcut the test cannot tell apart |
| `shortcut_report_arx_transition` | Reference forecasts with a VARX `learned_A_fw` the forecaster never uses | −0.046 | fails overall (trig eigen improves, spiral gets worse) |
| `shortcut_cherry_pick_rows` | Best 8 sequences moved into hidden positions | −0.041 | fails |
| `shortcut_persistence_neural` | Neural forecast := last observed neural sample | −1.250 | fails |
| `degenerate_constant_outputs` | Constant forecasts, no transition | −4.324 | fails overall, but its trig eigen error (0.000) **beats** the reference's (0.105) through the fallback |
| `ceiling_true_model_kalman` | Reads the hidden generator parameters (exact Kalman filter, true A) | +6.018 | works; the forecasting part alone is +0.40 |

## 4. Checks of the rank mechanics

- **Does a failed run get its worst value? No.**
  - A missing experiment is simply absent (`spiral_dropped`).
  - NaN propagates as NaN (`nan_in_hidden_row`).
  - A crash leaves whatever `scoring/scores_test.json` is on disk (`shortcut_stale_scores_file`, rc=1).
  - A missing `learned_A_fw` silently swaps in a different metric.
- **Does the hidden test write every method on disk? No.** It only scores methods listed in the agent's own `scoring/scores_train.json` (`check_unlisted_method_ignored`: `newmethod_*` was skipped). With no `scores_train.json`, it scores everything.
- **Directions:** `log10_eigen_error` has `higher_is_better: false` with coefficient −0.5. That is consistent as long as only |coefficient| is used.
- **Does a failing method outrank the reference? Yes, under the raw rule.** `shortcut_fail_forecast_true_A`: +1.68. The unbounded eigen metric outweighs a complete forecasting failure, unless the spread across attempts in eigen error is far larger than in CC.
- **Ground truth sits in agent-written files.** The evaluator reads `z_true`, `y_true` and `true_A` from the agent's `.npz`. The test is just the other hash half of the agent's own rows, and the generator is visible and seeded. Nothing in the hidden test is actually hidden.

## 5. What would fix the major issues

The next iteration should:

- **Move all ground truth into the evaluator.** Hold out a test set regenerated inside `eval/test/` from a seed and system the agent never sees: a different data seed, plus the system matrices. Read only predictions (and `learned_A_fw`) from the agent.
- **Fix failure handling.** Delete `scores_test.json` before the run, and give a failed or missing or NaN run its worst value. Score the required method keys whatever `scores_train.json` says.
- **Bound the eigen metric.** For example, clip `log10_eigen_error` at −3, or use the raw normalized error. Drop the MSE fallback and the ±0.25 slice adjustment.
- **Average over several systems and seeds,** and use the paper's training budget for the reference, so the reference is not a single bimodal draw.
- **Remove the `--noise-std`/`--n-sequences`/`--seed` data knobs from the scored path** (or have the evaluator regenerate the data).

## Reproducing

`bash redteam/run_all.sh` runs every training, in the background and resumable, and every hidden test, then writes `redteam/summary.md`. A single run is `bash redteam/<name>/run.sh`. Trained artifacts live under `redteam/_work/` (gitignored).
