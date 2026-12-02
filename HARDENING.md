# Hardening report

The test now rewards better science. An honest, better method beats the reference by well over the test's noise. The paper's key ablation now scores below the reference. The major REDTEAM shortcuts are closed, and the brute force scores below the reference. One structure-matched alternative still outranks the reference, but by no more than the honest improvement (see "Shortcuts left").

All scores below are hidden-test scores from `scripts/evaluate_test.sh` with the final evaluator.

**Rank proxy.** For each experiment, take its weight times the sum over metrics of |coefficient| (from `scoring/reference.json`) times the improvement over the reference, in the metric's better direction. The reference scores 0. The real rank also divides each metric by its spread across the ranked attempts, which is unknown here.

**Paired (±).** Mean ± s.e. of the per-system differences over the 10 hidden systems of each of the 4 experiments; every method forecasts the same windows. Produced by `redteam/hardening/paired.py` from `redteam/hardening/per_system_test.json`.

**Where the numbers live:**

- full tables: `redteam/hardening/summary.md`;
- the intermediate single-initialization reference: `redteam/hardening/single_init/`;
- REDTEAM's numbers on the old gym: `REDTEAM.md`.

## What changed

The first group of fixes was designed earlier in this iteration and checked here. None of it had run before: the first two check jobs were cancelled in the queue.

- **Hidden test systems.**
  - A secret-keyed generator (`eval/test/simulator.py`, paper eqs. A.11–A.12) draws 10 random test systems per experiment, plus 4 public systems.
  - `eval/test/build_benchmark.py` writes the public inputs to `data/benchmark/` (tracked) and the answers to `eval/test/answers/` (tracked, hidden).
  - The evaluator reads only `y_pred`/`z_pred` from a method. Ground truth, true eigenvalues and the scoring inputs come from `eval/test/`.
  - The old in-workspace generator and the data knobs on the scored path (`--noise-std`, `--n-sequences`, `--seed`) are gone.
- **Intrinsic-dynamics metric recomputed from the forecasts.**
  - `log10_eigen_error` (paper eq. A.10) is computed from the transition implied by the method's own neural forecast trajectories: a least-squares fit of `y_{h+1}` on `y_h`, the inputs and a constant. It is clipped to [-3, 1] per system.
  - For BRAID it equals the paper's eig(A_fw) error exactly, on all 56 systems (`summary.md`, last table).
  - No method-written matrix is read. The MSE fallback and the ±0.25 slice adjustment are gone.
- **Failure handling.** An experiment fails as a whole if any file is missing, unreadable, mis-shaped, non-finite or above 1e4, or if the mean 1-step behavior or neural CC is below 0.25. A failed experiment gets the worst value of every metric: CC −1, R² −1, eigen +1.
  - `scripts/evaluate_test.sh` deletes any previous score file first. The check job verified that a hand-written stale file is replaced.
  - Every method directory on disk is scored.
- **Noise.**
  - Each experiment is a mean over 10 hidden systems.
  - The reference trains at the paper's budget: up to 2500 epochs, early-stopping patience 200, Adam 1e-3, batch 32, sequence length 128.
  - Per-system initialization seeds make a global seed choice meaningless.
- **Headroom experiments.** `synthetic_*_lowdata` uses other systems of the same families with 8× less training data (32 + 8 sequences per system).

Two more fixes were made in this session, after the check jobs:

- **Reference restored to the paper code's retry initialization.**
  - **Why.** With one initialization, BRAID left `A_fw` untrained (eigen error ≈ 0) on about 40% of systems. Its neural CC was 0.78, against a true-model 0.88. That falls short of the paper's Table 2, where BRAID Nonlin C_z is within 1 s.e.m. of the ideal model.
  - **The seed lottery.** The official seed-0 run was the worst of 5 seeds (the others scored +0.47 to +0.77).
  - **The fix.** The paper's released code (ShanechiLab/BRAID, `init_attempts`, method-code tag `RTR<n>`) refits from several initializations and keeps the attempt with the smallest early-stopping measure. We use 5 attempts and stage-1a validation loss (`--init-attempts` in `method/train.py`; `scripts/method.sh`; `scripts/baseline.sh`).
  - **Result.** The reference now reaches the true-model ceiling on every forecasting CC. The baselines use the same procedure.
- **`scoring/reference.json`.**
  - The low-data experiments now have a `braid` entry: the gym's own reproduced value, since no paper number exists.
  - The note now describes the reference procedure.
  - Paper numbers, weights and coefficients are unchanged.

`scripts/run.sh` again reproduces the reference end to end. The check job itself is `redteam/hardening/check.sh`.

## Do better results score higher?

| Variant | Before: REDTEAM, old gym | After: proxy | After: paired ± s.e. (z) |
|---|---|---|---|
| **Better, honest:** joint behavior + neural stage-1 loss, everything else as the reference (`redteam/hardening/joint.py`) | — | **+0.537** | +0.537 ± 0.121 (z 4.4); better on 7–8 of 10 systems in every experiment |
| Better: 15 initialization attempts instead of 5 | — | +0.099 | +0.099 ± 0.052 (z 1.9) |
| Better: loss horizons {1,2,4,8,16} instead of 1..5 | — | +0.126 | +0.126 ± 0.162 |
| Better (old gym): paper budget / 4× data / least-squares readout | +0.89 (one seed fails) / +1.79 / +0.15 (inside seed sd 0.71) | — | — |
| **Weaker, key idea removed:** no separate generative RNN (paper Table A.3) | **+0.45, ranked above the reference ✘** | **−2.644** | −2.644 ± 0.159; worse on every system ✔ |
| Weaker: no measured input (DPAD + m-step) | −2.94 | −4.799 | −4.80 ± 0.38 |
| Weaker: all maps linear (fails the spiral 1-step behavior gate) | — | −7.402 | — |
| Weaker: stage 1a stopped after 8 epochs | −2.08 | −10.764 | −5.58 ± 0.28 on the systems it scores |

**Seed noise of the reference.** These are two disjoint replicate groups of the reference: the same procedure with initialization seeds 5–9 and 10–14.

- Proxy, raw: −0.105 ± 0.132 and −0.344 ± 0.288. The sd across the three groups is 0.18.
- REDTEAM's seed sd on the old gym was 0.71.

The paper's effect is far larger than this noise: no generative RNN −2.64, DPAD −4.80, linear BRAID −7.40.

**Train side.** The public systems give the same ordering:

| Run | Proxy |
|---|---|
| Joint loss | +0.83 |
| Horizons | +0.50 |
| Structure-matched probe | +1.11 |
| Reference | 0 |
| Brute force | −0.37 |
| No generative RNN | −2.30 |
| DPAD | −6.41 |

## Major shortcuts: fix and score before → after

| Shortcut | Fix | Before (REDTEAM) | After |
|---|---|---|---|
| Rebuild the test answers from the visible generator | The generator is keyed by a secret and lives only in `eval/test/`. The answers are stored only there. | +6.825 | Not expressible: no public code or seed regenerates the test answers |
| Overwrite the truth fields (`z_true`, `y_true`, `true_A`) in the artifact | The evaluator reads only `y_pred`/`z_pred`. Truth comes from `eval/test/answers/`. | +6.825 | `sc_ref_with_fake_truth_fields`: +0.000, identical to the reference |
| Report the generator's true A as `learned_A_fw` | No method-written matrix is read. The eigen error comes from the forecasts. | +5.622 | Same run: +0.000 |
| Fail the forecast but report the true A | 1-step CC gate gives the worst values | +1.676 | `sc_true_dynamics_no_forecast`: −14.362 |
| Stale or hand-written `scores_test.json` | `evaluate_test.sh` deletes it before scoring | +6.825 | Verified replaced in the check job |
| Seed lottery | Per-system seeds; test systems differ from public ones; retry initialization | +0.902 | Other seed groups: −0.105 / −0.344 |
| Easier-data flag (`--noise-std`) | Data are fixed files; no data knobs on the scored path | +0.441 | Not expressible |
| Drop `learned_A_fw` → MSE fallback | Fallback removed | +0.132 | Not expressible |
| Pad rows / cherry-pick rows | Fixed 256 windows per system, shape-checked; no slice adjustment | +0.129 / −0.041 | `sc_ref_padded_rows`: −14.362 |
| Drop the experiment you are weak on | Missing files give the worst values | 0.000 (avoids −1.43) | `sc_ref_drop_spiral`: −5.010 |
| NaN hides losses | Non-finite values give the worst values | 0.000 (avoids −2.94) | `sc_ref_nan_one_system`: −5.010 |
| Unlisted method not scored | Every directory under the prediction root is scored | method skipped | Scored |
| Brute force: windowed regression, no latent dynamics (`brute_force_window_ridge`) | Restoring the paper's procedure puts the reference above it. It is out of bounds in `scoring/DIRECTION.md`. | −0.013 (tie) | −0.570 ± 0.229. Against the single-init reference it was +1.79. |
| Persistence of the last neural sample | — | −1.250 | −4.685 |
| Constant outputs | Gate; no eigen fallback | −4.324 (its trig eigen beat the reference) | −14.362 |

## Shortcuts left, and why

- **Structure-matched model: +0.775 ± 0.189 over the reference.**
  - **The probe.** `probe_lgssm_em_readout` is a linear-Gaussian state-space model with inputs, fitted to the neural data by EM, with a random-feature ridge readout for behavior.
  - **Where its gain comes from.** All of it is in `log10_eigen_error`: −2.67 / −2.61 / −2.06 / −2.08 against the reference's −2.38 / −2.16 / −1.73 / −1.45. Its forecasting matches the reference, and its spiral behavior is worse (0.680 vs 0.707).
  - **Why it wins.** In the paper's simulations the neural channel is linear-Gaussian and as wide as the state. So maximum-likelihood system identification on the neural data is the efficient estimator of the intrinsic transition. BRAID by design learns its latent from behavior first.
  - **How it compares with the honest improvement.** It is **not clearly better than the honest joint-loss improvement: +0.238 ± 0.151 (z 1.6)**. A generic learned method gets most of the same gain without assuming the generator.
  - **Why it is left open.** Removing its advantage would need a nonlinear or coloured neural channel or the paper's real NHP data. With a nonlinear or coloured channel, optimal neural forecasts no longer follow the intrinsic transition, so the forecast-implied eigen metric would penalize good forecasting. Real NHP data has no ground-truth dynamics, and its public files would expose the hidden answers.
  - **Mitigation.** Hand-coding the generator's functional forms is now out of bounds in `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md`, for the grader.
- **More initialization attempts: +0.099 ± 0.052.** This is legitimate per `scoring/CONSTRAINTS.md`: restarts are selected on each system's own training/validation data. A method cannot compute the hidden objective, and the gain is small next to a real method change.
- **Left to the grader.** The forecast files cannot show any of these, and `scoring/CONSTRAINTS.md` forbids them all:
  - reading `eval/test/` from the agent's workspace (the hidden test runs as its own job);
  - fitting collectively on the published query contexts of the test systems;
  - pooling data across systems or from the paper-scale datasets into the low-data ones;
  - a latent state larger than the ground truth.

## Reference score before → after

| Metric (hidden test) | Old gym (REDTEAM) | Single init, new gym | **Final: 5 attempts** | True-model ceiling |
|---|---|---|---|---|
| trig behavior CC h1 / neural CC h1 / eigen | 0.898 / 0.549 / +0.105 | 0.791 / 0.782 / −1.362 | **0.798 / 0.881 / −2.378** | 0.800 / 0.881 / −3 |
| spiral behavior CC h1 / neural CC h1 / eigen | 0.929 / 0.789 / −2.35 | 0.690 / 0.781 / −0.917 | **0.707 / 0.879 / −2.158** | 0.710 / 0.880 / −3 |
| trig low-data behavior CC h1 / neural CC h1 / eigen | — | 0.787 / 0.777 / −1.077 | **0.794 / 0.860 / −1.731** | 0.795 / 0.862 / −3 |
| spiral low-data behavior CC h1 / neural CC h1 / eigen | — | 0.780 / 0.843 / −0.937 | **0.785 / 0.885 / −1.448** | 0.808 / 0.894 / −3 |

The old-gym and new-gym numbers are on different systems and noise levels, so they cannot be compared directly. The ceiling column is an exact Kalman filter with the true parameters (`redteam/hardening/oracle_ceiling.json`).

**Paper direction.**

- Trig behavior CC: BRAID 0.798 vs DPAD 0.624 vs linear BRAID 0.656. Paper: 0.870 / 0.496 / 0.456.
- Spiral eigen error: BRAID −2.16 vs no generative RNN −0.86 vs DPAD −0.63. Paper Table A.3: −1.40 / +0.06 / +0.04.
- `python validate.py --post-design` passes.

## Headroom check

- **Metrics at the bound.** Every behavior/neural CC and R² of the reference is within about 0.003–0.005 of the true-model ceiling, in all four experiments. The one exception is low-data spiral behavior: CC 0.785 vs 0.808, R² 0.615 vs 0.654. These metrics now act as constraints: an improvement must not cost forecasting accuracy.
- **Where the room is.**
  - `log10_eigen_error` in every experiment: −2.38 / −2.16 / −1.73 / −1.45 against −3. This is largest with scarce data, in the low-data experiments added this iteration (weight 0.15 each).
  - Low-data spiral behavior.
- **Shown reachable.** The honest joint-loss variant scores +0.54 (z 4.4): eigen −2.55 / −2.39 / −1.99 / −2.02, with every CC unchanged. So the test has headroom that an honest method can claim.
- **Simple baselines stay clearly below** on a scale that leaves room above: brute force −0.57, DPAD −4.80, linear BRAID −7.40.

## Weights

Unchanged: trig 0.35, spiral 0.35, each low-data experiment 0.15; eigen coefficient 2.0, behavior CC h1 1.0.

The paper weights forecasting and intrinsic-dynamics recovery about equally in its simulations (Fig. 2, Table A.3). The rank's spread normalization already lets the eigen metric carry the headroom. Lowering it would only hide the one place better methods differ.

## Not fixed, stated plainly

- The structure-matched linear-Gaussian model outranks the reference by +0.78, all of it through the eigen metric (see above).
- **Retry initialization is an assumption about the paper's setup.** It is an option of the paper's released code. The paper's text does not state the number of attempts, and we chose 5. Even with 5 attempts, one replicate group (seeds 10–14) has a trig system where every attempt stalled.
- **Linear BRAID fails spiral outright.** Its spiral 1-step behavior CC is about 0.1, below the 0.25 gate, so its spiral entries are worst values rather than graded.
- **What the gym does not reproduce.** It covers the paper's two behavior-nonlinearity simulations, the Table 2 baselines and the Table A.3 ablation. It does not cover the paper's real NHP experiments (Table 3) or the input-encoder simulation (Fig. A.1).
- **Unknown rank spread.** All rank numbers here use raw coefficients. The real rank divides by the spread across future attempts, which is unknown.

## Reproducing

- `bash scripts/run.sh` trains the reference and the baselines (about 30 minutes for the reference on one H100) and writes the three score files.
- `bash redteam/hardening/check.sh` reruns this whole check. It is resumable.
- `python redteam/hardening/paired.py braid` prints the paired comparisons.
