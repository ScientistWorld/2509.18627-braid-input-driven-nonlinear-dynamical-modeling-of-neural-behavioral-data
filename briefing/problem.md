# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem Definition

Given time series of neural activity `y_k`, behavior `z_k`, and measured external inputs `u_k`, learn a latent dynamical model that can forecast future neural and behavioral observations from past neural activity plus current/future measured inputs.

The benchmark uses the paper's synthetic input-driven dynamical systems from Appendix A.4. The central task is to model nonlinear neural-behavioral data without conflating the measured input dynamics with the intrinsic latent transition dynamics.

The primary reproduced setting is the trigonometric behavior simulation. Data are generated from a latent linear intrinsic transition driven by temporally structured external inputs; neural observations are linear in latent state and input; behavior is a sinusoidal nonlinear readout of latent state plus input.
