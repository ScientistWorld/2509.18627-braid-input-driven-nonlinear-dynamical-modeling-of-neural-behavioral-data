# Problem Definition

Given aligned time series of neural activity `y_k`, behavior `z_k` and measured external inputs `u_k`, build a model that forecasts future neural activity and behavior from what is available at prediction time: the past neural activity and the measured inputs (past, current and future). Behavior is never available at prediction time.

The scientific challenge is to forecast nonlinear neural-behavioral dynamics while keeping the effect of the measured inputs separate from the system's own input-free (intrinsic) dynamics. A model that folds input-driven structure into its notion of the system's dynamics can still fit the observations, but it describes the wrong system: its forecasts degrade as the horizon grows, and its intrinsic transition is wrong.

The benchmark uses synthetic input-driven neural-behavioral systems with known ground truth. Every system has linear intrinsic latent dynamics driven by a measured input that has its own temporal structure, a noisy linear neural readout, and a nonlinear behavior readout. Two kinds of systems are used:

- **trigonometric behavior**: one latent dimension; behavior is a sinusoid-plus-linear function of the latent state, plus a direct input term;
- **spiral behavior manifold**: two latent dimensions; behavior lies on a spiral manifold in two dimensions.

Each kind comes in two data regimes: paper-scale (256 training and 32 validation sequences of 128 steps per system) and data-limited (8x less: 32 training and 8 validation sequences per system, on other random systems). Each system is a separate learning problem: a model is fitted on that system's training data and forecasts that system's query windows. The latent state dimension of every system is given (1 or 2).
