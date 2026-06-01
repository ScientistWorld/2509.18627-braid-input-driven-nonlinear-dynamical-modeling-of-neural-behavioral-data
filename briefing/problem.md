# Problem Definition

Given aligned time series of neural activity `y_k`, behavior `z_k`, and measured external inputs `u_k`, build a model that can forecast future neural and behavioral observations from the information available at prediction time: past neural observations and current or future measured inputs.

The scientific challenge is to forecast nonlinear neural-behavioral dynamics while keeping measured input effects separate from the system's input-free intrinsic dynamics. A useful solution should both predict observations accurately and preserve a meaningful estimate of the intrinsic transition in settings where that transition is known.

The packaged benchmark uses synthetic input-driven neural-behavioral time series. The scored settings include a one-dimensional nonlinear behavior readout problem and a two-dimensional behavior-manifold problem. Both expose the same core difficulty: measured inputs drive the observations, but success should not come from absorbing those input effects into the intrinsic transition.
