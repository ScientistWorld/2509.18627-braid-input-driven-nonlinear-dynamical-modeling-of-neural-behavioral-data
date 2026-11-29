"""Hidden generator of the BRAID synthetic benchmark (paper Appendix A.4).

This file lives in ``eval/test/`` only. It draws random input-driven
neural-behavioral systems (equations A.11-A.12 of the paper) and simulates
them. The public files under ``data/benchmark/`` and the hidden answers under
``eval/test/answers/`` are both written once by ``build_benchmark.py``; the
hidden-test evaluator reads the stored answers and never needs to regenerate.

Every random draw comes from a stream keyed by a secret string, the track,
the pool (``public`` or ``test``), the system index and the data block, so test
systems cannot be reproduced without this file.

Tracks (``TRACKS``): each track is one generator family with its own random
systems and its own amount of training data. ``trig_behavior`` and ``spiral``
publish 256 training + 32 validation sequences per system (the paper-scale
setting); ``trig_behavior_lowdata`` and ``spiral_lowdata`` draw different
systems from the same families but publish only 32 training + 8 validation
sequences per system (the data-limited setting).

Generator families (state dimension always equals the ground truth, as in the paper):

* ``trig_behavior`` (A.4.2): n_x = n_y = n_z = n_u = 1. Linear latent dynamics
  driven by a measured input, linear neural readout with a direct input term,
  behavior z = a sin(nu_bar) + b nu_bar + D_z u + noise with nu = C_z x.
* ``spiral`` (A.4.1): n_x = n_y = n_u = n_z = 2. Linear latent dynamics driven
  by a measured input, linear neural readout (D_y = 0), behavior on a spiral
  manifold z = [nu_bar/2 cos(nu_bar), nu_bar/2 sin(nu_bar)] + noise (D_z = 0).

The measured input is itself the output of a separate random linear
state-space model (equation A.12), so it has its own temporal dynamics.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

SECRET = "493c557c1af4b8a2a8812027a2c96f71-braid-hardened-v2"

FAMILIES = ("trig_behavior", "spiral")
# track -> (generator family, training sequences, validation sequences) per system
TRACKS = {
    "trig_behavior": ("trig_behavior", 256, 32),
    "spiral": ("spiral", 256, 32),
    "trig_behavior_lowdata": ("trig_behavior", 32, 8),
    "spiral_lowdata": ("spiral", 32, 8),
}
POOL_SIZES = {"public": 4, "test": 10}

T_TRAIN = 128      # paper Table A.2 sequence length
CTX = 64           # context length of every query window
HORIZON = 16       # forecast horizons 1..16 after the context
N_QUERY = 256      # query windows per system
BURN = 300         # burn-in steps so every sequence starts near stationarity
CAL_SEQ = 64       # calibration run used to fix scales and standardization
CAL_T = 400

DIMS = {
    "trig_behavior": dict(nx=1, ny=1, nz=1, nu=1, nxu=2),
    "spiral": dict(nx=2, ny=2, nz=2, nu=2, nxu=2),
}


def stream(*parts) -> np.random.Generator:
    key = "|".join([SECRET] + [str(p) for p in parts]).encode("utf-8")
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "big")
    return np.random.default_rng(seed)


def _basis(rng: np.random.Generator, n: int, max_cond: float = 3.0) -> np.ndarray:
    """Random invertible matrix with condition number at most ``max_cond``."""
    if n == 1:
        return np.array([[rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.3)]])
    q1, _ = np.linalg.qr(rng.normal(size=(n, n)))
    q2, _ = np.linalg.qr(rng.normal(size=(n, n)))
    s = np.ones(n)
    s[1:] = np.exp(-rng.uniform(0.0, np.log(max_cond), size=n - 1))
    return q1 @ np.diag(s) @ q2


def _transition(rng: np.random.Generator, n: int, r_lo: float, r_hi: float,
                p_complex: float = 0.7, p_pos: float = 0.8) -> np.ndarray:
    """Random stable transition matrix with eigenvalue magnitudes in [r_lo, r_hi]."""
    if n == 1:
        sign = 1.0 if rng.random() < p_pos else -1.0
        return np.array([[sign * rng.uniform(r_lo, r_hi)]])
    if rng.random() < p_complex:
        r = rng.uniform(r_lo, r_hi)
        th = rng.uniform(0.15, 0.9)
        core = r * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    else:
        mags = rng.uniform(r_lo, r_hi, size=2)
        signs = np.where(rng.random(2) < p_pos, 1.0, -1.0)
        core = np.diag(mags * signs)
    p = _basis(rng, 2)
    return p @ core @ np.linalg.inv(p)


@dataclass
class System:
    sim: str           # generator family
    track: str
    pool: str
    index: int
    A: np.ndarray
    B: np.ndarray
    Cy: np.ndarray
    Dy: np.ndarray
    Cz: np.ndarray
    Dz: np.ndarray
    Au: np.ndarray
    Cu: np.ndarray
    sig_vu: np.ndarray
    sig_w: float
    sig_v: float
    sig_eps: np.ndarray
    beh: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.pool}_{self.index:02d}"

    @property
    def dims(self) -> dict:
        return DIMS[self.sim]

    def behavior(self, x: np.ndarray) -> np.ndarray:
        nu = x @ self.Cz.T  # (..., 1)
        nub = self.beh["s"] * nu[..., 0] / self.beh["nu_sd"]
        if self.sim == "trig_behavior":
            return (self.beh["a"] * np.sin(nub) + self.beh["b"] * nub)[..., None]
        return np.stack([0.5 * nub * np.cos(nub), 0.5 * nub * np.sin(nub)], axis=-1)

    def to_arrays(self) -> dict:
        """Everything the true-model oracle needs, as flat numpy arrays."""
        out = {k: np.asarray(getattr(self, k), dtype=np.float64)
               for k in ("A", "B", "Cy", "Dy", "Cz", "Dz", "sig_w", "sig_v", "sig_eps")}
        for k, v in self.beh.items():
            out[f"beh_{k}"] = np.asarray(v, dtype=np.float64)
        for k, v in self.stats.items():
            out[f"stat_{k}"] = np.asarray(v, dtype=np.float64)
        return out


def _raw_run(sys_: System, rng: np.random.Generator, n_seq: int, T: int,
             with_obs: bool = True, drive: str = "both") -> dict:
    """Simulate ``n_seq`` independent sequences of length ``T`` after burn-in.

    ``drive`` = "both" (normal), "input" (no process noise) or "noise" (no input
    drive) is only used during calibration.
    """
    d = sys_.dims
    nx, ny, nz, nu, nxu = d["nx"], d["ny"], d["nz"], d["nu"], d["nxu"]
    xu = np.zeros((n_seq, nxu))
    x = np.zeros((n_seq, nx))
    X = np.empty((n_seq, T, nx))
    U = np.empty((n_seq, T, nu))
    Y = np.empty((n_seq, T, ny)) if with_obs else None
    Z = np.empty((n_seq, T, nz)) if with_obs else None
    w_scale = 0.0 if drive == "input" else sys_.sig_w
    b_mat = np.zeros_like(sys_.B) if drive == "noise" else sys_.B
    for t in range(BURN + T):
        u = xu @ sys_.Cu.T + sys_.sig_vu * rng.standard_normal((n_seq, nu))
        if with_obs:
            y = x @ sys_.Cy.T + u @ sys_.Dy.T + sys_.sig_v * rng.standard_normal((n_seq, ny))
            z = sys_.behavior(x) + u @ sys_.Dz.T + sys_.sig_eps * rng.standard_normal((n_seq, nz))
        if t >= BURN:
            k = t - BURN
            X[:, k], U[:, k] = x, u
            if with_obs:
                Y[:, k], Z[:, k] = y, z
        x = x @ sys_.A.T + u @ b_mat.T + w_scale * rng.standard_normal((n_seq, nx))
        xu = xu @ sys_.Au.T + rng.standard_normal((n_seq, nxu))
    return {"x": X, "u": U, "y": Y, "z": Z}


def make_system(track: str, pool: str, index: int) -> System:
    sim = TRACKS[track][0]
    d = DIMS[sim]
    nx, ny, nz, nu, nxu = d["nx"], d["ny"], d["nz"], d["nu"], d["nxu"]
    rng = stream(track, pool, index, "params")

    if sim == "trig_behavior":
        A = _transition(rng, 1, 0.5, 0.95)
        B = np.array([[rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5)]])
        Cy = np.array([[rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.2)]])
        Dy = rng.normal(scale=0.3, size=(ny, nu))
        Cz = np.array([[rng.choice([-1.0, 1.0])]])
        Dz = rng.normal(scale=0.15, size=(nz, nu))
        beh = {"a": rng.uniform(1.0, 1.5), "b": rng.uniform(0.15, 0.35), "s": rng.uniform(1.6, 2.2)}
        eps_rel = np.array([rng.uniform(0.25, 0.4)])
    elif sim == "spiral":
        p_real = rng.random()
        if p_real < 0.7:
            A = _transition(rng, 2, 0.75, 0.97, p_complex=1.0)
        else:
            A = _transition(rng, 2, 0.4, 0.95, p_complex=0.0)
        B = _basis(rng, 2)
        Cy = _basis(rng, 2)
        Cy = Cy / np.linalg.norm(Cy, axis=1, keepdims=True)
        Dy = np.zeros((ny, nu))
        ang = rng.uniform(0, 2 * np.pi)
        Cz = np.array([[np.cos(ang), np.sin(ang)]])
        Dz = np.zeros((nz, nu))
        beh = {"a": 0.0, "b": 0.0, "s": rng.uniform(1.0, 1.4)}
        eps_rel = rng.uniform(0.1, 0.2, size=nz)
    else:
        raise ValueError(sim)

    Au = _transition(rng, nxu, 0.85, 0.98)
    Cu = rng.normal(size=(nu, nxu))
    sig_vu = 0.2 * np.ones(nu)
    kappa = rng.uniform(2.0, 5.0)          # input-driven : noise-driven latent variance
    sig_v = rng.uniform(0.3, 0.45)         # neural observation noise (latent has unit variance)

    sys_ = System(sim, track, pool, index, A=A, B=B, Cy=Cy, Dy=Dy, Cz=Cz, Dz=Dz, Au=Au, Cu=Cu,
                  sig_vu=sig_vu, sig_w=1.0, sig_v=sig_v, sig_eps=np.zeros(nz),
                  beh=dict(beh, nu_sd=1.0))

    # --- calibration: unit-variance input, input:noise latent variance kappa,
    # unit average latent variance, behavior noise relative to its signal.
    cal = stream(track, pool, index, "calibration")
    run = _raw_run(sys_, cal, CAL_SEQ, CAL_T, with_obs=False)
    u_sd = run["u"].reshape(-1, nu).std(axis=0)
    sys_.Cu = sys_.Cu / u_sd[:, None]
    sys_.sig_vu = sys_.sig_vu / u_sd
    x_in = _raw_run(sys_, cal, CAL_SEQ, CAL_T, with_obs=False, drive="input")["x"].reshape(-1, nx)
    x_w = _raw_run(sys_, cal, CAL_SEQ, CAL_T, with_obs=False, drive="noise")["x"].reshape(-1, nx)
    tr_in = float(np.trace(np.atleast_2d(np.cov(x_in.T))))
    tr_w = float(np.trace(np.atleast_2d(np.cov(x_w.T))))
    sys_.B = sys_.B * np.sqrt(kappa * tr_w / tr_in)
    c = np.sqrt(nx / ((1.0 + kappa) * tr_w))
    sys_.B = sys_.B * c
    sys_.sig_w = float(c)

    run = _raw_run(sys_, cal, CAL_SEQ, CAL_T, with_obs=False)
    nu_lat = (run["x"] @ sys_.Cz.T)[..., 0]
    sys_.beh["nu_sd"] = float(nu_lat.std())
    f_sd = sys_.behavior(run["x"]).reshape(-1, nz).std(axis=0)
    sys_.sig_eps = eps_rel * f_sd

    run = _raw_run(sys_, cal, CAL_SEQ, CAL_T, with_obs=True)
    sys_.stats = {
        "u_mu": run["u"].reshape(-1, nu).mean(0), "u_sd": run["u"].reshape(-1, nu).std(0),
        "y_mu": run["y"].reshape(-1, ny).mean(0), "y_sd": run["y"].reshape(-1, ny).std(0),
        "z_mu": run["z"].reshape(-1, nz).mean(0), "z_sd": run["z"].reshape(-1, nz).std(0),
        "x_cov": np.atleast_2d(np.cov(run["x"].reshape(-1, nx).T)),
    }
    return sys_


def simulate_block(sys_: System, block: str, n_seq: int, T: int) -> dict:
    """Standardized float32 arrays for one data block of one system."""
    run = _raw_run(sys_, stream(sys_.track, sys_.pool, sys_.index, block), n_seq, T)
    st = sys_.stats
    return {
        "y": ((run["y"] - st["y_mu"]) / st["y_sd"]).astype(np.float32),
        "z": ((run["z"] - st["z_mu"]) / st["z_sd"]).astype(np.float32),
        "u": ((run["u"] - st["u_mu"]) / st["u_sd"]).astype(np.float32),
    }


def systems(track: str, pool: str) -> list[System]:
    return [make_system(track, pool, i) for i in range(POOL_SIZES[pool])]
