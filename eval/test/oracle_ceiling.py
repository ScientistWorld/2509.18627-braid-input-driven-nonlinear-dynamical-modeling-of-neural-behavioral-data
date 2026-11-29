"""True-model ceiling on the hidden test systems (diagnostic only).

Runs the exact Kalman filter of every test system with its true generator
parameters on the query contexts, forecasts with the future measured inputs,
and takes E[f(C_z x)] under the Gaussian posterior for behavior. This is the
"True model (ideal)" row of the paper's Table 2 for this benchmark. Scores are
computed in memory with the hidden-test metric code and written to a JSON file
outside the prediction root, so they are never ranked.

Usage: python eval/test/oracle_ceiling.py --output tmp/hardening/oracle_ceiling.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402


def _behavior(sim: str, p: dict, nu: np.ndarray) -> np.ndarray:
    nub = p["p_beh_s"] * nu / p["p_beh_nu_sd"]
    if sim.startswith("trig_behavior"):
        return (p["p_beh_a"] * np.sin(nub) + p["p_beh_b"] * nub)[..., None]
    return np.stack([0.5 * nub * np.cos(nub), 0.5 * nub * np.sin(nub)], axis=-1)


def kalman_forecasts(sim: str, p: dict) -> tuple[np.ndarray, np.ndarray]:
    A, B, Cy, Dy, Cz, Dz = (np.atleast_2d(p[f"p_{k}"]) for k in ("A", "B", "Cy", "Dy", "Cz", "Dz"))
    nx, ny = A.shape[0], Cy.shape[0]
    u = p["query_u"] * p["p_stat_u_sd"] + p["p_stat_u_mu"]
    y = p["query_y"] * p["p_stat_y_sd"] + p["p_stat_y_mu"]
    Q = float(p["p_sig_w"]) ** 2 * np.eye(nx)
    R = float(p["p_sig_v"]) ** 2 * np.eye(ny)
    m = np.zeros((u.shape[0], nx))
    P = np.atleast_2d(p["p_stat_x_cov"]).copy()
    for t in range(E.CTX):
        S = Cy @ P @ Cy.T + R
        K = P @ Cy.T @ np.linalg.inv(S)
        m = m + (y[:, t] - m @ Cy.T - u[:, t] @ Dy.T) @ K.T
        P = (np.eye(nx) - K @ Cy) @ P
        m = m @ A.T + u[:, t] @ B.T
        P = A @ P @ A.T + Q
    nodes, weights = np.polynomial.hermite_e.hermegauss(60)
    weights = weights / weights.sum()
    yp = np.zeros((u.shape[0], E.H, ny))
    zp = np.zeros((u.shape[0], E.H, Dz.shape[0]))
    for h in range(1, E.H + 1):
        t = E.CTX - 1 + h
        yp[:, h - 1] = m @ Cy.T + u[:, t] @ Dy.T
        mu = (m @ Cz.T)[:, 0]
        sd = float(np.sqrt((Cz @ P @ Cz.T).item()))
        f = _behavior(sim, p, mu[:, None] + sd * nodes[None, :])  # (n, nodes, nz)
        zp[:, h - 1] = np.einsum("k,nkd->nd", weights, f) + u[:, t] @ Dz.T
        m = m @ A.T + u[:, t] @ B.T
        P = A @ P @ A.T + Q
    yp = (yp - p["p_stat_y_mu"]) / p["p_stat_y_sd"]
    zp = (zp - p["p_stat_z_mu"]) / p["p_stat_z_sd"]
    return yp, zp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = {}
    for sim, exp in E.EXPERIMENTS.items():
        rows = []
        for path in sorted((E.ANSWERS / sim).glob(f"{E.POOL}_*.npz")):
            with np.load(path, allow_pickle=False) as f:
                p = {k: f[k] for k in f.files}
            yp, zp = kalman_forecasts(sim, p)
            sys_ = {"answer_y": p["answer_y"].astype(np.float64),
                    "answer_z": p["answer_z"].astype(np.float64),
                    "query_u": p["query_u"].astype(np.float64),
                    "true_eigenvalues": p["true_eigenvalues"]}
            rows.append(E.system_metrics(yp, zp, sys_))
        out[exp] = {m: float(np.mean([r[m] for r in rows])) for m in E.METRICS}
        out[exp]["_per_system_behavior_cc_h1"] = [r["behavior_cc_h1"] for r in rows]
        out[exp]["_per_system_neural_cc_h1"] = [r["neural_cc_h1"] for r in rows]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
