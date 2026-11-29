"""Visible (train-side) evaluator for the BRAID synthetic benchmark.

Scores every method directory under the prediction root (default
``checkpoints/braid_synthetic/``) on the public systems
``data/benchmark/<sim>/public_*.npz``, whose answers and true eigenvalues are
published. The interface and metrics are the same as the hidden test, which
scores the ``test_*`` systems instead:

    <pred_root>/<method>/<sim>/<sys>.npz  with
        y_pred  (n_query, 16, n_y)   neural forecasts at steps 1..16
        z_pred  (n_query, 16, n_z)   behavior forecasts at steps 1..16

Metrics (averaged over systems): Pearson CC and R^2 (clipped to [-1, 1]) of
behavior and neural forecasts at steps 1, 4, 8, 16, and ``log10_eigen_error``:
log10 normalized eigenvalue error (paper eq. A.10, clipped to [-3, 1]) of the
input-free transition implied by the method's own neural forecast
trajectories (least-squares fit of y_{h+1} on y_h, the inputs at steps h and
h+1 and a constant). Missing, malformed or non-finite files, or a mean
1-step behavior/neural CC below 0.25, give the worst value of every metric of
the experiment (CC = -1, R^2 = -1, log10_eigen_error = +1).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "data" / "benchmark"

SLICE = "train"
POOL = "public"
EXPERIMENTS = {
    "trig_behavior": "synthetic_trig_behavior",
    "spiral": "synthetic_spiral_intrinsic",
    "trig_behavior_lowdata": "synthetic_trig_behavior_lowdata",
    "spiral_lowdata": "synthetic_spiral_intrinsic_lowdata",
}
CONTEXT, STEPS = 64, 16
HORIZONS = (1, 4, 8, 16)
MIN_CC = 0.25
LOG_EIG_RANGE = (-3.0, 1.0)
R2_RANGE = (-1.0, 1.0)
ABS_LIMIT = 1e4

METRIC_NAMES = (
    [f"behavior_cc_h{h}" for h in HORIZONS]
    + [f"neural_cc_h{h}" for h in HORIZONS]
    + [f"behavior_r2_h{h}" for h in HORIZONS]
    + [f"neural_r2_h{h}" for h in HORIZONS]
    + ["log10_eigen_error"]
)
FAILED = {m: (LOG_EIG_RANGE[1] if m == "log10_eigen_error" else -1.0) for m in METRIC_NAMES}


def pearson(pred: np.ndarray, true: np.ndarray) -> float:
    a = pred - pred.mean(axis=0)
    b = true - true.mean(axis=0)
    denom = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    vals = np.where(denom > 1e-12, np.sum(a * b, axis=0) / np.maximum(denom, 1e-300), 0.0)
    return float(np.mean(vals))


def rsquared(pred: np.ndarray, true: np.ndarray) -> float:
    resid = np.sum((true - pred) ** 2, axis=0)
    total = np.sum((true - true.mean(axis=0)) ** 2, axis=0)
    return float(np.mean(np.clip(1.0 - resid / np.maximum(total, 1e-12), *R2_RANGE)))


def forecast_transition(y_pred: np.ndarray, u_query: np.ndarray) -> np.ndarray:
    n_y, n_u = y_pred.shape[-1], u_query.shape[-1]
    cur = y_pred[:, :-1].reshape(-1, n_y)
    nxt = y_pred[:, 1:].reshape(-1, n_y)
    u_cur = u_query[:, CONTEXT: CONTEXT + STEPS - 1].reshape(-1, n_u)
    u_nxt = u_query[:, CONTEXT + 1: CONTEXT + STEPS].reshape(-1, n_u)
    design = np.hstack([u_cur, u_nxt, np.ones((cur.shape[0], 1))])
    cur_r = cur - design @ np.linalg.lstsq(design, cur, rcond=None)[0]
    nxt_r = nxt - design @ np.linalg.lstsq(design, nxt, rcond=None)[0]
    left, sing, right = np.linalg.svd(cur_r, full_matrices=False)
    ok = sing > 1e-6 * max(float(np.linalg.norm(cur)), 1e-12)
    if not np.any(ok):
        return np.zeros((n_y, n_y))
    coef = right[ok].T @ np.diag(1.0 / sing[ok]) @ left[:, ok].T @ nxt_r
    return coef.T


def eigen_error(mat: np.ndarray, true_eigs: np.ndarray) -> float:
    est = np.linalg.eigvals(mat)
    lam = np.asarray(true_eigs, dtype=np.complex128)
    sq = min(float(np.sum(np.abs(lam - est[list(order)]) ** 2))
             for order in itertools.permutations(range(len(est))))
    rel = np.sqrt(sq) / max(float(np.sqrt(np.sum(np.abs(lam) ** 2))), 1e-12)
    return float(np.clip(np.log10(max(rel, 1e-12)), *LOG_EIG_RANGE))


def metrics_one(y_pred, z_pred, ref) -> dict:
    res = {}
    for h in HORIZONS:
        res[f"behavior_cc_h{h}"] = pearson(z_pred[:, h - 1], ref["answer_z"][:, h - 1])
        res[f"neural_cc_h{h}"] = pearson(y_pred[:, h - 1], ref["answer_y"][:, h - 1])
        res[f"behavior_r2_h{h}"] = rsquared(z_pred[:, h - 1], ref["answer_z"][:, h - 1])
        res[f"neural_r2_h{h}"] = rsquared(y_pred[:, h - 1], ref["answer_y"][:, h - 1])
    res["log10_eigen_error"] = eigen_error(forecast_transition(y_pred, ref["query_u"]),
                                           ref["true_eigenvalues"])
    return res


def public_systems(sim: str) -> list[dict]:
    paths = sorted((PUBLIC / sim).glob(f"{POOL}_*.npz"))
    if not paths:
        raise SystemExit(f"no public systems under {PUBLIC / sim}")
    out = []
    for p in paths:
        with np.load(p, allow_pickle=False) as f:
            out.append({
                "name": p.stem,
                "answer_y": f["answer_y"].astype(np.float64),
                "answer_z": f["answer_z"].astype(np.float64),
                "query_u": f["query_u"].astype(np.float64),
                "true_eigenvalues": f["true_eigenvalues"],
            })
    return out


def read_forecasts(path: Path, n: int, n_y: int, n_z: int):
    if not path.is_file():
        return None, f"missing {path.name}"
    try:
        with np.load(path, allow_pickle=False) as f:
            if "y_pred" not in f.files or "z_pred" not in f.files:
                return None, f"{path.name}: y_pred/z_pred missing"
            yp = np.asarray(f["y_pred"], dtype=np.float64)
            zp = np.asarray(f["z_pred"], dtype=np.float64)
    except Exception as exc:  # noqa: BLE001
        return None, f"{path.name}: unreadable ({type(exc).__name__})"
    if yp.shape != (n, STEPS, n_y) or zp.shape != (n, STEPS, n_z):
        return None, f"{path.name}: shapes {yp.shape}/{zp.shape}"
    if not (np.all(np.isfinite(yp)) and np.all(np.isfinite(zp))):
        return None, f"{path.name}: non-finite values"
    if max(float(np.max(np.abs(yp))), float(np.max(np.abs(zp)))) > ABS_LIMIT:
        return None, f"{path.name}: values beyond {ABS_LIMIT:g}"
    return (yp, zp), None


def evaluate_method(mdir: Path, sim: str, systems: list[dict]) -> tuple[dict, str]:
    rows = []
    for ref in systems:
        got, err = read_forecasts(mdir / sim / f"{ref['name']}.npz", ref["answer_y"].shape[0],
                                  ref["answer_y"].shape[-1], ref["answer_z"].shape[-1])
        if err is not None:
            return dict(FAILED), f"failed: {err}"
        rows.append(metrics_one(got[0], got[1], ref))
    mean = {m: float(np.mean([r[m] for r in rows])) for m in METRIC_NAMES}
    if not all(np.isfinite(list(mean.values()))):
        return dict(FAILED), "failed: non-finite metric"
    if mean["behavior_cc_h1"] < MIN_CC or mean["neural_cc_h1"] < MIN_CC:
        return dict(FAILED), (f"failed: 1-step CC below {MIN_CC} (behavior "
                              f"{mean['behavior_cc_h1']:.3f}, neural {mean['neural_cc_h1']:.3f})")
    return mean, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", default=str(ROOT / "checkpoints" / "braid_synthetic"))
    ap.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    args = ap.parse_args()

    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()
    root = Path(args.pred_root)
    method_dirs = [p for p in sorted(root.iterdir()) if p.is_dir()
                   and not p.name.startswith((".", "_"))] if root.is_dir() else []
    experiments = {}
    for sim, exp in EXPERIMENTS.items():
        systems = public_systems(sim)
        results, status = {}, {}
        for mdir in method_dirs:
            results[mdir.name], status[mdir.name] = evaluate_method(mdir, sim, systems)
            print(f"[evaluate_train] {exp} {mdir.name}: {status[mdir.name]}", flush=True)
        experiments[exp] = {
            "_metadata": {"slice": SLICE, "n_systems": len(systems),
                          "systems": [s["name"] for s in systems], "status": status},
            "results": results,
        }
    payload = {"slice": SLICE, "experiments": experiments}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(tmp, out_path)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
