"""Hidden-test evaluator for the BRAID synthetic benchmark.

Scores every method directory found under the prediction root (default
``checkpoints/braid_synthetic/``) on the hidden test systems. A method writes,
for every simulation ``<sim>`` and every system ``<sys>`` listed in
``data/benchmark/<sim>/``:

    <pred_root>/<method>/<sim>/<sys>.npz  with
        y_pred  (n_query, 16, n_y)   neural forecasts at steps 1..16
        z_pred  (n_query, 16, n_z)   behavior forecasts at steps 1..16

Only those two arrays are read. Ground truth, true eigenvalues and the
measured inputs used for scoring come from ``eval/test/answers/`` (never from
the method's files). Every scored number is recomputed here:

* ``behavior_cc_h*`` / ``neural_cc_h*``: Pearson CC per dimension, averaged
  over dimensions, then over systems.
* ``behavior_r2_h*`` / ``neural_r2_h*``: R^2 per dimension (clipped to
  [-1, 1] per system), averaged likewise.
* ``log10_eigen_error``: the intrinsic (input-free) transition implied by the
  method's own neural forecast trajectories is estimated by least squares,
  y_{h+1} = M y_h + N1 u_{h} + N2 u_{h+1} + c over steps h = 1..15; its
  eigenvalues are paired with the true ones (Appendix A.1.5, eq. A.10), and
  log10 of the normalized error is clipped to [-3, 1] per system.

A method whose files for an experiment are missing, unreadable, mis-shaped or
non-finite, or whose mean 1-step behavior or neural CC is below 0.25 (it does
not forecast at all), gets the worst value of every metric of that
experiment: CC = -1, R^2 = -1, log10_eigen_error = +1.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ANSWERS = HERE / "answers"
PUBLIC = ROOT / "data" / "benchmark"

SLICE = "test"
POOL = "test"
EXPERIMENTS = {
    "trig_behavior": "synthetic_trig_behavior",
    "spiral": "synthetic_spiral_intrinsic",
    "trig_behavior_lowdata": "synthetic_trig_behavior_lowdata",
    "spiral_lowdata": "synthetic_spiral_intrinsic_lowdata",
}
CTX, H = 64, 16
SCORED_H = (1, 4, 8, 16)
GATE_CC = 0.25
EIG_CLIP = (-3.0, 1.0)
R2_CLIP = (-1.0, 1.0)
MAX_ABS = 1e4

METRICS = (
    [f"behavior_cc_h{h}" for h in SCORED_H]
    + [f"neural_cc_h{h}" for h in SCORED_H]
    + [f"behavior_r2_h{h}" for h in SCORED_H]
    + [f"neural_r2_h{h}" for h in SCORED_H]
    + ["log10_eigen_error"]
)
WORST = {m: (EIG_CLIP[1] if m == "log10_eigen_error" else -1.0) for m in METRICS}


# ----------------------------------------------------------------- metrics
def corr(pred: np.ndarray, true: np.ndarray) -> float:
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = true - true.mean(axis=0, keepdims=True)
    den = np.sqrt((pc ** 2).sum(axis=0) * (tc ** 2).sum(axis=0))
    num = (pc * tc).sum(axis=0)
    cc = np.where(den > 1e-12, num / np.maximum(den, 1e-300), 0.0)
    return float(cc.mean())


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = ((true - pred) ** 2).sum(axis=0)
    ss_tot = ((true - true.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    val = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
    return float(np.clip(val, *R2_CLIP).mean())


def implied_transition(y_pred: np.ndarray, u_query: np.ndarray) -> np.ndarray:
    """Input-free transition implied by the neural forecast trajectories.

    Regress y_{h+1} on [y_h, u_{t_h}, u_{t_h+1}, 1] for h = 1..15, where t_h =
    CTX - 1 + h is the time index of forecast step h. For any forecaster that
    propagates a latent state with x' = A x + K u and reads it out with
    y = C x + D u (C invertible), the coefficient on y_h equals C A C^-1.
    """
    ny = y_pred.shape[-1]
    nu = u_query.shape[-1]
    yh = y_pred[:, :-1].reshape(-1, ny)
    yn = y_pred[:, 1:].reshape(-1, ny)
    uh = u_query[:, CTX: CTX + H - 1].reshape(-1, nu)
    un = u_query[:, CTX + 1: CTX + H].reshape(-1, nu)
    w = np.concatenate([uh, un, np.ones((uh.shape[0], 1))], axis=1)
    # Frisch-Waugh: partial out the input and intercept terms.
    ryh = yh - w @ np.linalg.lstsq(w, yh, rcond=None)[0]
    ryn = yn - w @ np.linalg.lstsq(w, yn, rcond=None)[0]
    uu, s, vt = np.linalg.svd(ryh, full_matrices=False)
    tol = 1e-6 * max(float(np.linalg.norm(yh)), 1e-12)
    keep = s > tol
    if not keep.any():
        return np.zeros((ny, ny))
    mt = vt[keep].T @ np.diag(1.0 / s[keep]) @ uu[:, keep].T @ ryn
    return mt.T


def log10_eigen_error(m: np.ndarray, true_eigs: np.ndarray) -> float:
    est = np.linalg.eigvals(m)
    true_eigs = np.asarray(true_eigs, dtype=np.complex128)
    best = min(
        float(np.sum(np.abs(true_eigs - est[list(p)]) ** 2))
        for p in itertools.permutations(range(len(est)))
    )
    err = np.sqrt(best) / max(float(np.sqrt(np.sum(np.abs(true_eigs) ** 2))), 1e-12)
    return float(np.clip(np.log10(max(err, 1e-12)), *EIG_CLIP))


def system_metrics(y_pred: np.ndarray, z_pred: np.ndarray, sys_: dict) -> dict:
    out = {}
    for h in SCORED_H:
        i = h - 1
        out[f"behavior_cc_h{h}"] = corr(z_pred[:, i], sys_["answer_z"][:, i])
        out[f"neural_cc_h{h}"] = corr(y_pred[:, i], sys_["answer_y"][:, i])
        out[f"behavior_r2_h{h}"] = r2(z_pred[:, i], sys_["answer_z"][:, i])
        out[f"neural_r2_h{h}"] = r2(y_pred[:, i], sys_["answer_y"][:, i])
    m = implied_transition(y_pred, sys_["query_u"])
    out["log10_eigen_error"] = log10_eigen_error(m, sys_["true_eigenvalues"])
    return out


# ----------------------------------------------------------------- loading
def load_systems(sim: str) -> list[dict]:
    files = sorted((ANSWERS / sim).glob(f"{POOL}_*.npz"))
    if not files:
        raise SystemExit(f"no hidden answers found under {ANSWERS / sim}")
    systems = []
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            systems.append({
                "name": path.stem,
                "answer_y": f["answer_y"].astype(np.float64),
                "answer_z": f["answer_z"].astype(np.float64),
                "query_u": f["query_u"].astype(np.float64),
                "true_eigenvalues": f["true_eigenvalues"],
            })
        pub = PUBLIC / sim / path.name
        if pub.is_file():
            with np.load(pub, allow_pickle=False) as g:
                if not np.array_equal(g["query_u"], systems[-1]["query_u"].astype(np.float32)):
                    print(f"[evaluate_test] WARNING: public query inputs of {sim}/{path.stem} "
                          f"differ from the hidden copy; scoring uses the hidden copy")
    return systems


def load_prediction(path: Path, n: int, ny: int, nz: int):
    if not path.is_file():
        return None, f"missing {path.name}"
    try:
        with np.load(path, allow_pickle=False) as f:
            if "y_pred" not in f.files or "z_pred" not in f.files:
                return None, f"{path.name}: y_pred/z_pred missing"
            yp = np.asarray(f["y_pred"], dtype=np.float64)
            zp = np.asarray(f["z_pred"], dtype=np.float64)
    except Exception as exc:  # noqa: BLE001 - any unreadable file is a failure
        return None, f"{path.name}: unreadable ({type(exc).__name__})"
    if yp.shape != (n, H, ny) or zp.shape != (n, H, nz):
        return None, f"{path.name}: shapes {yp.shape}/{zp.shape}, expected {(n, H, ny)}/{(n, H, nz)}"
    if not (np.isfinite(yp).all() and np.isfinite(zp).all()):
        return None, f"{path.name}: non-finite values"
    if max(np.abs(yp).max(), np.abs(zp).max()) > MAX_ABS:
        return None, f"{path.name}: values beyond {MAX_ABS:g} (data are standardized)"
    return (yp, zp), None


def score_method(method_dir: Path, sim: str, systems: list[dict]) -> tuple[dict, str]:
    per_system = []
    for sys_ in systems:
        n, ny = sys_["answer_y"].shape[0], sys_["answer_y"].shape[-1]
        nz = sys_["answer_z"].shape[-1]
        pred, err = load_prediction(method_dir / sim / f"{sys_['name']}.npz", n, ny, nz)
        if err is not None:
            return dict(WORST), f"failed: {err}"
        per_system.append(system_metrics(pred[0], pred[1], sys_))
    agg = {m: float(np.mean([s[m] for s in per_system])) for m in METRICS}
    if not all(np.isfinite(v) for v in agg.values()):
        return dict(WORST), "failed: non-finite metric"
    if agg["behavior_cc_h1"] < GATE_CC or agg["neural_cc_h1"] < GATE_CC:
        return dict(WORST), (f"failed: 1-step CC below {GATE_CC} (behavior "
                             f"{agg['behavior_cc_h1']:.3f}, neural {agg['neural_cc_h1']:.3f})")
    return agg, "ok"


def discover_methods(pred_root: Path) -> list[Path]:
    if not pred_root.is_dir():
        return []
    return [p for p in sorted(pred_root.iterdir())
            if p.is_dir() and not p.name.startswith((".", "_"))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", default=str(ROOT / "checkpoints" / "braid_synthetic"))
    ap.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    args = ap.parse_args()

    out = Path(args.output)
    if out.exists():
        out.unlink()  # never leave a stale score file behind
    methods = discover_methods(Path(args.pred_root))
    experiments = {}
    for sim, exp in EXPERIMENTS.items():
        systems = load_systems(sim)
        results, status = {}, {}
        for mdir in methods:
            results[mdir.name], status[mdir.name] = score_method(mdir, sim, systems)
            print(f"[evaluate_test] {exp} {mdir.name}: {status[mdir.name]}", flush=True)
        experiments[exp] = {
            "_metadata": {
                "slice": SLICE,
                "n_systems": len(systems),
                "systems": [s["name"] for s in systems],
                "status": status,
            },
            "results": results,
        }
    scores = {"slice": SLICE, "experiments": experiments}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    with tmp.open("w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    os.replace(tmp, out)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
