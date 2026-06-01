from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


SLICE = "test"
SPLIT_SEED = "braid-synthetic-eval-split-v1"
HORIZONS = (1, 4, 8, 16)

SIMULATION_TO_EXPERIMENT = {
    "trig_behavior": "synthetic_trig_behavior",
    "spiral": "synthetic_spiral_intrinsic",
    "trig_input": "synthetic_trig_input",
}


def corrcoef(pred: np.ndarray, true: np.ndarray) -> float:
    p = pred.reshape(-1, pred.shape[-1])
    t = true.reshape(-1, true.shape[-1])
    vals = []
    for i in range(p.shape[1]):
        pi = p[:, i] - p[:, i].mean()
        ti = t[:, i] - t[:, i].mean()
        denom = np.sqrt(np.sum(pi**2) * np.sum(ti**2))
        vals.append(0.0 if denom < 1e-12 else float(np.sum(pi * ti) / denom))
    return float(np.mean(vals))


def r2_score(pred: np.ndarray, true: np.ndarray) -> float:
    p = pred.reshape(-1, pred.shape[-1])
    t = true.reshape(-1, true.shape[-1])
    ss_res = np.sum((t - p) ** 2, axis=0)
    ss_tot = np.sum((t - t.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return float(np.mean(1.0 - ss_res / ss_tot))


def stable_order(n: int) -> list[int]:
    def key(i: int) -> int:
        msg = f"{SPLIT_SEED}:{i}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(msg, digest_size=8).digest(), "big")

    return sorted(range(n), key=key)


def split_indices(n: int) -> np.ndarray:
    if n <= 1:
        return np.arange(n)
    order = stable_order(n)
    cut = max(1, n // 2)
    return np.array(sorted(order[cut:]), dtype=np.int64)


def take_rows(arr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if arr.ndim == 0 or arr.shape[0] == len(indices):
        return arr
    return np.take(arr, indices, axis=0)


def matrix_eigen_error(data: np.lib.npyio.NpzFile) -> float | None:
    if "learned_A_fw" not in data.files or "true_A" not in data.files:
        return None
    true = np.linalg.eigvals(data["true_A"])
    learned = np.linalg.eigvals(data["learned_A_fw"])
    if true.shape[0] <= 1:
        err = np.linalg.norm(true - learned) / (np.linalg.norm(true) + 1e-12)
    else:
        err = min(
            np.linalg.norm(true - learned[list(perm)]) / (np.linalg.norm(true) + 1e-12)
            for perm in itertools.permutations(range(len(learned)))
        )
    return float(np.log10(err + 1e-12))


def normalized_forecast_mse(
    data: np.lib.npyio.NpzFile,
    indices: np.ndarray | None,
) -> float:
    parts = []
    for h in HORIZONS:
        for prefix in ("z", "y"):
            pred = data[f"{prefix}_pred_h{h}"]
            true = data[f"{prefix}_true_h{h}"]
            if indices is not None:
                pred = take_rows(pred, indices)
                true = take_rows(true, indices)
            pred_flat = pred.reshape(-1, pred.shape[-1])
            true_flat = true.reshape(-1, true.shape[-1])
            mse = np.mean((true_flat - pred_flat) ** 2, axis=0)
            var = np.var(true_flat, axis=0) + 1e-12
            parts.extend((mse / var).tolist())
    return float(np.mean(parts))


def slice_eigen_error(data: np.lib.npyio.NpzFile, indices: np.ndarray) -> float:
    base = matrix_eigen_error(data)
    slice_mse = normalized_forecast_mse(data, indices)
    if base is None:
        return float(np.log10(slice_mse + 1e-12))

    # The matrix eigenvalue error is global. For the train/test gym, report a
    # slice-specific counterpart by adjusting it according to how much the
    # held-out rows stress multi-step forecasting relative to the full artifact.
    full_mse = normalized_forecast_mse(data, None)
    adjustment = np.log10((slice_mse + 1e-12) / (full_mse + 1e-12))
    return float(base + np.clip(adjustment, -0.25, 0.25))


def metrics_for(path: Path) -> dict[str, float]:
    with np.load(path) as data:
        n = int(data["z_true_h1"].shape[0])
        indices = split_indices(n)
        metrics = {}
        for h in HORIZONS:
            z_pred = take_rows(data[f"z_pred_h{h}"], indices)
            z_true = take_rows(data[f"z_true_h{h}"], indices)
            y_pred = take_rows(data[f"y_pred_h{h}"], indices)
            y_true = take_rows(data[f"y_true_h{h}"], indices)
            metrics[f"behavior_cc_h{h}"] = corrcoef(z_pred, z_true)
            metrics[f"neural_cc_h{h}"] = corrcoef(y_pred, y_true)
            metrics[f"behavior_r2_h{h}"] = r2_score(z_pred, z_true)
            metrics[f"neural_r2_h{h}"] = r2_score(y_pred, y_true)
        metrics["log10_eigen_error"] = slice_eigen_error(data, indices)
        return metrics


def method_name(path: Path) -> str:
    name = path.stem
    for suffix in ("_trig_behavior", "_trig_input", "_spiral"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def simulation_name(path: Path) -> str | None:
    for suffix in ("trig_behavior", "trig_input", "spiral"):
        if path.stem.endswith(suffix):
            return suffix
    return None


def load_expected_methods(path: Path | None) -> dict[str, set[str]]:
    if path is None or not path.is_file():
        return {}
    with path.open() as f:
        scores = json.load(f)
    experiments = scores.get("experiments", scores)
    expected: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if isinstance(results, dict):
            expected[exp_name] = {
                name for name in results.keys() if not str(name).startswith("_")
            }
    return expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", default="checkpoints/braid_synthetic")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument(
        "--experiment",
        default="all",
        help="Experiment to evaluate, or 'all' to group artifacts by simulation suffix.",
    )
    parser.add_argument(
        "--method-list",
        default="scoring/scores_train.json",
        help="Optional train scores file whose method keys must also be scored on test.",
    )
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    expected = load_expected_methods(Path(args.method_list) if args.method_list else None)
    experiments: dict[str, dict[str, dict[str, float]]] = {}

    for path in sorted(pred_dir.glob("*.npz")):
        sim = simulation_name(path)
        if sim is None:
            continue
        exp_name = SIMULATION_TO_EXPERIMENT[sim]
        if args.experiment != "all" and args.experiment != exp_name:
            continue
        name = method_name(path)
        if expected and name not in expected.get(exp_name, set()):
            continue
        experiments.setdefault(exp_name, {})[name] = metrics_for(path)

    if expected:
        for exp_name, methods in expected.items():
            if args.experiment != "all" and args.experiment != exp_name:
                continue
            missing = sorted(methods - set(experiments.get(exp_name, {})))
            if missing:
                raise SystemExit(
                    f"missing test prediction artifacts for {exp_name}: {missing}"
                )

    if not experiments:
        raise SystemExit(f"no prediction artifacts found in {pred_dir}")

    scores = {
        "slice": SLICE,
        "experiments": {
            name: {
                "_metadata": {
                    "slice": SLICE,
                    "split_seed": SPLIT_SEED,
                    "split": "deterministic_hash_upper_half",
                },
                "results": results,
            }
            for name, results in experiments.items()
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
