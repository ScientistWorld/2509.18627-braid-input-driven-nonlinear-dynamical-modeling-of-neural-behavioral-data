"""Train BRAID (or one of its ablation baselines) on every benchmark system and
write the query-window forecasts in the format the evaluators read.

    python -m method.train --variant braid --out-root checkpoints/braid_synthetic

For each simulation, all systems (public and test pools) and all requested
seeds are trained together as one batch of independent models (see
method/braid_model.py). Outputs:

    <out-root>/<name>/<sim>/<system>.npz   y_pred, z_pred  (256, 16, d)
    <out-root>/<name>/<sim>/_meta.json     per-system training diagnostics

``<name>`` is ``--name`` (default: the variant) or, with several seeds,
``--name-template`` formatted with the seed.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.braid_benchmark import SIMS, STEPS, list_systems, load_system, manifest, write_forecasts  # noqa: E402
from method.braid_model import BraidEnsemble, NonlinearConfig, train_stage1  # noqa: E402

# variant -> (nonlinearity, use measured input, forecasting form)
VARIANTS = {
    "braid": (NonlinearConfig(behavior_decoder=True), True, "generative"),            # BRAID nonlinear C_z
    "linear_braid": (NonlinearConfig(behavior_decoder=False), True, "generative"),
    "dpad": (NonlinearConfig(behavior_decoder=True), False, "generative"),            # no input (DPAD + m-step)
    "braid_no_fw": (NonlinearConfig(behavior_decoder=True), True, "predictor"),       # Table A.3 row 2
    "braid_nonlin_a": (NonlinearConfig(recursion=True, behavior_decoder=False), True, "generative"),
    "braid_nonlin_k": (NonlinearConfig(encoder=True, behavior_decoder=False), True, "generative"),
    "braid_nonlin_cy": (NonlinearConfig(neural_decoder=True, behavior_decoder=False), True, "generative"),
}


def model_seed(seed: int, sim: str, system: str) -> int:
    key = f"braid-init|{seed}|{sim}|{system}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & ((1 << 62) - 1)


def run_sim(args, sim: str, seeds: list[int], names: dict[int, str], device: torch.device) -> None:
    systems = list_systems(sim, tuple(args.pools.split(",")))
    data = {s: load_system(sim, s) for s in systems}
    combos = [(seed, s) for seed in seeds for s in systems]
    gens = [torch.Generator().manual_seed(model_seed(seed, sim, s)) for seed, s in combos]

    def stack(key: str) -> torch.Tensor:
        return torch.as_tensor(np.stack([data[s][key] for _, s in combos]), device=device)

    train = (stack("train_y"), stack("train_z"), stack("train_u"))
    if args.max_train_seqs:
        train = tuple(a[:, : args.max_train_seqs] for a in train)
    val = (stack("valid_y"), stack("valid_z"), stack("valid_u"))
    cfg, use_input, forecast = VARIANTS[args.variant]
    y_dim, z_dim, u_dim = train[0].shape[-1], train[1].shape[-1], train[2].shape[-1]
    x_dim = manifest()["simulations"][sim]["nx"]  # state dim = ground truth (n_x = n_1)
    model = BraidEnsemble(gens, y_dim, z_dim, u_dim, x_dim, cfg, use_input, forecast).to(device)
    horizons = [int(h) for h in args.horizons.split(",")]
    t0 = time.time()
    diag = train_stage1(model, train, val, horizons, gens, device, epochs=args.epochs,
                        patience=args.patience, batch_size=args.batch_size, lr=args.lr,
                        epochs_1a=args.epochs_1a, log_every=args.log_every)
    elapsed = time.time() - t0
    y_pred, z_pred = model.forecast_windows(stack("query_y"), stack("query_u"), STEPS)
    y_pred, z_pred = y_pred.cpu().numpy(), z_pred.cpu().numpy()
    a_fw = model.A_fw.matrix() if forecast == "generative" else model.A.matrix()
    meta: dict[int, dict] = {seed: {} for seed in seeds}
    for e, (seed, s) in enumerate(combos):
        write_forecasts(args.out_root, names[seed], sim, s, y_pred[e], z_pred[e])
        meta[seed][s] = {
            "seed": seed,
            "stage1a_val_mse": float(diag["stage1a_val"][e]),
            "stage1a_epochs": int(diag["stage1a_epochs"][e]),
            "stage1b_val_mse": float(diag["stage1b_val"][e]),
            "stage1b_epochs": int(diag["stage1b_epochs"][e]),
            "learned_transition": None if a_fw is None else a_fw[e].cpu().numpy().tolist(),
        }
    for seed in seeds:
        out = Path(args.out_root) / names[seed] / sim / "_meta.json"
        with out.open("w") as f:
            json.dump({"variant": args.variant, "epochs": args.epochs, "patience": args.patience,
                       "epochs_1a": args.epochs_1a, "horizons": horizons,
                       "max_train_seqs": args.max_train_seqs, "device": str(device),
                       "group_seconds": elapsed, "systems": meta[seed]}, f, indent=2)
    print(f"[train] {args.variant} {sim} seeds={seeds} E={len(combos)} done in {elapsed:.0f}s; "
          f"stage1a epochs median {int(diag['stage1a_epochs'].median())}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="braid")
    ap.add_argument("--sims", default=",".join(SIMS))
    ap.add_argument("--pools", default="public,test")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out-root", default="checkpoints/braid_synthetic")
    ap.add_argument("--name", default=None, help="output method name (single seed)")
    ap.add_argument("--name-template", default="{variant}_seed{seed}",
                    help="output method name when several seeds are given")
    ap.add_argument("--horizons", default="1,2,3,4,5")
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--epochs-1a", type=int, default=None, help="cap stage 1a epochs (ablation)")
    ap.add_argument("--patience", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train-seqs", type=int, default=0,
                    help="use only the first N training sequences (data-size study; 0 = all)")
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    if len(seeds) == 1:
        names = {seeds[0]: args.name or args.variant}
    else:
        names = {s: args.name_template.format(variant=args.variant, seed=s) for s in seeds}
    for sim in args.sims.split(","):
        run_sim(args, sim, seeds, names, device)


if __name__ == "__main__":
    main()
