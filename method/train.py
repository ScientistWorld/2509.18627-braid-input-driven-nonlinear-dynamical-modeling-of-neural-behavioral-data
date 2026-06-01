from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.synthetic_braid import make_dataset
from method.braid_model import (
    BraidStage1,
    BraidTwoStage,
    NonlinearConfig,
    predict,
    predict_two_stage,
    train_stage,
)


def split_arrays(dataset, train_frac=0.70, val_frac=0.15):
    n = dataset.y.shape[0]
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = (dataset.y[:n_train], dataset.z[:n_train], dataset.u[:n_train])
    val = (dataset.y[n_train : n_train + n_val], dataset.z[n_train : n_train + n_val], dataset.u[n_train : n_train + n_val])
    test = (dataset.y[n_train + n_val :], dataset.z[n_train + n_val :], dataset.u[n_train + n_val :])
    return train, val, test


def config_for_variant(variant: str) -> tuple[NonlinearConfig, bool]:
    if variant in {"braid", "braid_nonlin_cz"}:
        return NonlinearConfig(behavior_decoder=True), True
    if variant == "braid_nonlin_a":
        return NonlinearConfig(recursion=True), True
    if variant == "braid_nonlin_k":
        return NonlinearConfig(encoder=True), True
    if variant == "braid_nonlin_cy":
        return NonlinearConfig(neural_decoder=True), True
    if variant == "linear_braid":
        return NonlinearConfig(behavior_decoder=False), True
    if variant == "dpad":
        return NonlinearConfig(behavior_decoder=True), False
    if variant == "braid_stage2":
        return NonlinearConfig(behavior_decoder=True), True
    raise ValueError(f"unknown variant {variant}")


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = make_dataset(
        kind=args.simulation,
        seed=args.seed,
        n_sequences=args.n_sequences,
        seq_len=args.seq_len,
        noise_std=args.noise_std,
    )
    train, val, test = split_arrays(dataset)
    y_dim, z_dim, u_dim = dataset.y.shape[-1], dataset.z.shape[-1], dataset.u.shape[-1]
    cfg, use_input = config_for_variant(args.variant)
    stage1_dim = min(args.stage1_dim, args.state_dim)
    model = BraidStage1(y_dim, z_dim, u_dim, x_dim=stage1_dim, config=cfg, use_input=use_input).to(device)
    horizons = [int(h) for h in args.horizons.split(",")]

    stage1_val = train_stage(
        model,
        train,
        val,
        horizons=horizons,
        target="z",
        train_modules=[model.A, model.A_fw, model.K, model.K_fw, model.Cz],
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device=device,
    )
    stage1b_val = train_stage(
        model,
        train,
        val,
        horizons=horizons,
        target="y",
        train_modules=[model.Cy],
        epochs=max(80, args.epochs // 3),
        batch_size=args.batch_size,
        lr=args.lr,
        patience=max(10, args.patience // 2),
        device=device,
    )

    final_model = model
    stage2a_val = None
    stage2b_val = None
    if args.variant == "braid_stage2":
        x2_dim = args.state_dim - stage1_dim
        if x2_dim <= 0:
            raise ValueError("--variant braid_stage2 requires --state-dim greater than --stage1-dim")
        for p in model.parameters():
            p.requires_grad_(False)
        final_model = BraidTwoStage(
            model,
            y_dim,
            z_dim,
            u_dim,
            x2_dim=x2_dim,
            config=cfg,
            use_input=use_input,
        ).to(device)
        stage2a_val = train_stage(
            final_model,
            train,
            val,
            horizons=horizons,
            target="y",
            train_modules=[final_model.A2, final_model.A2_fw, final_model.K2, final_model.K2_fw, final_model.Cy2],
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            device=device,
        )
        stage2b_val = train_stage(
            final_model,
            train,
            val,
            horizons=horizons,
            target="z",
            train_modules=[final_model.Cz2],
            epochs=max(80, args.epochs // 3),
            batch_size=args.batch_size,
            lr=args.lr,
            patience=max(10, args.patience // 2),
            device=device,
        )

    if isinstance(final_model, BraidTwoStage):
        preds = predict_two_stage(final_model, *test, horizons=[1, 4, 8, 16], device=device)
    else:
        preds = predict(final_model, *test, horizons=[1, 4, 8, 16], device=device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.variant}_{args.simulation}.npz"
    arrays = {k: v.numpy() for k, v in preds.items()}
    arrays["true_A"] = dataset.true_A
    a_fw = final_model.learned_A_fw()
    if a_fw is not None:
        arrays["learned_A_fw"] = a_fw.numpy()
    np.savez_compressed(out_path, **arrays)

    meta = {
        "variant": args.variant,
        "simulation": args.simulation,
        "seed": args.seed,
        "horizons_trained": horizons,
        "stage1_val_mse": stage1_val,
        "stage1b_val_mse": stage1b_val,
        "stage2a_val_mse": stage2a_val,
        "stage2b_val_mse": stage2b_val,
        "output": str(out_path),
        "device": str(device),
        "dataset": dataset.config,
        "stage1_dim": stage1_dim,
        "state_dim": args.state_dim,
    }
    with (out_dir / f"{args.variant}_{args.simulation}.json").open("w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=[
            "braid",
            "braid_nonlin_cz",
            "braid_nonlin_a",
            "braid_nonlin_k",
            "braid_nonlin_cy",
            "linear_braid",
            "dpad",
            "braid_stage2",
        ],
        default="braid",
    )
    parser.add_argument("--simulation", choices=["trig_behavior", "trig_input", "spiral"], default="trig_behavior")
    parser.add_argument("--output-dir", default="checkpoints/braid_synthetic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--state-dim", type=int, default=1)
    parser.add_argument("--stage1-dim", type=int, default=1)
    parser.add_argument("--n-sequences", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=160)
    parser.add_argument("--noise-std", type=float, default=0.08)
    parser.add_argument("--horizons", default="1,2,3,4,5")
    parser.add_argument("--epochs", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
