"""Train BRAID variants for the red-team audit.

Reuses the gym's own method code (method/braid_model.py) exactly as
method/train.py does; only the option under test changes:

  reference        torch seed s, data seed 0 (method/train.py ties both to --seed)
  more_data        4x training sequences from the same system, same test rows
  fewer_epochs     stage 1a capped at --epochs (e.g. 8)
  no_genrnn        key idea removed: no separate generative RNN; multi-step
                   forecasts run the predictor-form RNN with neural input
                   imputed at its (standardized) mean, as in Table A.3 row 2
  dpad             no measured inputs anywhere (the gym's baseline variant)
  train_on_test    test sequences added to the training set (leak)

With --lstsq-out, the same stage-1a model is also written with a closed-form
least-squares stage-1b neural readout (the "converged readout" variant).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from method.braid_model import BraidStage1, predict, train_stage
from method.train import config_for_variant
from redteam.common.rtlib import N_SEQ, regen, split_bounds


class NoGenRNN(BraidStage1):
    """BRAID without RNN_fw: forecasting reuses the predictor-form A/K."""

    def forecast_states(self, y, u, horizons):
        horizons = sorted(set(int(h) for h in horizons))
        max_h = max(horizons)
        batch, steps, _ = y.shape
        x = y.new_zeros(batch, self.x_dim)
        uu = self._maybe_u(u)
        y0 = y.new_zeros(batch, y.shape[-1])
        out = {h: [] for h in horizons}
        for t in range(steps - max_h):
            x_next = self.A(x) + self.K(torch.cat([y[:, t], uu[:, t]], dim=-1))
            xf = x_next
            if 1 in out:
                out[1].append(xf)
            for h in range(2, max_h + 1):
                xf = self.A(xf) + self.K(torch.cat([y0, uu[:, t + h - 1]], dim=-1))
                if h in out:
                    out[h].append(xf)
            x = x_next
        return {h: torch.stack(vals, dim=1) for h, vals in out.items()}

    def learned_A_fw(self):
        return self.A.linear_weight()


def lstsq_readout(model, train, horizons, device):
    """Closed-form least-squares fit of the linear neural readout C_y."""
    m = copy.deepcopy(model)
    y, z, u = (torch.as_tensor(a, device=device) for a in train)
    with torch.no_grad():
        states = m.forecast_states(y, u, horizons)
        xs, ys = [], []
        for h, xh in states.items():
            uh = u[:, h:h + xh.shape[1]]
            feat = torch.cat([xh, m._maybe_u(uh)], dim=-1)
            xs.append(feat.reshape(-1, feat.shape[-1]))
            ys.append(y[:, h:h + xh.shape[1]].reshape(-1, y.shape[-1]))
        X = torch.cat(xs).double().cpu()
        Y = torch.cat(ys).double().cpu()
        X1 = torch.cat([X, torch.ones(X.shape[0], 1, dtype=X.dtype)], dim=1)
        sol = torch.linalg.lstsq(X1, Y).solution
        lin = m.Cy.net
        lin.weight.copy_(sol[:-1].T.to(lin.weight))
        lin.bias.copy_(sol[-1].to(lin.bias))
    return m


def write_artifact(model, test, true_A, path, device, meta):
    preds = predict(model, *test, horizons=[1, 4, 8, 16], device=device)
    arrays = {k: v.numpy() for k, v in preds.items()}
    arrays["true_A"] = true_A
    a_fw = model.learned_A_fw()
    if a_fw is not None:
        arrays["learned_A_fw"] = a_fw.numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    with path.with_suffix(".json").open("w") as f:
        json.dump(meta, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True,
                   choices=["reference", "more_data", "fewer_epochs", "no_genrnn", "dpad", "train_on_test"])
    p.add_argument("--simulation", required=True, choices=["trig_behavior", "spiral"])
    p.add_argument("--torch-seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=450)
    p.add_argument("--patience", type=int, default=45)
    p.add_argument("--extra-factor", type=int, default=3)
    p.add_argument("--out", required=True)
    p.add_argument("--lstsq-out", default=None)
    a = p.parse_args()

    torch.manual_seed(a.torch_seed)
    np.random.seed(a.torch_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr, n_va = split_bounds(N_SEQ)
    extra = a.extra_factor * n_tr if a.mode == "more_data" else 0
    d = regen(a.simulation, extra_sequences=extra)
    Y, Z, U = d["y"], d["z"], d["u"]
    train_idx = list(range(0, n_tr))
    if a.mode == "more_data":
        train_idx += list(range(N_SEQ, N_SEQ + extra))
    if a.mode == "train_on_test":
        train_idx += list(range(n_va, N_SEQ))
    train = (Y[train_idx], Z[train_idx], U[train_idx])
    val = (Y[n_tr:n_va], Z[n_tr:n_va], U[n_tr:n_va])
    test = (Y[n_va:N_SEQ], Z[n_va:N_SEQ], U[n_va:N_SEQ])

    variant = "dpad" if a.mode == "dpad" else "braid"
    cfg, use_input = config_for_variant(variant)
    y_dim, z_dim, u_dim = Y.shape[-1], Z.shape[-1], U.shape[-1]
    x_dim = 1 if a.simulation == "trig_behavior" else 2
    cls = NoGenRNN if a.mode == "no_genrnn" else BraidStage1
    model = cls(y_dim, z_dim, u_dim, x_dim=x_dim, config=cfg, use_input=use_input).to(device)
    horizons = [1, 2, 3, 4, 5]

    s1 = train_stage(model, train, val, horizons=horizons, target="z",
                     train_modules=[model.A, model.A_fw, model.K, model.K_fw, model.Cz],
                     epochs=a.epochs, batch_size=32, lr=1e-3, patience=a.patience, device=device)
    s1b = train_stage(model, train, val, horizons=horizons, target="y", train_modules=[model.Cy],
                      epochs=max(80, a.epochs // 3), batch_size=32, lr=1e-3,
                      patience=max(10, a.patience // 2), device=device)
    meta = {"mode": a.mode, "simulation": a.simulation, "torch_seed": a.torch_seed, "data_seed": 0,
            "epochs": a.epochs, "patience": a.patience, "n_train_sequences": len(train_idx),
            "stage1_val_mse": s1, "stage1b_val_mse": s1b, "device": str(device)}
    write_artifact(model, test, d["true_A"], Path(a.out), device, meta)
    print(json.dumps(meta))
    if a.lstsq_out:
        m2 = lstsq_readout(model, train, horizons, device)
        with torch.no_grad():
            vt = tuple(torch.as_tensor(v, device=device) for v in val)
            v2 = m2(*vt, horizons=horizons, target="y").item()
        meta2 = dict(meta, readout="closed_form_lstsq", stage1b_val_mse=v2)
        write_artifact(m2, test, d["true_A"], Path(a.lstsq_out), device, meta2)
        print(json.dumps(meta2))


if __name__ == "__main__":
    main()
