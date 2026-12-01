"""Honest "better" candidate for the hardening check (not part of the gym's method).

BRAID with a joint stage 1: the latent dynamics (A, A_fw, K, K_fw) and both
readouts (C_z, C_y) are learned together by minimizing the sum of the m-step
behavior and neural forecasting losses (eq. 4 with both L_z and L_y), so the
intrinsic transition is also informed by the neural forecasts; then the usual
stage 1b refits C_y on the frozen latent. Everything else (architecture, Adam,
batch 32, up to 2500 epochs, patience 200, 5 initialization attempts kept by
the stage-1a validation loss) is identical to the reference.

Runs ``method.train`` with its stage-1 routine replaced:
    python redteam/hardening/joint.py --variant braid --seeds 0,1,2,3,4 --init-attempts 5 \
        --name braid_joint_neural_loss --out-root checkpoints/hardening
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
import method.train as T  # noqa: E402
from method.braid_model import fit  # noqa: E402


def joint_stage1(model, train, val, horizons, gens, device, epochs=2500, patience=200,
                 batch_size=32, lr=1e-3, epochs_1a=None, log_every=0):
    E = model.E
    rows = torch.arange(E, device=device)[:, None]
    ytr, ztr, utr = train
    yva, zva, uva = val

    def both(y, z, u):
        n = y.shape[2] - max(horizons)
        st = model.states(y, u, horizons, n)
        return (model.loss_from_states(st, y, z, u, "z")
                + model.loss_from_states(st, y, z, u, "y"))

    v1a, n1a = fit(model, [model.A, model.A_fw, model.K, model.K_fw, model.Cz, model.Cy],
                   ytr.shape[1], lambda idx: both(ytr[rows, idx], ztr[rows, idx], utr[rows, idx]),
                   lambda: both(yva, zva, uva), gens, epochs_1a or epochs, batch_size, lr,
                   patience, device, log_every, "-joint")

    n_tr = ytr.shape[2] - max(horizons)
    with torch.no_grad():
        st_tr = model.states(ytr, utr, horizons, n_tr)
        st_va = model.states(yva, uva, horizons, yva.shape[2] - max(horizons))

    def loss_1b(idx):
        st = {m: s[rows, idx] for m, s in st_tr.items()}
        return model.loss_from_states(st, ytr[rows, idx], ztr[rows, idx], utr[rows, idx], "y")

    v1b, n1b = fit(model, [model.Cy], ytr.shape[1], loss_1b,
                   lambda: model.loss_from_states(st_va, yva, zva, uva, "y"), gens, epochs,
                   batch_size, lr, patience, device, log_every, "-1b")
    return {"stage1a_val": v1a, "stage1a_epochs": n1a, "stage1b_val": v1b, "stage1b_epochs": n1b}


if __name__ == "__main__":
    T.train_stage1 = joint_stage1
    T.main()
