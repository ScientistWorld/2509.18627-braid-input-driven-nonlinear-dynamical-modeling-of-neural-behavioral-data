"""BRAID (Vahidi, Sani & Shanechi) for the synthetic benchmark.

The model and its stage-1 learning follow Section 3 and Appendix A.1:

    predictor form   x_{k+1|k} = A(x_{k|k-1}) + K(y_k, u_k)                 (eq. 2)
    generative form  x_{k+m|k} = A_fw(x_{k+m-1|k}) + K_fw(u_{k+m-1})        (eq. 3)
    readouts         z_hat = C_z(x, u),  y_hat = C_y(x, u)

    stage 1a  learn A, A_fw, K, K_fw, C_z by minimizing the sum over m of the
              m-step-ahead behavior MSE (eq. 4)
    stage 1b  freeze them and learn C_y by minimizing the m-step neural MSE

Every map is linear or a one-hidden-layer ReLU MLP with 64 units (A.1.4),
trained with Adam (lr 1e-3, batch 32, sequence length 128; Table A.2) for up
to 2500 epochs with early stopping on a validation set.

Implementation note: E independent models (e.g. one per system and seed) are
stored as batched parameter tensors and trained in one loop. Each model has
its own data, initialization, batch order, gradient-norm clipping and early
stopping, and Adam's update is elementwise, so this is the same computation
as training the E models one after another, only faster. Two ablations used
as baselines share the code: ``use_input=False`` (DPAD-style, no measured
input anywhere) and ``forecast="predictor"`` (no separate generative RNN:
multi-step forecasts reuse A and K with the neural input imputed at its mean).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import torch
from torch import nn


@dataclass
class NonlinearConfig:
    recursion: bool = False         # A, A_fw
    encoder: bool = False           # K, K_fw
    neural_decoder: bool = False    # C_y
    behavior_decoder: bool = True   # C_z


def _uniform(gens: list[torch.Generator], shape: tuple[int, ...], bound: float) -> torch.Tensor:
    return torch.stack([(torch.rand(shape, generator=g) * 2.0 - 1.0) * bound for g in gens])


class EMap(nn.Module):
    """E independent linear maps or 1-hidden-layer ReLU MLPs (nn.Linear init)."""

    def __init__(self, gens: list[torch.Generator], in_dim: int, out_dim: int,
                 nonlinear: bool, hidden: int = 64):
        super().__init__()
        self.E, self.in_dim, self.out_dim, self.nonlinear = len(gens), in_dim, out_dim, nonlinear
        dims = [(in_dim, hidden), (hidden, out_dim)] if nonlinear else [(in_dim, out_dim)]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for fan_in, fan_out in dims:
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            self.weights.append(nn.Parameter(_uniform(gens, (fan_out, fan_in), bound)))
            self.biases.append(nn.Parameter(_uniform(gens, (fan_out,), bound)))

    @staticmethod
    def _affine(h: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if w.shape[-1] == 0:
            return b.unsqueeze(1).expand(b.shape[0], h.shape[1], b.shape[1])
        return torch.baddbmm(b.unsqueeze(1), h, w.transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[1:-1]
        h = x.reshape(self.E, math.prod(lead), self.in_dim)
        n = len(self.weights)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = self._affine(h, w, b)
            if i < n - 1:
                h = torch.relu(h)
        return h.reshape(self.E, *lead, self.out_dim)

    def matrix(self) -> torch.Tensor | None:
        return None if self.nonlinear else self.weights[0].detach()


class BraidEnsemble(nn.Module):
    """E independent stage-1 BRAID models (behaviorally relevant section x^(1))."""

    def __init__(self, gens: list[torch.Generator], y_dim: int, z_dim: int, u_dim: int,
                 x_dim: int, config: NonlinearConfig, use_input: bool = True,
                 forecast: str = "generative"):
        super().__init__()
        if forecast not in ("generative", "predictor"):
            raise ValueError(forecast)
        self.E, self.x_dim, self.y_dim = len(gens), x_dim, y_dim
        self.use_input, self.forecast = use_input, forecast
        ui = u_dim if use_input else 0
        self.A = EMap(gens, x_dim, x_dim, config.recursion)
        self.A_fw = EMap(gens, x_dim, x_dim, config.recursion)
        self.K = EMap(gens, y_dim + ui, x_dim, config.encoder)
        self.K_fw = EMap(gens, ui, x_dim, config.encoder)
        self.Cz = EMap(gens, x_dim + ui, z_dim, config.behavior_decoder)
        self.Cy = EMap(gens, x_dim + ui, y_dim, config.neural_decoder)

    def _u(self, u: torch.Tensor) -> torch.Tensor:
        return u if self.use_input else u[..., :0]

    def _gen_step(self, x: torch.Tensor, u_prev: torch.Tensor) -> torch.Tensor:
        """One forecasting step without a new neural observation (eq. 3)."""
        if self.forecast == "generative":
            return self.A_fw(x) + self.K_fw(self._u(u_prev))
        y_mean = x.new_zeros(*x.shape[:-1], self.y_dim)  # data are standardized
        return self.A(x) + self.K(torch.cat([y_mean, self._u(u_prev)], dim=-1))

    def decode_z(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.Cz(torch.cat([x, self._u(u)], dim=-1))

    def decode_y(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.Cy(torch.cat([x, self._u(u)], dim=-1))

    def states(self, y: torch.Tensor, u: torch.Tensor, horizons: Iterable[int],
               n_steps: int) -> dict[int, torch.Tensor]:
        """{m: (E, B, n_steps, x)}; entry t is x_{t+m|t}, the m-step forecast of index t+m."""
        horizons = sorted(set(int(h) for h in horizons))
        E, B = y.shape[0], y.shape[1]
        kin = self.K(torch.cat([y[:, :, :n_steps], self._u(u[:, :, :n_steps])], dim=-1))
        x = y.new_zeros(E, B, self.x_dim)
        xs = []
        for t in range(n_steps):           # predictor-form RNN (eq. 2)
            x = self.A(x) + kin[:, :, t]
            xs.append(x)
        xf = torch.stack(xs, dim=2)        # x_{t+1|t}
        out = {1: xf} if 1 in horizons else {}
        for m in range(2, max(horizons) + 1):   # generative-form RNN (eq. 3)
            xf = self._gen_step(xf, u[:, :, m - 1: m - 1 + n_steps])
            if m in horizons:
                out[m] = xf
        return out

    def loss_from_states(self, st: dict[int, torch.Tensor], y: torch.Tensor, z: torch.Tensor,
                         u: torch.Tensor, target: str) -> torch.Tensor:
        """Per-model mean over horizons of the m-step MSE (eq. 4, alpha = 1). Shape (E,)."""
        losses = []
        for m in sorted(st):
            n = st[m].shape[2]
            um = u[:, :, m: m + n]
            if target == "z":
                err = self.decode_z(st[m], um) - z[:, :, m: m + n]
            elif target == "y":
                err = self.decode_y(st[m], um) - y[:, :, m: m + n]
            else:
                raise ValueError(target)
            losses.append(err.pow(2).mean(dim=(1, 2, 3)))
        return torch.stack(losses).mean(dim=0)

    def loss(self, y, z, u, horizons, target) -> torch.Tensor:
        n = y.shape[2] - max(horizons)
        return self.loss_from_states(self.states(y, u, horizons, n), y, z, u, target)

    @torch.no_grad()
    def forecast_windows(self, y_ctx: torch.Tensor, u_all: torch.Tensor, steps: int):
        """Forecasts after a neural context, given the measured inputs.

        y_ctx (E, N, C, n_y), u_all (E, N, C + steps, n_u). Step h predicts
        index C - 1 + h from y_0..y_{C-1} and the inputs. Returns
        (y_pred, z_pred) of shape (E, N, steps, d).
        """
        C = y_ctx.shape[2]
        kin = self.K(torch.cat([y_ctx, self._u(u_all[:, :, :C])], dim=-1))
        x = y_ctx.new_zeros(y_ctx.shape[0], y_ctx.shape[1], self.x_dim)
        for t in range(C):
            x = self.A(x) + kin[:, :, t]
        ys, zs = [], []
        for h in range(1, steps + 1):
            t = C - 1 + h
            if h > 1:
                x = self._gen_step(x, u_all[:, :, t - 1])
            ys.append(self.decode_y(x, u_all[:, :, t]))
            zs.append(self.decode_z(x, u_all[:, :, t]))
        return torch.stack(ys, dim=2), torch.stack(zs, dim=2)


# ----------------------------------------------------------------- training
def _clip_per_model(params: list[nn.Parameter], E: int, max_norm: float) -> None:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    sq = torch.zeros(E, device=grads[0].device)
    for g in grads:
        sq = sq + g.reshape(E, -1).pow(2).sum(dim=1)
    coef = (max_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coef.view(E, *([1] * (g.dim() - 1))))


def fit(model: BraidEnsemble, modules: list[nn.Module], n_train: int,
        batch_loss: Callable[[torch.Tensor], torch.Tensor], val_loss: Callable[[], torch.Tensor],
        gens: list[torch.Generator], epochs: int, batch_size: int, lr: float, patience: int,
        device: torch.device, log_every: int = 0, tag: str = "") -> tuple[torch.Tensor, torch.Tensor]:
    """Adam with per-model early stopping. ``batch_loss(idx)`` gets (E, B) sequence
    indices and returns per-model losses (E,); ``val_loss()`` returns (E,)."""
    E = model.E
    params = [p for m in modules for p in m.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = torch.full((E,), float("inf"), device=device)
    stale = torch.zeros(E, dtype=torch.long, device=device)
    active = torch.ones(E, dtype=torch.bool, device=device)
    used = torch.zeros(E, dtype=torch.long, device=device)
    for epoch in range(epochs):
        perm = torch.stack([torch.randperm(n_train, generator=g) for g in gens]).to(device)
        model.train()
        for start in range(0, n_train, batch_size):
            loss = batch_loss(perm[:, start: start + batch_size])
            opt.zero_grad(set_to_none=True)
            (loss * active.float()).sum().backward()
            _clip_per_model(params, E, 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = val_loss()
        improved = active & torch.isfinite(vl) & (vl < best_val - 1e-5)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                mask = improved.view(E, *([1] * (v.dim() - 1)))
                best[k] = torch.where(mask, v, best[k])
        best_val = torch.where(improved, vl, best_val)
        stale = torch.where(improved, torch.zeros_like(stale), stale + 1)
        used = used + active.long()
        active = active & (stale < patience)
        if log_every and (epoch % log_every == 0 or not active.any()):
            print(f"[fit{tag}] epoch {epoch} active {int(active.sum())}/{E} "
                  f"best_val mean {float(best_val[torch.isfinite(best_val)].mean()):.4f}", flush=True)
        if not active.any():
            break
    model.load_state_dict(best)
    for p in model.parameters():
        p.requires_grad_(True)
    return best_val.detach().cpu(), used.detach().cpu()


def train_stage1(model: BraidEnsemble, train: tuple, val: tuple, horizons: list[int],
                 gens: list[torch.Generator], device: torch.device, epochs: int = 2500,
                 patience: int = 200, batch_size: int = 32, lr: float = 1e-3,
                 epochs_1a: int | None = None, log_every: int = 0) -> dict:
    """Stage 1a (behavior) then stage 1b (neural readout). Tensors are (E, N, T, d)."""
    E = model.E
    rows = torch.arange(E, device=device)[:, None]
    ytr, ztr, utr = train
    yva, zva, uva = val

    def loss_1a(idx):
        return model.loss(ytr[rows, idx], ztr[rows, idx], utr[rows, idx], horizons, "z")

    def val_1a():
        return model.loss(yva, zva, uva, horizons, "z")

    v1a, n1a = fit(model, [model.A, model.A_fw, model.K, model.K_fw, model.Cz], ytr.shape[1],
                   loss_1a, val_1a, gens, epochs_1a or epochs, batch_size, lr, patience, device,
                   log_every, "-1a")

    # Stage 1b: the latent dynamics are frozen, so the m-step states are fixed;
    # compute them once and fit C_y on them.
    n_tr = ytr.shape[2] - max(horizons)
    with torch.no_grad():
        st_tr = model.states(ytr, utr, horizons, n_tr)
        st_va = model.states(yva, uva, horizons, yva.shape[2] - max(horizons))

    def loss_1b(idx):
        st = {m: s[rows, idx] for m, s in st_tr.items()}
        return model.loss_from_states(st, ytr[rows, idx], ztr[rows, idx], utr[rows, idx], "y")

    def val_1b():
        return model.loss_from_states(st_va, yva, zva, uva, "y")

    v1b, n1b = fit(model, [model.Cy], ytr.shape[1], loss_1b, val_1b, gens, epochs, batch_size,
                   lr, patience, device, log_every, "-1b")
    return {"stage1a_val": v1a, "stage1a_epochs": n1a, "stage1b_val": v1b, "stage1b_epochs": n1b}
