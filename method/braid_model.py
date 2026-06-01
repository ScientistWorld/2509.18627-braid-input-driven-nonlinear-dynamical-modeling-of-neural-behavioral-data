"""Compact BRAID implementation for synthetic reproductions.

This module implements the paper's core computation: a predictor-form RNN
driven by neural observations and measured inputs, a separate generative-form
RNN used for multi-step forecasting with future inputs, and staged behavior-
first training followed by a neural readout fit. It also includes the paper's
second residual section for higher-dimensional BRAID models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class Map(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, nonlinear: bool):
        super().__init__()
        if nonlinear:
            self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, out_dim))
        else:
            self.net = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def linear_weight(self) -> torch.Tensor | None:
        if isinstance(self.net, nn.Linear):
            return self.net.weight.detach().cpu()
        return None


@dataclass
class NonlinearConfig:
    recursion: bool = False
    encoder: bool = False
    neural_decoder: bool = False
    behavior_decoder: bool = True


class BraidStage1(nn.Module):
    def __init__(
        self,
        y_dim: int,
        z_dim: int,
        u_dim: int,
        x_dim: int,
        config: NonlinearConfig,
        use_input: bool = True,
    ):
        super().__init__()
        self.use_input = use_input
        self.u_dim = u_dim if use_input else 0
        self.x_dim = x_dim
        self.A = Map(x_dim, x_dim, config.recursion)
        self.A_fw = Map(x_dim, x_dim, config.recursion)
        self.K = Map(y_dim + self.u_dim, x_dim, config.encoder)
        self.K_fw = Map(self.u_dim, x_dim, config.encoder)
        self.Cz = Map(x_dim + self.u_dim, z_dim, config.behavior_decoder)
        self.Cy = Map(x_dim + self.u_dim, y_dim, config.neural_decoder)

    def _maybe_u(self, u: torch.Tensor) -> torch.Tensor:
        if self.use_input:
            return u
        return u.new_zeros((*u.shape[:-1], 0))

    def predictor_states(self, y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = y.shape
        x = y.new_zeros(batch, self.x_dim)
        states = []
        uu = self._maybe_u(u)
        for t in range(steps - 1):
            x = self.A(x) + self.K(torch.cat([y[:, t], uu[:, t]], dim=-1))
            states.append(x)
        return torch.stack(states, dim=1)

    def forecast_states(self, y: torch.Tensor, u: torch.Tensor, horizons: Iterable[int]) -> Dict[int, torch.Tensor]:
        horizons = sorted(set(int(h) for h in horizons))
        max_h = max(horizons)
        batch, steps, _ = y.shape
        x = y.new_zeros(batch, self.x_dim)
        uu = self._maybe_u(u)
        out = {h: [] for h in horizons}
        for t in range(steps - max_h):
            x_next = self.A(x) + self.K(torch.cat([y[:, t], uu[:, t]], dim=-1))
            xf = x_next
            if 1 in out:
                out[1].append(xf)
            for h in range(2, max_h + 1):
                xf = self.A_fw(xf) + self.K_fw(uu[:, t + h - 1])
                if h in out:
                    out[h].append(xf)
            x = x_next
        return {h: torch.stack(vals, dim=1) for h, vals in out.items()}

    def decode_z(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.Cz(torch.cat([x, self._maybe_u(u)], dim=-1))

    def decode_y(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.Cy(torch.cat([x, self._maybe_u(u)], dim=-1))

    def forward(self, y: torch.Tensor, z: torch.Tensor, u: torch.Tensor, horizons: Iterable[int], target: str) -> torch.Tensor:
        states = self.forecast_states(y, u, horizons)
        losses = []
        for h, xh in states.items():
            uh = u[:, h : h + xh.shape[1]]
            if target == "z":
                pred = self.decode_z(xh, uh)
                truth = z[:, h : h + xh.shape[1]]
            elif target == "y":
                pred = self.decode_y(xh, uh)
                truth = y[:, h : h + xh.shape[1]]
            else:
                raise ValueError(target)
            losses.append(torch.mean((pred - truth) ** 2))
        return torch.stack(losses).mean()

    def learned_A_fw(self) -> torch.Tensor | None:
        return self.A_fw.linear_weight()


class BraidTwoStage(nn.Module):
    """Two-section BRAID with residual neural dynamics.

    The first section is a trained ``BraidStage1`` that captures behaviorally
    relevant dynamics. The second section implements the paper's stage 2:
    a residual predictor/generative RNN whose encoder receives neural data,
    measured input, and the first-section state. Predictions are sums of the
    first-section and residual readouts, matching Appendix A.1.1-A.1.2.
    """

    def __init__(
        self,
        stage1: BraidStage1,
        y_dim: int,
        z_dim: int,
        u_dim: int,
        x2_dim: int,
        config: NonlinearConfig,
        use_input: bool = True,
    ):
        super().__init__()
        if x2_dim <= 0:
            raise ValueError("x2_dim must be positive for BraidTwoStage")
        self.stage1 = stage1
        self.use_input = use_input
        self.u_dim = u_dim if use_input else 0
        self.x2_dim = x2_dim
        self.A2 = Map(x2_dim, x2_dim, config.recursion)
        self.A2_fw = Map(x2_dim, x2_dim, config.recursion)
        self.K2 = Map(y_dim + self.u_dim + stage1.x_dim, x2_dim, config.encoder)
        self.K2_fw = Map(self.u_dim + stage1.x_dim, x2_dim, config.encoder)
        self.Cy2 = Map(x2_dim + self.u_dim, y_dim, config.neural_decoder)
        self.Cz2 = Map(x2_dim + self.u_dim, z_dim, config.behavior_decoder)

    def _maybe_u(self, u: torch.Tensor) -> torch.Tensor:
        if self.use_input:
            return u
        return u.new_zeros((*u.shape[:-1], 0))

    def forecast_states(
        self, y: torch.Tensor, u: torch.Tensor, horizons: Iterable[int]
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        horizons = sorted(set(int(h) for h in horizons))
        max_h = max(horizons)
        batch, steps, _ = y.shape
        uu = self._maybe_u(u)
        x1 = y.new_zeros(batch, self.stage1.x_dim)
        x2 = y.new_zeros(batch, self.x2_dim)
        out = {h: [] for h in horizons}
        for t in range(steps - max_h):
            x1_next = self.stage1.A(x1) + self.stage1.K(torch.cat([y[:, t], uu[:, t]], dim=-1))
            x2_next = self.A2(x2) + self.K2(torch.cat([y[:, t], uu[:, t], x1], dim=-1))

            x1f, x2f = x1_next, x2_next
            if 1 in out:
                out[1].append((x1f, x2f))
            for h in range(2, max_h + 1):
                x1_prev = x1f
                x1f = self.stage1.A_fw(x1f) + self.stage1.K_fw(uu[:, t + h - 1])
                x2f = self.A2_fw(x2f) + self.K2_fw(torch.cat([uu[:, t + h - 1], x1_prev], dim=-1))
                if h in out:
                    out[h].append((x1f, x2f))

            x1, x2 = x1_next, x2_next

        stacked: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for h, vals in out.items():
            x1_vals, x2_vals = zip(*vals)
            stacked[h] = (torch.stack(x1_vals, dim=1), torch.stack(x2_vals, dim=1))
        return stacked

    def decode_z(self, x1: torch.Tensor, x2: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        uu = self._maybe_u(u)
        return self.stage1.decode_z(x1, u) + self.Cz2(torch.cat([x2, uu], dim=-1))

    def decode_y(self, x1: torch.Tensor, x2: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        uu = self._maybe_u(u)
        return self.stage1.decode_y(x1, u) + self.Cy2(torch.cat([x2, uu], dim=-1))

    def forward(self, y: torch.Tensor, z: torch.Tensor, u: torch.Tensor, horizons: Iterable[int], target: str) -> torch.Tensor:
        states = self.forecast_states(y, u, horizons)
        losses = []
        for h, (x1h, x2h) in states.items():
            uh = u[:, h : h + x1h.shape[1]]
            if target == "z":
                pred = self.decode_z(x1h, x2h, uh)
                truth = z[:, h : h + x1h.shape[1]]
            elif target == "y":
                pred = self.decode_y(x1h, x2h, uh)
                truth = y[:, h : h + x1h.shape[1]]
            else:
                raise ValueError(target)
            losses.append(torch.mean((pred - truth) ** 2))
        return torch.stack(losses).mean()

    def learned_A_fw(self) -> torch.Tensor | None:
        return self.stage1.learned_A_fw()


def _loader(y, z, u, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.as_tensor(y), torch.as_tensor(z), torch.as_tensor(u))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_stage(
    model: BraidStage1,
    train: Tuple,
    val: Tuple,
    horizons: Iterable[int],
    target: str,
    train_modules: Iterable[nn.Module],
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    device: torch.device,
) -> float:
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for module in train_modules:
        for p in module.parameters():
            p.requires_grad_(True)
            params.append(p)
    opt = torch.optim.Adam(params, lr=lr)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    stale = 0
    train_loader = _loader(*train, batch_size=batch_size, shuffle=True)
    val_tensors = tuple(torch.as_tensor(a, device=device) for a in val)
    for _epoch in range(epochs):
        model.train()
        for yb, zb, ub in train_loader:
            yb, zb, ub = yb.to(device), zb.to(device), ub.to(device)
            opt.zero_grad(set_to_none=True)
            loss = model(yb, zb, ub, horizons, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = model(*val_tensors, horizons=horizons, target=target).item()
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    for p in model.parameters():
        p.requires_grad_(True)
    return best_val


def predict(model: BraidStage1, y, z, u, horizons: Iterable[int], device: torch.device) -> Dict[str, torch.Tensor]:
    model.eval()
    yt = torch.as_tensor(y, device=device)
    zt = torch.as_tensor(z, device=device)
    ut = torch.as_tensor(u, device=device)
    with torch.no_grad():
        states = model.forecast_states(yt, ut, horizons)
        result = {}
        for h, xh in states.items():
            uh = ut[:, h : h + xh.shape[1]]
            result[f"z_pred_h{h}"] = model.decode_z(xh, uh).cpu()
            result[f"y_pred_h{h}"] = model.decode_y(xh, uh).cpu()
            result[f"z_true_h{h}"] = zt[:, h : h + xh.shape[1]].cpu()
            result[f"y_true_h{h}"] = yt[:, h : h + xh.shape[1]].cpu()
    return result


def predict_two_stage(model: BraidTwoStage, y, z, u, horizons: Iterable[int], device: torch.device) -> Dict[str, torch.Tensor]:
    model.eval()
    yt = torch.as_tensor(y, device=device)
    zt = torch.as_tensor(z, device=device)
    ut = torch.as_tensor(u, device=device)
    with torch.no_grad():
        states = model.forecast_states(yt, ut, horizons)
        result = {}
        for h, (x1h, x2h) in states.items():
            uh = ut[:, h : h + x1h.shape[1]]
            result[f"z_pred_h{h}"] = model.decode_z(x1h, x2h, uh).cpu()
            result[f"y_pred_h{h}"] = model.decode_y(x1h, x2h, uh).cpu()
            result[f"z_true_h{h}"] = zt[:, h : h + x1h.shape[1]].cpu()
            result[f"y_true_h{h}"] = yt[:, h : h + x1h.shape[1]].cpu()
    return result
