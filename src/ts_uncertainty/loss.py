"""Training losses. Each loss is an `nn.Module` with `forward(pred, target) -> scalar` that
averages over all elements and ignores NaN targets; `LossTypes` lists them so the trainer can
switch losses by name."""

from enum import Enum

import torch
from torch import nn


def _split_nan(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (target with NaN set to 0, valid mask). Fill before computing the loss, so no
    NaN enters the graph — masking afterwards alone still gives NaN gradients."""
    valid = ~torch.isnan(target)
    return target.nan_to_num(0.0), valid


def _masked_mean(loss: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of loss over the entries where valid (broadcast to loss) is True; 0 if none are."""
    valid = valid.expand_as(loss)
    return torch.where(valid, loss, 0.0).sum() / valid.sum().clamp_min(1)


class QuantileLoss(nn.Module):
    """Mean pinball loss.

    pred has the quantile axis at `quantile_dim` (default -2, i.e. (..., Q, H) as TiRex-2 outputs);
    target has the same shape without that axis. Use `quantile_dim=-1` for (..., Q)-last layouts.
    """

    def __init__(self, quantiles, quantile_dim: int = -2):
        super().__init__()
        q = torch.as_tensor(quantiles, dtype=torch.float32).flatten()  # (Q,)
        if q.numel() == 0:
            raise ValueError("quantiles must not be empty")
        if ((q <= 0) | (q >= 1)).any():
            raise ValueError(f"quantiles must lie in (0, 1), got {q.tolist()}")
        self.register_buffer("q", q, persistent=False)
        self.quantile_dim = quantile_dim

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape[self.quantile_dim] != self.q.numel():
            raise ValueError(
                f"pred has {pred.shape[self.quantile_dim]} quantiles on dim {self.quantile_dim}, "
                f"expected {self.q.numel()}"
            )
        pred = pred.movedim(self.quantile_dim, -1)  # (..., Q)
        target, valid = _split_nan(target.unsqueeze(-1))  # (..., 1)
        err = target - pred  # (..., Q)
        q = self.q.to(pred)
        return _masked_mean(torch.maximum(q * err, (q - 1) * err), valid)


class MSELoss(nn.Module):
    """Mean squared error. pred and target have the same shape."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target, valid = _split_nan(target)
        return _masked_mean((pred - target) ** 2, valid)


class L1Loss(nn.Module):
    """Mean absolute error. pred and target have the same shape."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target, valid = _split_nan(target)
        return _masked_mean((pred - target).abs(), valid)


class RMSLELoss(nn.Module):
    """Root mean squared log error, for non-negative values. pred and target have the same shape."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target, valid = _split_nan(target)
        return torch.sqrt(_masked_mean((torch.log1p(pred) - torch.log1p(target)) ** 2, valid))


class LossTypes(Enum):
    """Losses available for training; build one with e.g. `LossTypes.QUANTILE.value(quantiles)`."""

    QUANTILE = QuantileLoss
    RMSLE = RMSLELoss
    MSE = MSELoss
    L1 = L1Loss
