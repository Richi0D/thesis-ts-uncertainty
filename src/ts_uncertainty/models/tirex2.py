"""Trainable TiRex-2: a subclass of ``tirex2.TiRex2`` with a tensor-in / quantiles-out forward.

``TiRex2.forward(batch)`` already scales, patches, embeds, runs the block stack,
un-patches and rescales -- all differentiable. What ``TiRex2.predict`` adds on top
is (a) packing the series into one flat ``(B*V, N)`` batch with group ids and a
target mask, (b) NaN-padding the horizon and the context, (c) the next-patch
slice of the output and (d) the inference-only postprocessor heuristics
(trend differencing ``tta_diff``, horizon band calibration, sign-flip TTA).
:class:`TiRex2Model` reimplements (a)-(c) on tensors so gradients flow; (d) is
not part of the network and is left out of training.

Everything else stays inherited, so a trained model still works with
``predict`` / ``tirex2.api_adapter.ForecastModel`` for evaluation.

Customising:
- size: build a config with :func:`make_config` (or start from :func:`pretrained_config`).
- block class: subclass and set ``block_cls`` (e.g. a ``MultivariateBlock`` subclass
  overriding ``_build_time_mixer`` / ``_build_variate_mixer``).
- other parts (``scaler``, ``tokenizer``, ``input_patch_embedding``,
  ``output_patch_embedding``, ``stack_out_norm``): override the matching ``_build_*``
  hook below.
"""

from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.nn import functional as F

from tirex2.base import CKPT_FILENAME, CONFIG_FILENAME, _resolve_ckpt_dir
from tirex2.model import TiRex2
from tirex2.model.component.residual_block import ResidualBlock
from tirex2.model.component.variate_mixing_block import MultivariateBlock

DEFAULT_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
_TIME_MIXERS = {"mlstm": "bi-mlstm", "slstm": "bi-slstm"}


def make_config(
    embedding_dim: int = 128,
    num_blocks: int = 4,
    num_heads: int = 4,
    patch_size: int = 32,
    context_len: int = 512,
    future_len: int = 128,
    recipe: tuple[str, ...] = ("mlstm", "slstm"),
    ff_expand: float = 4.0,
    h_expand: float = 4.0,
    dropout: float = 0.1,
    quantiles: list[float] | None = None,
    use_arcsinh: bool = True,
    binaryaware: bool = True,
) -> dict[str, Any]:
    """Config dict for :class:`TiRex2Model` in the format of TiRex-2's ``model-config.yaml``.

    ``recipe`` is repeated cyclically over ``num_blocks`` (entries ``"mlstm"`` / ``"slstm"``).
    The defaults give a small model; the released checkpoint is ``embedding_dim=512,
    num_blocks=12, context_len=2048, future_len=320`` (see :func:`pretrained_config`).
    """
    if embedding_dim % num_heads != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads}).")
    if future_len % patch_size != 0:
        raise ValueError(f"future_len ({future_len}) must be a multiple of patch_size ({patch_size}).")
    if num_blocks < 1:
        raise ValueError(f"num_blocks must be >= 1, got {num_blocks}.")
    if not recipe or set(recipe) - set(_TIME_MIXERS):
        raise ValueError(f"recipe entries must be in {set(_TIME_MIXERS)}, got {recipe}.")
    quantiles = list(DEFAULT_QUANTILES if quantiles is None else quantiles)
    if quantiles != sorted(quantiles) or not all(0 < q < 1 for q in quantiles):
        raise ValueError(f"quantiles must be increasing and in (0, 1), got {quantiles}.")

    templates = {}
    for name in set(recipe):
        time_mixer = {"model_type": _TIME_MIXERS[name], "embedding_dim": embedding_dim, "num_heads": num_heads}
        if name == "slstm":
            time_mixer["num_slstm_heads"] = num_heads
        templates[name] = {
            "time_mixer": time_mixer,
            "variate_mixer": {"embedding_dim": embedding_dim, "num_heads": num_heads},
            "dropout": dropout,
            "eps": 1e-7,
        }
    return {
        "num_blocks": num_blocks,
        "embedding_dim": embedding_dim,
        "input_patch_size": patch_size,
        "output_patch_size": patch_size,
        "input_ff_dim": int(embedding_dim * ff_expand),
        "h_expand": h_expand,
        "context_len": context_len,
        "future_len": future_len,
        "dropout": dropout,
        "quantiles": quantiles,
        "act_func": "torch.nn.SiLU",
        "use_qk_norm": True,
        "tokenizer_cfg": {
            "input_patch_size": patch_size,
            "output_patch_size": patch_size,
            "input_patch_stride": patch_size,
        },
        "scaler_cfg": {"use_arcsinh": use_arcsinh, "binaryaware": binaryaware},
        "stack_out_norm_config": {"eps": 1e-7},
        "tta_diff": False,
        "stack_config": {
            "templates": templates,
            "recipe": [recipe[i % len(recipe)] for i in range(num_blocks)],
        },
    }


def pretrained_config(ckpt_path: str | Path = "NX-AI/TiRex-2") -> dict[str, Any]:
    """The ``model-config.yaml`` of a released checkpoint (local dir or HF repo id)."""
    with (_resolve_ckpt_dir(ckpt_path) / CONFIG_FILENAME).open() as f:
        return yaml.safe_load(f)


class TiRex2Model(TiRex2):
    """TiRex-2 with a differentiable ``forward(context, ...) -> (B, Q, H)`` quantile forecast.

    Built from a config dict (``make_config`` / ``pretrained_config``) plus a
    ``device`` (``"cuda"`` selects the flashrnn / mLSTM CUDA kernels, ``"cpu"`` the
    native PyTorch ones). Calling ``forward`` with a dict (as the inherited
    ``predict`` does) runs the original packed-batch forward.
    """

    block_cls: type[nn.Module] = MultivariateBlock

    def __init__(self, config: dict[str, Any], device: str = "cuda") -> None:
        super().__init__(**{**config, "device": device})
        # Swap in the overridable parts; the defaults rebuild exactly what TiRex2 built.
        self.scaler = self._build_scaler(config["scaler_cfg"])
        self.input_patch_embedding = self._build_input_embedding()
        self.output_patch_embedding = self._build_output_embedding()
        self.to(self.device)

    # --- override hooks ---------------------------------------------------------

    def _build_scaler(self, scaler_cfg: dict):
        return type(self.scaler)(**scaler_cfg)

    def _build_input_embedding(self) -> nn.Module:
        # (B*V, L, 2P) patch values + is-present mask -> (B*V, L, D)
        return ResidualBlock(
            in_dim=self.input_patch_size * 2,
            h_dim=self.input_ff_dim,
            out_dim=self.embedding_dim,
            act_fn=self.act_func,
            dropout_p=self.dropout,
        )

    def _build_output_embedding(self) -> nn.Module:
        # (B*V, L, D) -> (B*V, L, Q*P)
        return ResidualBlock(
            in_dim=self.embedding_dim,
            h_dim=int(self.embedding_dim * self.h_expand),
            out_dim=self.num_quantiles * self.output_patch_size,
            act_fn=self.act_func,
            dropout_p=self.dropout,
        )

    def _create_stack(self, config, num_blocks: int) -> nn.ModuleList:
        stack = super()._create_stack(config, num_blocks)
        if self.block_cls is MultivariateBlock:
            return stack
        return nn.ModuleList(self.block_cls(block.config) for block in stack)

    # --- loading ----------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls, ckpt_path: str | Path = "NX-AI/TiRex-2", device: str = "cuda", strict: bool = True, **overrides
    ) -> "TiRex2Model":
        """Released config + weights; ``overrides`` replace top-level config keys
        (e.g. ``dropout=0.0``, ``future_len=64``). Use ``strict=False`` if overrides or
        a custom ``block_cls`` change parameter shapes / names."""
        ckpt_dir = _resolve_ckpt_dir(ckpt_path)
        config = {**pretrained_config(ckpt_dir), **overrides}
        model = cls(config, device=device)
        checkpoint = torch.load(ckpt_dir / CKPT_FILENAME, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
        if missing or unexpected:
            print(f"from_pretrained: {len(missing)} missing, {len(unexpected)} unexpected keys")
        return model

    # --- forward ----------------------------------------------------------------

    def forward(
        self,
        context: torch.Tensor | dict[str, Any],
        past_covariates: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        prediction_length: int | None = None,
        pad_context: bool = True,
        return_all: bool = False,
    ):
        """Quantile forecast of univariate targets, with optional covariates.

        context:            (B, T)       target history (NaN = missing)
        past_covariates:    (B, Cp, T)   known only up to the forecast start
        future_covariates:  (B, Cf, >=T+H) known over context + horizon
        prediction_length:  H <= future_len (default future_len)
        pad_context:        left-pad to ``context_len`` with NaN like ``predict`` does
        return_all:         also return the next-patch predictions over the whole
                            padded input, (B, Q, N - P), aligned with ``inputs[..., P:]``

        Returns quantiles (B, Q, H) in the units of ``context``
        (plus ``(all_quantiles, inputs)`` with inputs (B, N) if ``return_all``).
        """
        if isinstance(context, dict):  # packed batch from the inherited predict()
            return super().forward(context)

        B, T = context.shape
        H = self.future_len if prediction_length is None else prediction_length
        if not 1 <= H <= self.future_len:
            raise ValueError(f"prediction_length must be in [1, {self.future_len}], got {H}.")

        # Rows per sample: target, past covariates, future covariates -> (B, V, T + future_len)
        x = context.unsqueeze(1)  # (B, 1, T)
        if past_covariates is not None:
            x = torch.cat([x, past_covariates.to(x)], dim=1)  # (B, 1 + Cp, T)
        x = F.pad(x, (0, self.future_len), value=torch.nan)  # (B, 1 + Cp, T + F)
        if future_covariates is not None:
            fc = future_covariates[..., : T + H].to(x)  # (B, Cf, T + H)
            fc = F.pad(fc, (0, self.future_len - H), value=torch.nan)  # (B, Cf, T + F)
            x = torch.cat([x, fc], dim=1)
        V = x.shape[1]

        max_len = self.context_len + self.future_len
        if x.shape[-1] < max_len and pad_context:
            x = F.pad(x, (max_len - x.shape[-1], 0), value=torch.nan)
        elif x.shape[-1] > max_len:
            x = x[..., -max_len:]
        N = x.shape[-1]

        # One attention group per sample, target row first.
        group_vector = torch.arange(1, B + 1, device=x.device, dtype=torch.float32).repeat_interleave(V)  # (B*V,)
        target_mask = torch.zeros(B, V, dtype=torch.bool, device=x.device)
        target_mask[:, 0] = True
        batch = {"x": x.reshape(B * V, N), "group_vector": group_vector, "target_mask": target_mask.reshape(-1)}

        pred = super().forward(batch)  # (B*V, Q, N)
        pred = pred.unflatten(0, (B, V))[:, 0]  # (B, Q, N) target rows
        pred = pred[..., : -self.output_patch_size]  # (B, Q, N - P): token i predicts patch i + 1
        out = pred[..., -self.future_len :][..., :H]  # (B, Q, H)
        if return_all:
            return out, pred, x[:, 0]
        return out


def quantile_loss(pred: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    """Mean pinball loss. pred (B, Q, H), target (B, H), quantiles (Q,); NaN targets are ignored."""
    q = quantiles.to(pred).view(1, -1, 1)  # (1, Q, 1)
    err = target.unsqueeze(1) - pred  # (B, Q, H)
    loss = torch.maximum(q * err, (q - 1) * err)
    valid = ~torch.isnan(loss)
    return loss.nan_to_num(0.0).sum() / valid.sum().clamp_min(1)
