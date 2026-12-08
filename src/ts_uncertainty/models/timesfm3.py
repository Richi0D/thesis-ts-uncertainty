"""Trainable TimesFM-3: a subclass of ``timesfm3.TimesFM3Torch`` with a tensor-in / quantiles-out forward.

TimesFM-3 is a decoder-only transformer: the series is cut into input patches of P = 32
steps, each patch is one token, attention over the sequence is causal, and token i predicts
the O = 64 steps after patch i (all Q quantiles). ``TimesFM3Torch.decode`` (``@torch.no_grad``)
wraps the network in:

    (a) left-padding the context to a multiple of P (padding masked) and cutting it to 15,360 steps,
    (b) linear detrending of each variate whose residual std is < ``linear_detrending_threshold``
        x its std (the trend is added back to the forecast),
    (c) appending masked horizon patches ("CPM" patches; the future covariates stay visible there),
    (d) the network: running RevIN stats per patch, residual-block patch embedding (values,
        masks and the next O steps of the future covariates), causal sequence attention +
        variate attention, output head, iterative RevIN refinement over the masked horizon,
    (e) reading the horizon off the last context token and the masked tokens after it, with
        overlapping patch outputs linearly stitched (``use_stitching``).

``TimesFM3Forecaster.predict_batch`` adds numpy pre/post-processing on top (NaN interpolation,
quantile sorting, symmetric averaging, clamping at 0), which is not part of the network.
:class:`TimesFM3Model` reimplements (a)-(e) on tensors so gradients flow, and keeps the
inherited ``decode`` working, so a trained model can still be put into a ``TimesFM3Forecaster``.

Autoregressive forecasting (``forecast(autoregressive=True)`` / ``rollout``): forecast ``step``
steps (default one output patch, O = 64), append them to the context, repeat. With
``step <= 2 * P`` every step is read off the last context token only, i.e. classic next-token
decoding of a decoder-only model; the released model instead fills longer horizons with
masked tokens in a single pass. There is no KV cache: each step reruns the whole sequence
(the appended values also change the running RevIN statistics).

Extra input channels: the patch embedding sees ``2 (P + O)`` values per token (the scaled
values, the next O future-covariate values, and the masks of both). With ``autoreg_mask=True``
a 0/1 channel (P values) marks context values that are the model's own (autoregressive)
predictions, with ``quantile_bounds=True`` two more channels (2 P values) carry a lower / upper
predicted quantile per step (detrended and RevIN-scaled like the values). They are appended to
the embedding input; ``from_pretrained`` warm-starts the new input columns with zeros, so the
loaded model initially forecasts exactly like the released one.

Customising:
- config: load it with :func:`pretrained_config`, edit the dict (the ``TimesFM3Torch.__init__``
  arguments, e.g. ``transformer_config["num_layers"]``), pass it to ``TimesFM3Model(config)`` or
  ``TimesFM3Model.from_pretrained(config=config, strict=False)`` to keep the weights that fit.
- memory: ``gradient_checkpointing=True`` recomputes each transformer layer in the backward pass.
"""

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from timesfm3.torch import cpm_revin_refine, dense, util
from timesfm3.torch.model import TimesFM3Torch

CONFIG_FILENAME = "config.json"
WEIGHTS_FILENAME = "model.safetensors"
MAX_CONTEXT = 15_360  # TimesFM3Forecaster's _MAX_CONTEXT_LENGTH


def _sqrt_zero_grad_at_zero(v: torch.Tensor) -> torch.Tensor:
    """sqrt(v) with the same values, but gradient 0 instead of inf where v <= 0."""
    pos = v > 0
    return torch.where(pos, torch.sqrt(torch.where(pos, v, 1.0)), 0.0)


def _update_running_stats_safe(n, mu, sigma, x, mask):
    """``util.update_running_stats`` (Welford merge of one patch, shapes (b, v) / (b, v, p)) with
    a sqrt whose gradient is finite at variance 0; forward values are identical.

    The library's ``torch.sqrt(var)`` has an infinite gradient at var = 0, which turns into NaN
    (inf * 0) in backward. ``cpm_iterative_revin_refine`` feeds the model's own predicted patches
    through it, and a patch predicted where the running std is 0 (constant start of a series,
    left padding) is constant, so var = 0 exactly: the loss stays finite but every gradient is NaN.
    """
    is_legit = ~mask
    inc_n = is_legit.float().sum(dim=-1)
    inc_sum = torch.where(is_legit, x, 0.0).sum(dim=-1)
    inc_mu = torch.where(inc_n == 0, 0.0, inc_sum / inc_n.clamp_min(1.0))
    x_diff_sq = torch.where(is_legit, (x - inc_mu.unsqueeze(-1)) ** 2, 0.0)
    inc_var = torch.where(inc_n == 0, 0.0, x_diff_sq.sum(dim=-1) / inc_n.clamp_min(1.0))
    inc_sigma = _sqrt_zero_grad_at_zero(inc_var)

    new_n = n + inc_n
    safe_n = new_n.clamp_min(1.0)
    new_mu = torch.where(new_n == 0, 0.0, (n * mu + inc_mu * inc_n) / safe_n)
    new_var = (
        n * sigma * sigma
        + inc_n * inc_sigma * inc_sigma
        + n * (mu - new_mu) * (mu - new_mu)
        + inc_n * (inc_mu - new_mu) * (inc_mu - new_mu)
    ) / safe_n
    new_sigma = _sqrt_zero_grad_at_zero(torch.where(new_n == 0, 0.0, new_var))
    return new_n, new_mu, new_sigma


# Both util.get_running_stats and cpm_revin_refine look the function up on the util module at
# call time, so this fixes the gradients everywhere (incl. the released TimesFM3Forecaster,
# whose forecasts don't change).
util.update_running_stats = _update_running_stats_safe


def _resolve_ckpt_dir(ckpt_path: str | Path) -> Path:
    """Local checkpoint dir, or the HF snapshot dir of a repo id (downloaded if needed)."""
    path = Path(ckpt_path).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(ckpt_path), allow_patterns=[CONFIG_FILENAME, WEIGHTS_FILENAME]))


def pretrained_config(ckpt_path: str | Path = "google/timesfm-3.0-pytorch") -> dict[str, Any]:
    """The ``config.json`` of a released checkpoint (local dir or HF repo id): ``TimesFM3Torch`` kwargs."""
    with (_resolve_ckpt_dir(ckpt_path) / CONFIG_FILENAME).open() as f:
        return json.load(f)


class TimesFM3Model(TimesFM3Torch):
    """TimesFM-3 with a differentiable ``forward(context, ...) -> (B, Vt, Q, H)`` quantile forecast.

    config:                 ``TimesFM3Torch.__init__`` kwargs (e.g. an edited ``pretrained_config()``)
    device:                 torch device of the parameters
    autoreg_mask:           add an input channel marking autoregressive (model-predicted) context values
    quantile_bounds:        add two input channels with a lower / upper quantile per context step
    gradient_checkpointing: recompute the transformer layers in the backward pass (less memory)
    max_context:            contexts are cut to their last max_context steps (rounded up to P)

    Calling ``forward`` with a dict (as the inherited ``decode`` does) runs the patched forward
    of ``TimesFM3Torch``; missing extra channels then default to "observed".
    """

    def __init__(
        self,
        config: dict[str, Any],
        device: str | torch.device = "cuda",
        autoreg_mask: bool = False,
        quantile_bounds: bool = False,
        gradient_checkpointing: bool = False,
        max_context: int = MAX_CONTEXT,
    ) -> None:
        super().__init__(**config)
        if max_context < 1:
            raise ValueError(f"max_context must be >= 1, got {max_context}")
        if not any(math.isclose(q, 0.5) for q in self.quantiles):
            raise ValueError(f"quantiles must contain the median 0.5, got {self.quantiles}")
        self.use_autoreg_mask = autoreg_mask
        self.use_quantile_bounds = quantile_bounds
        self.gradient_checkpointing = gradient_checkpointing
        self.max_context = math.ceil(max_context / self.input_patch_len) * self.input_patch_len
        # Embedding input per token: values (P), future covariates (O), their masks (P + O)
        # [, autoreg (P)] [, lower, upper (2P)]
        self.n_extra_channels = int(autoreg_mask) + 2 * int(quantile_bounds)
        self.pre_transformer_resblock = dense.ResidualBlock(config=self.residual_block_config)
        self.pre_transformer_resblock.set_input_dims(self.embedding_input_dim)
        self.to(device)

    @property
    def embedding_input_dim(self) -> int:
        """Input width of the patch embedding: 2 (P + O) + P * n_extra_channels."""
        P, O = self.input_patch_len, self.output_patch_len
        return 2 * (P + O) + P * self.n_extra_channels

    # --- loading ----------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path = "google/timesfm-3.0-pytorch",
        device: str | torch.device = "cuda",
        config: dict[str, Any] | None = None,
        strict: bool = True,
        **model_kwargs,
    ) -> "TimesFM3Model":
        """Model with the checkpoint's weights; ``config`` defaults to the checkpoint's own.

        ``model_kwargs`` go to ``__init__`` (``autoreg_mask``, ``quantile_bounds``,
        ``gradient_checkpointing``, ``max_context``). The patch embedding of a model with extra
        channels is warm-started: checkpoint weights for the first ``2 (P + O)`` inputs, zeros
        for the new ones. With a changed ``config`` that alters other parameter shapes
        (``num_layers``, ``model_dims``, ...), pass ``strict=False``: every weight whose name and
        shape still match is loaded, the rest stays freshly initialised.
        """
        from safetensors.torch import load_file

        ckpt_dir = _resolve_ckpt_dir(ckpt_path)
        model = cls(config if config is not None else pretrained_config(ckpt_dir), device=device, **model_kwargs)
        state_dict = dict(load_file(str(ckpt_dir / WEIGHTS_FILENAME), device="cpu"))
        own = model.state_dict()

        # Widen the patch-embedding weights (out, 2(P+O)) -> (out, 2(P+O) + P*extra), new columns zero.
        for name in ("hidden_layer.weight", "residual_layer.weight"):
            key = f"pre_transformer_resblock.{name}"
            w = state_dict.get(key)
            if w is not None and key in own and own[key].shape[0] == w.shape[0] and own[key].shape[1] > w.shape[1]:
                wide = torch.zeros(own[key].shape, dtype=w.dtype)
                wide[:, : w.shape[1]] = w
                state_dict[key] = wide

        if strict:
            model.load_state_dict(state_dict, strict=True)
            return model
        matching = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(matching, strict=False)
        print(
            f"from_pretrained: loaded {len(matching)}/{len(own)} tensors, "
            f"{len(state_dict) - len(matching)} checkpoint tensors unused"
        )
        return model

    # --- forward ----------------------------------------------------------------

    def forward(
        self,
        context: torch.Tensor | dict[str, Any],
        past_covariates: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        prediction_length: int | None = None,
        autoreg_mask: torch.Tensor | None = None,
        bounds: torch.Tensor | None = None,
        **packed_kwargs,
    ):
        """Joint quantile forecast of the target variates of each sample, with optional covariates.

        context:            (B, Vt, T)       target history, Vt target variates (NaN = missing, masked)
        past_covariates:    (B, Cp, T)       known only up to the forecast start
        future_covariates:  (B, Cf, >=T+H)   known over context + horizon (NaN = missing)
        prediction_length:  H >= 1 (default: the future part of ``future_covariates``, else O)
        autoreg_mask:       (B, Vt, T) bool  True = context value is a model prediction
                            (needs ``autoreg_mask=True`` at init; default all False)
        bounds:             (B, Vt, 2, T)    lower / upper quantile per context step, in the
                            units of ``context`` (needs ``quantile_bounds=True``); NaN entries
                            and the default fall back to the value itself (zero-width interval)

        The variates of one sample (targets + covariates) attend to each other in the variate
        attention; samples never do. Past covariates are treated like targets (masked in the
        horizon) as in ``decode``. Covariate rows get autoreg = 0 and zero-width bounds.
        Returns raw (unsorted) quantiles (B, Vt, Q, H) in the units of ``context``; without
        future covariates the network forecasts H rounded up to a multiple of O (cut to H), as
        ``TimesFM3Forecaster.predict_batch`` does.

        A dict as ``context`` (``{"values", "masks", "patch_is_target"[, "autoreg", "bounds"]}``,
        as built by ``decode``) runs the patched network forward, ``packed_kwargs`` =
        ``freeze_after``, ``patch_cpm_mask``, ``return_aux_outputs``.
        """
        if isinstance(context, dict):
            return self._forward_packed(context, **packed_kwargs)
        if packed_kwargs:
            raise TypeError(f"unexpected keyword arguments {sorted(packed_kwargs)}")
        if context.ndim != 3:
            raise ValueError(
                f"context must be (B, Vt, T), got shape {tuple(context.shape)}; use context[:, None] for univariate."
            )
        B, Vt, T = context.shape
        if prediction_length is not None:
            H = prediction_length
        elif future_covariates is not None:
            H = future_covariates.shape[-1] - T
        else:
            H = self.output_patch_len
        if H < 1:
            raise ValueError(f"prediction_length must be >= 1, got {H}.")
        if past_covariates is not None and (past_covariates.ndim != 3 or past_covariates.shape[::2] != (B, T)):
            raise ValueError(f"past_covariates must be (B={B}, Cp, T={T}), got {tuple(past_covariates.shape)}.")
        if future_covariates is not None and (
            future_covariates.ndim != 3 or future_covariates.shape[0] != B or future_covariates.shape[-1] < T + H
        ):
            raise ValueError(f"future_covariates must be (B={B}, Cf, >={T + H}), got {tuple(future_covariates.shape)}.")
        if autoreg_mask is not None:
            if not self.use_autoreg_mask:
                raise ValueError("autoreg_mask given, but the model was built with autoreg_mask=False.")
            if autoreg_mask.shape != context.shape:
                raise ValueError(f"autoreg_mask must be {tuple(context.shape)}, got {tuple(autoreg_mask.shape)}.")
        if bounds is not None:
            if not self.use_quantile_bounds:
                raise ValueError("bounds given, but the model was built with quantile_bounds=False.")
            if bounds.shape != (B, Vt, 2, T):
                raise ValueError(f"bounds must be {(B, Vt, 2, T)}, got {tuple(bounds.shape)}.")

        P, Q = self.input_patch_len, self.num_quantiles
        device = context.device
        x = context.float()  # (B, Vt, T)

        # Rows per sample, as decode orders them: targets, past covariates, future covariates.
        n_target_like = Vt  # rows masked over the horizon (targets + past covariates)
        if past_covariates is not None:
            x = torch.cat([x, past_covariates.to(x)], dim=1)
            n_target_like += past_covariates.shape[1]
        fc_future = None
        if future_covariates is not None:
            fc = future_covariates.to(x)
            x = torch.cat([x, fc[..., :T]], dim=1)
            fc_future = fc[..., T : T + H]  # (B, Cf, H)
        V = x.shape[1]
        masks = torch.isnan(x)  # (B, V, T) True = masked
        x = torch.where(masks, 0.0, x)

        # Extra channels over the context, (B, V, T) / (B, V, 2, T)
        ar = None
        if self.use_autoreg_mask:
            ar = torch.zeros_like(x)
            if autoreg_mask is not None:
                ar[:, :Vt] = autoreg_mask.to(x)
        bnd = None
        if self.use_quantile_bounds:
            bnd = x[:, :, None].repeat(1, 1, 2, 1)  # zero-width default = the value itself
            if bounds is not None:
                b = bounds.to(x)
                bnd[:, :Vt] = torch.where(torch.isnan(b), x[:, :Vt, None], b)

        # (a) cut to max_context, left-pad to a multiple of P (padding masked)
        if T > self.max_context:
            cut = T - self.max_context
            x, masks = x[..., cut:], masks[..., cut:]
            ar = None if ar is None else ar[..., cut:]
            bnd = None if bnd is None else bnd[..., cut:]
        pad = (-x.shape[-1]) % P
        if pad:
            x = F.pad(x, (pad, 0))
            masks = F.pad(masks, (pad, 0), value=True)
            ar = None if ar is None else F.pad(ar, (pad, 0))
            bnd = None if bnd is None else F.pad(bnd, (pad, 0))
        Tc = x.shape[-1]  # padded context length
        n_ctx = Tc // P

        # (b) linear detrending of each variate over its valid context steps
        if self.use_linear_detrending:
            t = torch.arange(-(Tc - 1), 1, dtype=torch.float32, device=device) / Tc  # (Tc,)
            slope, intercept, detrend = self._linear_trend(x, ~masks, t)  # (B, V, 1) each
            trend = slope * t + intercept  # (B, V, Tc)
            x = torch.where(detrend & ~masks, x - trend, x)
            if bnd is not None:
                bnd = torch.where((detrend & ~masks)[:, :, None], bnd - trend[:, :, None], bnd)
        else:
            slope = intercept = torch.zeros(B, V, 1, device=device)
            detrend = torch.zeros(B, V, 1, dtype=torch.bool, device=device)

        # (c) masked horizon patches. Like TimesFM3Forecaster.predict_batch, the network runs on
        # the horizon rounded up to a multiple of O when there are no future covariates (with
        # them, decode reads the horizon off their width); it matters through the stitching.
        Hn = H if fc_future is not None else math.ceil(H / self.output_patch_len) * self.output_patch_len
        if self.use_stitching:
            overlap = self._stitching_extract_len - P
            n_forecast = max(math.ceil((Hn - overlap) / P), 1)  # tokens the horizon is read from
            n_hor = n_forecast + self.rolls - 1
        else:
            n_hor = math.ceil(Hn / self.output_patch_len) * self.rolls
        Hp = n_hor * P  # padded horizon
        hor_x = torch.zeros(B, V, Hp, device=device)
        hor_m = torch.ones(B, V, Hp, dtype=torch.bool, device=device)
        if fc_future is not None:  # future covariates stay visible over the horizon
            Cf = fc_future.shape[1]
            fm = torch.isnan(fc_future)
            fv = torch.where(fm, 0.0, fc_future)
            if self.use_linear_detrending:
                t_h = torch.arange(1, H + 1, dtype=torch.float32, device=device) / Tc
                fv = torch.where(detrend[:, -Cf:], fv - (slope[:, -Cf:] * t_h + intercept[:, -Cf:]), fv)
            hor_x[:, -Cf:, :H] = torch.where(fm, 0.0, fv)
            hor_m[:, -Cf:, :H] = fm

        values = torch.cat([x, hor_x], dim=-1).unflatten(-1, (-1, P))  # (B, V, N, P)
        masks_p = torch.cat([masks, hor_m], dim=-1).unflatten(-1, (-1, P))  # (B, V, N, P)
        N = values.shape[2]
        patch_is_target = torch.zeros(B, V, N, dtype=torch.bool, device=device)
        patch_is_target[:, :n_target_like] = True
        inputs = {"values": values, "masks": masks_p, "patch_is_target": patch_is_target}
        if ar is not None:
            inputs["autoreg"] = F.pad(ar, (0, Hp)).unflatten(-1, (-1, P))  # (B, V, N, P)
        if bnd is not None:
            inputs["bounds"] = F.pad(bnd, (0, Hp)).unflatten(-1, (-1, P))  # (B, V, 2, N, P)
        cpm_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
        cpm_mask[:, n_ctx:] = True  # horizon patches

        # (d) network
        freeze_after = n_ctx - 1 if self.use_frozen_running_stats else None
        logits = self._forward_packed(inputs, freeze_after=freeze_after, patch_cpm_mask=cpm_mask)["logits"]
        logits = logits[:, :Vt]  # (B, Vt, N, O, Q) target rows

        # (e) horizon from the last context token (+ the masked tokens after it)
        if self.use_stitching:
            patch_preds = logits[:, :, n_ctx - 1 : n_ctx - 1 + n_forecast, : self._stitching_extract_len]
            out = util.stitch_patches(patch_preds, P)[:, :, :H]  # (B, Vt, H, Q)
        else:
            out = logits[:, :, n_ctx - 1 :: self.rolls][:, :, : n_hor // self.rolls]  # (B, Vt, n, O, Q)
            out = out.reshape(B, Vt, -1, Q)[:, :, :H]  # (B, Vt, H, Q)
        if self.use_linear_detrending:
            t_f = torch.arange(1, H + 1, dtype=torch.float32, device=device) / Tc
            trend_f = slope[:, :Vt] * t_f + intercept[:, :Vt]  # (B, Vt, H)
            out = out + torch.where(detrend[:, :Vt], trend_f, 0.0)[..., None]
        return out.transpose(-1, -2)  # (B, Vt, Q, H)

    def _linear_trend(
        self, x: torch.Tensor, valid: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Least-squares line over the valid steps of x (B, V, T) at times t (T,), as in ``decode``.

        Returns slope, intercept and whether to detrend (residual std < threshold * std), each (B, V, 1).
        """
        x = torch.where(valid, x, 0.0)
        n = valid.float().sum(-1, keepdim=True)
        n1 = n.clamp_min(1.0)
        tv = torch.where(valid, t, 0.0)
        sum_t, sum_t2 = tv.sum(-1, keepdim=True), (tv * tv).sum(-1, keepdim=True)
        sum_y, sum_ty = x.sum(-1, keepdim=True), (tv * x).sum(-1, keepdim=True)
        det = n * sum_t2 - sum_t**2
        safe_det = torch.where(det == 0.0, 1.0, det)
        slope = torch.where(det == 0.0, 0.0, (n * sum_ty - sum_t * sum_y) / safe_det)
        intercept = torch.where(det == 0.0, torch.where(n > 0, sum_y / n1, 0.0), (sum_y - slope * sum_t) / n1)

        def std(v):
            mean = v.sum(-1, keepdim=True) / n1
            return torch.sqrt(torch.clamp_min((v * v).sum(-1, keepdim=True) / n1 - mean**2, 0.0))

        resid = torch.where(valid, x - (slope * t + intercept), 0.0)
        detrend = std(resid) < self.linear_detrending_threshold * std(x)
        return slope, intercept, detrend

    def _preprocess(
        self,
        values: torch.Tensor,
        masks: torch.Tensor,
        patch_is_target: torch.Tensor,
        freeze_after: int | None = None,
        patch_cpm_mask: torch.Tensor | None = None,
        autoreg: torch.Tensor | None = None,
        bounds: torch.Tensor | None = None,
    ):
        """``TimesFM3Torch._preprocess`` with the extra input channels appended to the embedding input.

        values / masks / autoreg: (b, v, n, p), bounds: (b, v, 2, n, p) in the units of values.
        """
        running_n, running_mean, running_std = util.get_running_stats(values, masks)  # (b, v, n) each
        if freeze_after is not None and 0 <= freeze_after < values.shape[2] - 1:
            running_mean = running_mean.clone()
            running_std = running_std.clone()
            running_mean[:, :, freeze_after + 1 :] = running_mean[:, :, freeze_after : freeze_after + 1]
            running_std[:, :, freeze_after + 1 :] = running_std[:, :, freeze_after : freeze_after + 1]
        if patch_cpm_mask is not None:  # mask the target rows of the horizon patches
            masks = masks | (patch_cpm_mask[:, None, :, None] & patch_is_target.unsqueeze(-1))

        values_bvnp = util.revin(values, running_mean, running_std, reverse=False)
        values_bvnp = torch.where(masks, 0.0, values_bvnp)

        # next O steps of every row, visible only for future covariates
        values_fcov, wrap_mask = util.get_output_patch_via_roll(values, self.rolls)
        values_fcov = util.revin(values_fcov, running_mean, running_std, reverse=False)
        masks_fcov_raw, _ = util.get_output_patch_via_roll(masks, self.rolls)
        masks_fcov = masks_fcov_raw | patch_is_target.unsqueeze(-1) | wrap_mask
        values_fcov = torch.where(masks_fcov, 0.0, values_fcov)

        values_cat = torch.cat([values_bvnp, values_fcov], dim=-1)
        masks_cat = torch.cat([masks, masks_fcov], dim=-1)
        feats = [values_cat, masks_cat.float()]
        if self.use_autoreg_mask:
            feats.append(torch.zeros_like(values) if autoreg is None else autoreg.to(values))
        if self.use_quantile_bounds:
            for k in range(2):  # lower, upper
                bk = values if bounds is None else bounds[:, :, k].to(values)
                bk = torch.clamp(torch.nan_to_num(bk, nan=0.0), -self.value_clip, self.value_clip)
                bk = util.revin(bk, running_mean, running_std, reverse=False)
                feats.append(torch.where(masks, 0.0, bk))
        resblock_input = torch.cat(feats, dim=-1)  # (b, v, n, embedding_input_dim)
        resblock_output = self.pre_transformer_resblock(resblock_input)  # (b, v, n, D)

        patch_mask_bvn = masks_cat.all(dim=3)  # fully masked tokens
        return resblock_input, resblock_output, patch_mask_bvn, (running_mean, running_std), running_n

    def _forward_packed(
        self,
        inputs: dict[str, Any],
        freeze_after: int | None = None,
        patch_cpm_mask: torch.Tensor | None = None,
        return_aux_outputs: bool = False,
    ) -> dict[str, Any]:
        """``TimesFM3Torch.forward`` with the extra input channels and optional gradient checkpointing.

        inputs: "values" (b, v, n, p), "masks" (b, v, n, p) bool, "patch_is_target" (b, v, n) bool,
        optional "autoreg" (b, v, n, p) 0/1 and "bounds" (b, v, 2, n, p).
        Returns {"logits": (b, v, n, O, Q), "revin_stats": (mean, std)}.
        """
        values = torch.nan_to_num(inputs["values"], nan=0.0)
        values = torch.clamp(values, -self.value_clip, self.value_clip)
        masks = inputs["masks"].bool()
        patch_is_target = inputs["patch_is_target"]
        if values.shape[-1] != self.input_patch_len:
            raise ValueError(f"Input patch_len {values.shape[-1]} != model input_patch_len {self.input_patch_len}")

        resblock_input, x, patch_mask, (revin_mean, revin_std), running_n = self._preprocess(
            values,
            masks,
            patch_is_target,
            freeze_after=freeze_after,
            patch_cpm_mask=patch_cpm_mask,
            autoreg=inputs.get("autoreg"),
            bounds=inputs.get("bounds"),
        )

        # Only leading fully-masked tokens (left padding) are hidden from attention, as in
        # TimesFM3Torch.forward at inference; the masked horizon tokens stay visible.
        effective_patch_mask = torch.cumprod(patch_mask.int(), dim=2).bool()  # (b, v, n)
        transformer_input = x
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.transformer_stack.layers:
            if use_ckpt:
                x, _, _ = checkpoint(layer, x, effective_patch_mask, use_reentrant=False)
            else:
                x, _, _ = layer(x, effective_patch_mask)

        raw_logits = self.output_head(x)  # (b, v, n, O*Q), RevIN-scaled
        if self.use_iterative_cpm_revin and patch_cpm_mask is not None:
            refined_mu, refined_sigma = cpm_revin_refine.cpm_iterative_revin_refine(
                raw_logits,
                revin_n=running_n,
                revin_mu=revin_mean,
                revin_sigma=revin_std,
                patch_cpm_mask=patch_cpm_mask,
                median_q_idx=self.num_quantiles // 2,
                rolls=self.rolls,
                patch_len=self.input_patch_len,
                num_quantiles=self.num_quantiles,
                value_clip=self.value_clip,
            )
            cpm = patch_cpm_mask.unsqueeze(1)  # (b, 1, n)
            revin_mean = torch.where(cpm, refined_mu, revin_mean)
            revin_std = torch.where(cpm, refined_sigma, revin_std)

        logits = util.revin(raw_logits, revin_mean, revin_std, reverse=True)
        logits = torch.clamp(logits, -self.value_clip, self.value_clip)
        b, v, n = logits.shape[:3]
        outputs = {
            "logits": logits.view(b, v, n, self.output_patch_len, self.num_quantiles),
            "revin_stats": (revin_mean, revin_std),
        }
        if return_aux_outputs:
            outputs["__call__:resblock_input"] = resblock_input
            outputs["__call__:transformer_input"] = transformer_input
            outputs["__call__:transformer_output"] = x
        return outputs

    # --- forecasting (training and inference) -------------------------------------

    def forecast(
        self,
        context: torch.Tensor,
        past_covariates: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        prediction_length: int | None = None,
        autoregressive: bool = False,
        step: int | None = None,
        feed_median: bool = True,
        bound_quantiles: tuple[float, float] = (0.1, 0.9),
        detach: bool = True,
    ) -> torch.Tensor:
        """Quantile forecast (B, Vt, Q, H), direct or autoregressive; differentiable (for training).

        Shapes as in ``forward``. ``autoregressive=False``: one ``forward`` over the whole horizon
        (masked horizon tokens, as the released model). ``autoregressive=True``: forecast ``step``
        steps (default one output patch O = 64), append them to the context and repeat until H
        steps are forecast; the result is the concatenation of all steps. What is appended per step:

            values   the median if ``feed_median``, else NaN (= masked)
            mask     True for the appended steps, if the model has ``autoreg_mask=True``
            bounds   the ``bound_quantiles`` levels, if the model has ``quantile_bounds=True``

        Past covariates are NaN-padded over the appended steps. ``detach=True`` feeds the
        predictions back as plain inputs (no backpropagation through earlier steps).
        """
        if not autoregressive:
            return self(context, past_covariates, future_covariates, prediction_length)
        steps = self.rollout(
            context, past_covariates, future_covariates, prediction_length, step, feed_median, bound_quantiles, detach
        )
        return torch.cat([q for q, _, _ in steps], dim=-1)  # (B, Vt, Q, H)

    def rollout(
        self,
        context: torch.Tensor,
        past_covariates: torch.Tensor | None = None,
        future_covariates: torch.Tensor | None = None,
        prediction_length: int | None = None,
        step: int | None = None,
        feed_median: bool = True,
        bound_quantiles: tuple[float, float] = (0.1, 0.9),
        detach: bool = True,
    ) -> Iterator[tuple[torch.Tensor, int, int]]:
        """The autoregressive loop of ``forecast``, one step at a time: yields (q, start, end) with
        q (B, Vt, Q, end - start) the quantiles of horizon steps [start, end).

        With ``detach=True`` the steps are independent graphs, so a training loop can call
        ``backward`` on each step's loss right away (memory of one step instead of all).
        """
        B, Vt, T = context.shape
        if prediction_length is not None:
            H = prediction_length
        elif future_covariates is not None:
            H = future_covariates.shape[-1] - T
        else:
            H = self.output_patch_len
        step = self.output_patch_len if step is None else step
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}.")
        if H < 1:
            raise ValueError(f"prediction_length must be >= 1, got {H}.")
        i_med = self._quantile_index(0.5)
        i_bounds = [self._quantile_index(b) for b in bound_quantiles]

        ctx = context  # (B, Vt, T_k), grows by the forecast steps
        pc = past_covariates  # (B, Cp, T_k)
        ar = torch.zeros(B, Vt, T, dtype=torch.bool, device=context.device)  # (B, Vt, T_k)
        bnd = torch.full((B, Vt, 2, T), torch.nan, dtype=context.dtype, device=context.device)  # NaN = observed
        done = 0
        while done < H:
            h = min(step, H - done)
            q = self(
                ctx,
                pc,
                future_covariates,
                h,
                autoreg_mask=ar if self.use_autoreg_mask else None,
                bounds=bnd if self.use_quantile_bounds else None,
            )  # (B, Vt, Q, h)
            yield q, done, done + h
            done += h
            if done == H:
                break
            fb = q.detach() if detach else q
            values = fb[:, :, i_med] if feed_median else torch.full_like(fb[:, :, i_med], torch.nan)  # (B, Vt, h)
            ctx = torch.cat([ctx, values.to(ctx.dtype)], dim=-1)
            ar = torch.cat([ar, torch.ones(B, Vt, h, dtype=torch.bool, device=ar.device)], dim=-1)
            bnd = torch.cat([bnd, fb[:, :, i_bounds].to(bnd.dtype)], dim=-1)  # (B, Vt, 2, T_k + h)
            if pc is not None:
                pc = F.pad(pc, (0, h), value=torch.nan)

    @torch.no_grad()
    def forecast_samples(
        self,
        samples,
        batch_size: int = 64,
        covariates: tuple[str, ...] = (),
        sort_quantiles: bool = True,
        **forecast_kwargs,
    ) -> torch.Tensor:
        """Inference on Samples (e.g. the test set): quantiles (N, Vt, Q, H) on the CPU.

        Batches the samples with ``dataloader.iter_batches`` (same covariates as in training;
        samples with equal context length share a batch, output in input order)
        and calls ``forecast(**forecast_kwargs)``, e.g. ``autoregressive=True``.
        ``sort_quantiles`` sorts along Q, as ``TimesFM3Forecaster.predict_batch`` does by default.
        """
        from ts_uncertainty.dataloader import iter_batches

        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        if len({len(s.target) for s in samples}) > 1:
            raise ValueError("all samples need the same horizon H (context lengths may differ)")
        out = None
        for idx, batch in iter_batches(samples, batch_size, covariates):
            fc = batch.get("future_covariates")
            q = self.forecast(
                batch["context"].to(device),
                future_covariates=None if fc is None else fc.to(device),
                prediction_length=batch["target"].shape[-1],
                **forecast_kwargs,
            )
            if sort_quantiles:
                q = torch.sort(q, dim=-2).values
            q = q.float().cpu()  # (b, Vt, Q, H)
            if out is None:
                out = q.new_empty((len(samples), *q.shape[1:]))  # (N, Vt, Q, H)
            out[idx] = q
        self.train(was_training)
        return out

    def _quantile_index(self, level: float, tol: float = 1e-6) -> int:
        """Index of quantile `level` in self.quantiles."""
        dist = [abs(q - level) for q in self.quantiles]
        i = min(range(len(dist)), key=dist.__getitem__)
        if dist[i] > tol:
            raise ValueError(f"quantile {level} not in the model's quantiles {list(self.quantiles)}.")
        return i
