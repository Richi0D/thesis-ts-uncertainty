"""Trainable TiRex-2: a subclass of ``tirex2.TiRex2`` with a tensor-in / quantiles-out forward.

``TiRex2.predict`` = (a) packing the series into one flat ``(B*V, N)`` batch with
group ids and a target mask, (b) NaN-padding the horizon and the context,
(c) the network (scale, patch, embed, block stack, un-patch, rescale), (d) the
next-patch slice of the output and (e) inference-only postprocessor heuristics
(trend differencing ``tta_diff``, horizon band calibration, sign-flip TTA).
:class:`TiRex2Model` reimplements (a)-(d) on tensors so gradients flow; (e) is not
part of the network and is left out of training. A trained model still works
with the inherited ``predict`` for evaluation.

Extra input channels: the input patch embedding of TiRex-2 sees ``2P`` values per
patch (the scaled values and a 0/1 "is present" mask). With ``autoreg_mask=True``
a 0/1 channel marks context values that are the model's own (autoregressive)
predictions, with ``quantile_bounds=True`` two more channels carry a lower /
upper predicted quantile per step (scaled like the values). The embedding input
then grows to ``P * n_input_channels``; ``from_pretrained`` warm-starts it with the
checkpoint weights for the original ``2P`` inputs and zeros for the new ones,
so the loaded model initially forecasts exactly like the released one.

Customising:
- config: load it with :func:`pretrained_config`, edit the dict, pass it to
  ``TiRex2Model(config)`` (or ``TiRex2Model.from_pretrained(config=config)`` to keep the weights).
- block class: subclass and set ``block_cls`` (e.g. a ``MultivariateBlock`` subclass
  overriding ``_build_time_mixer`` / ``_build_variate_mixer``).
- other parts (``scaler``, ``input_patch_embedding``, ``output_patch_embedding``):
  override the matching ``_build_*`` hook below.
"""

from pathlib import Path
from collections.abc import Iterator
from typing import Any

import torch
import yaml
from torch import nn
from torch.nn import functional as F

from tirex2.base import CKPT_FILENAME, CONFIG_FILENAME, _resolve_ckpt_dir
from tirex2.model import TiRex2
from tirex2.model.component.residual_block import ResidualBlock
from tirex2.model.component.variate_mixing_block import MultivariateBlock


def pretrained_config(ckpt_path: str | Path = "NX-AI/TiRex-2") -> dict[str, Any]:
    """The ``model-config.yaml`` of a released checkpoint (local dir or HF repo id)."""
    with (_resolve_ckpt_dir(ckpt_path) / CONFIG_FILENAME).open() as f:
        return yaml.safe_load(f)


class TiRex2Model(TiRex2):
    """TiRex-2 with a differentiable ``forward(context, ...) -> (B, Vt, Q, H)`` quantile forecast.

    config:          config dict (e.g. an edited ``pretrained_config()``)
    device:          ``"cuda"`` (flashrnn / mLSTM CUDA kernels) or ``"cpu"`` (native PyTorch)
    autoreg_mask:    add an input channel marking autoregressive (model-predicted) context values
    quantile_bounds: add two input channels with a lower / upper quantile per context step

    Calling ``forward`` with a dict (as the inherited ``predict`` does) runs the
    packed-batch forward; missing extra channels then default to "observed".
    """

    block_cls: type[nn.Module] = MultivariateBlock

    def __init__(
        self,
        config: dict[str, Any],
        device: str = "cuda",
        autoreg_mask: bool = False,
        quantile_bounds: bool = False,
    ) -> None:
        super().__init__(**{**config, "device": device})
        self.use_autoreg_mask = autoreg_mask
        self.use_quantile_bounds = quantile_bounds
        # channels per patch: values, is-present [, autoreg] [, lower, upper]
        self.n_input_channels = 2 + int(autoreg_mask) + 2 * int(quantile_bounds)
        # Swap in the overridable parts; the defaults rebuild what TiRex2 built.
        self.scaler = self._build_scaler(config["scaler_cfg"])
        self.input_patch_embedding = self._build_input_embedding()
        self.output_patch_embedding = self._build_output_embedding()
        self.to(self.device)

    # --- override hooks ---------------------------------------------------------

    def _build_scaler(self, scaler_cfg: dict):
        return type(self.scaler)(**scaler_cfg)

    def _build_input_embedding(self) -> nn.Module:
        # (B*V, L, C*P) patch channels -> (B*V, L, D)
        return ResidualBlock(
            in_dim=self.input_patch_size * self.n_input_channels,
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
        cls,
        ckpt_path: str | Path = "NX-AI/TiRex-2",
        device: str = "cuda",
        config: dict[str, Any] | None = None,
        strict: bool = True,
        **model_kwargs,
    ) -> "TiRex2Model":
        """Model with the checkpoint's weights; ``config`` defaults to the checkpoint's own.

        ``model_kwargs`` go to ``__init__`` (``autoreg_mask``, ``quantile_bounds``). The
        input embedding of a model with extra channels is warm-started: checkpoint
        weights for the first ``2P`` inputs, zeros for the new channels. With a changed
        ``config`` that alters other parameter shapes (``num_blocks``, ``embedding_dim``,
        ...) or a custom ``block_cls``, pass ``strict=False``: every weight whose name and
        shape still match is loaded, the rest stays freshly initialised.
        """
        ckpt_dir = _resolve_ckpt_dir(ckpt_path)
        model = cls(config if config is not None else pretrained_config(ckpt_dir), device=device, **model_kwargs)
        checkpoint = torch.load(ckpt_dir / CKPT_FILENAME, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        own = model.state_dict()

        # Widen the input-embedding weights (out, 2P) -> (out, C*P), new input columns zero.
        state_dict = dict(state_dict)
        for name in ("hidden_layer.weight", "residual_layer.weight"):
            key = f"input_patch_embedding.{name}"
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
        pad_context: bool = True,
        return_all: bool = False,
    ):
        """Joint quantile forecast of the target variates of each sample, with optional covariates.

        context:            (B, Vt, T)       target history, Vt target variates (NaN = missing)
        past_covariates:    (B, Cp, T)       known only up to the forecast start
        future_covariates:  (B, Cf, >=T+H)   known over context + horizon
        prediction_length:  H <= future_len (default future_len)
        autoreg_mask:       (B, Vt, T) bool  True = context value is a model prediction
                            (needs ``autoreg_mask=True`` at init; default all False)
        bounds:             (B, Vt, 2, T)    lower / upper quantile per context step, in the
                            units of ``context`` (needs ``quantile_bounds=True``); NaN entries
                            and the default fall back to the value itself (zero-width interval)
        pad_context:        left-pad to ``context_len`` with NaN like ``predict`` does
        return_all:         also return the next-patch predictions over the whole
                            padded input, (B, Vt, Q, N - P), aligned with ``inputs[..., P:]``

        All variates of one sample (targets + covariates) form one group and attend to
        each other; different samples never do. Covariate rows get autoreg = 0 and
        zero-width bounds. Returns quantiles (B, Vt, Q, H) in the units of ``context``
        (plus ``(all_quantiles, inputs)`` with inputs (B, Vt, N) if ``return_all``).
        """
        if isinstance(context, dict):  # packed batch, e.g. from the inherited predict()
            return self._forward_packed(context)

        if context.ndim != 3:
            raise ValueError(
                f"context must be (B, Vt, T), got shape {tuple(context.shape)}; use context[:, None] for univariate."
            )
        B, Vt, T = context.shape
        H = self.future_len if prediction_length is None else prediction_length
        F_ = self.future_len
        if not 1 <= H <= F_:
            raise ValueError(f"prediction_length must be in [1, {F_}], got {H}.")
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

        # Rows per sample, as predict() packs them: targets, past covariates, future covariates
        x = context  # (B, Vt, T)
        if past_covariates is not None:
            x = torch.cat([x, past_covariates.to(x)], dim=1)  # (B, Vt + Cp, T)
        x = F.pad(x, (0, F_), value=torch.nan)  # (B, Vt + Cp, T + F)
        if future_covariates is not None:
            fc = future_covariates[..., : T + H].to(x)  # (B, Cf, T + H)
            fc = F.pad(fc, (0, F_ - H), value=torch.nan)  # (B, Cf, T + F)
            x = torch.cat([x, fc], dim=1)  # (B, V, T + F), V = Vt + Cp + Cf
        V = x.shape[1]

        # Channels next to the values, same layout (B, V, T + F)
        channels = [x]
        if self.use_autoreg_mask:
            ar = torch.zeros_like(x)
            if autoreg_mask is not None:
                ar[:, :Vt, :T] = autoreg_mask.to(x)
            channels.append(ar)
        if self.use_quantile_bounds:
            for k in range(2):  # lower, upper
                b = x.clone()  # zero-width default = the value itself
                if bounds is not None:
                    bk = bounds[:, :, k].to(x)  # (B, Vt, T)
                    b[:, :Vt, :T] = torch.where(torch.isnan(bk), context, bk)
                channels.append(b)
        feats = torch.stack(channels, dim=2)  # (B, V, C', T + F), C' = channels without is-present

        max_len = self.context_len + F_
        if feats.shape[-1] < max_len and pad_context:
            feats = F.pad(feats, (max_len - feats.shape[-1], 0), value=torch.nan)
        elif feats.shape[-1] > max_len:
            feats = feats[..., -max_len:]
        N = feats.shape[-1]
        feats = feats.reshape(B * V, -1, N)  # (B*V, C', N)

        # One attention group per sample; its first Vt rows are targets.
        group_vector = torch.arange(1, B + 1, device=x.device, dtype=torch.float32).repeat_interleave(V)  # (B*V,)
        target_mask = torch.zeros(B, V, dtype=torch.bool, device=x.device)
        target_mask[:, :Vt] = True
        batch = {"x": feats[:, 0], "group_vector": group_vector, "target_mask": target_mask.reshape(-1)}
        c = 1
        if self.use_autoreg_mask:
            batch["autoreg"] = feats[:, c]  # (B*V, N)
            c += 1
        if self.use_quantile_bounds:
            batch["bounds"] = feats[:, c : c + 2]  # (B*V, 2, N)

        pred = self._forward_packed(batch)  # (B*V, Q, N)
        pred = pred.unflatten(0, (B, V))[:, :Vt]  # (B, Vt, Q, N) target rows
        pred = pred[..., : -self.output_patch_size]  # (B, Vt, Q, N - P): token i predicts patch i + 1
        out = pred[..., -F_:][..., :H]  # (B, Vt, Q, H)
        if return_all:
            return out, pred, feats[:, 0].unflatten(0, (B, V))[:, :Vt]
        return out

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
        pad_context: bool = True,
    ) -> torch.Tensor:
        """Quantile forecast (B, Vt, Q, H), direct or autoregressive; differentiable (for training).

        Shapes as in ``forward``. ``autoregressive=False``: one ``forward`` over the whole horizon.
        ``autoregressive=True``: forecast ``step`` steps (default one patch P), append them to
        the context and repeat until H steps are forecast; the result is the concatenation of
        all steps. What is appended per step:

            values   the median if ``feed_median``, else NaN (= missing)
            mask     True for the appended steps, if the model has ``autoreg_mask=True``
            bounds   the ``bound_quantiles`` levels, if the model has ``quantile_bounds=True``

        Past covariates are NaN-padded over the appended steps. ``detach=True`` feeds the
        predictions back as plain inputs (no backpropagation through earlier steps).
        ``pad_context`` as in ``forward``: False skips the NaN left-padding to ``context_len``,
        so every step runs on T + future_len steps instead of context_len + future_len.
        """
        H = self.future_len if prediction_length is None else prediction_length
        if not autoregressive:
            return self(context, past_covariates, future_covariates, H, pad_context=pad_context)
        steps = self.rollout(
            context, past_covariates, future_covariates, H, step, feed_median, bound_quantiles, detach, pad_context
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
        pad_context: bool = True,
    ) -> Iterator[tuple[torch.Tensor, int, int]]:
        """The autoregressive loop of ``forecast``, one step at a time: yields (q, start, end) with
        q (B, Vt, Q, end - start) the quantiles of horizon steps [start, end).

        With ``detach=True`` the steps are independent graphs, so a training loop can call
        ``backward`` on each step's loss right away (memory of one step instead of all).
        """
        H = self.future_len if prediction_length is None else prediction_length
        step = self.output_patch_size if step is None else step
        if not 1 <= step <= self.future_len:
            raise ValueError(f"step must be in [1, {self.future_len}], got {step}.")
        if H < 1:
            raise ValueError(f"prediction_length must be >= 1, got {H}.")
        i_med = self._quantile_index(0.5)
        i_bounds = [self._quantile_index(b) for b in bound_quantiles]

        B, Vt, T = context.shape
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
                pad_context=pad_context,
            )  # (B, Vt, Q, h)
            yield q, done, done + h
            done += h
            if done == H:
                break
            fb = q.detach() if detach else q
            values = fb[:, :, i_med] if feed_median else torch.full_like(fb[:, :, i_med], torch.nan)  # (B, Vt, h)
            ctx = torch.cat([ctx, values], dim=-1)
            ar = torch.cat([ar, torch.ones(B, Vt, h, dtype=torch.bool, device=ar.device)], dim=-1)
            bnd = torch.cat([bnd, fb[:, :, i_bounds]], dim=-1)  # (B, Vt, 2, T_k + h)
            if pc is not None:
                pc = F.pad(pc, (0, h), value=torch.nan)

    @torch.no_grad()
    def forecast_samples(
        self, samples, batch_size: int = 64, covariates: tuple[str, ...] = (), **forecast_kwargs
    ) -> torch.Tensor:
        """Inference on Samples (e.g. the test set): quantiles (N, Vt, Q, H) on the CPU.

        Batches the samples with ``dataloader.iter_batches`` (same covariates as in training;
        samples with equal context length share a batch, output in input order)
        and calls ``forecast(**forecast_kwargs)``, e.g. ``autoregressive=True``.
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
            q = q.float().cpu()  # (b, Vt, Q, H)
            if out is None:
                out = q.new_empty((len(samples), *q.shape[1:]))  # (N, Vt, Q, H)
            out[idx] = q
        self.train(was_training)
        return out

    def _quantile_index(self, level: float, tol: float = 1e-6) -> int:
        """Index of quantile `level` in self.quantiles."""
        dist = (self.quantiles - level).abs()
        i = int(dist.argmin())
        if dist[i] > tol:
            raise ValueError(f"quantile {level} not in the model's quantiles {self.quantiles.tolist()}.")
        return i

    def _forward_packed(self, batch: dict[str, Any]) -> torch.Tensor:
        """``TiRex2.forward`` with the extra input channels. batch["x"] (B*V, N) -> (B*V, Q, N).

        Optional batch keys: ``autoreg`` (B*V, N) 0/1, ``bounds`` (B*V, 2, N) in the units of x.
        """
        x: torch.Tensor = batch["x"]
        group_vector: torch.Tensor | None = batch.get("group_vector")
        target_mask: torch.Tensor | None = batch.get("target_mask")

        # Covariates with values in the future window are "known" (read in both directions).
        if target_mask is not None and x.shape[-1] >= self.future_len:
            has_future = ~torch.all(torch.isnan(x[:, -self.future_len :]), dim=-1)
            known_covariate_mask = has_future & ~target_mask
        else:
            known_covariate_mask = None

        x_raw = x
        x, scaler_state = self.scaler.scale(x)  # (B*V, N), stats over the non-NaN values
        x, tokenizer_state = self.tokenizer.input_transform(x)  # (B*V, L, P)
        x_mask = (~torch.isnan(x)).to(x.dtype)
        feats = [torch.nan_to_num(x, nan=self.nan_mask_value), x_mask]
        if self.use_autoreg_mask:
            ar = batch.get("autoreg")
            ar = torch.zeros_like(x_raw) if ar is None else ar.to(x_raw)
            feats.append(torch.nan_to_num(self.tokenizer.input_transform(ar)[0], nan=0.0))
        if self.use_quantile_bounds:
            b = batch.get("bounds")
            for k in range(2):
                bk = x_raw if b is None else b[:, k].to(x_raw)
                bk = self._scale_like(bk, scaler_state)
                feats.append(torch.nan_to_num(self.tokenizer.input_transform(bk)[0], nan=self.nan_mask_value))
        x = torch.cat(feats, dim=-1)  # (B*V, L, C*P)
        x = self.input_patch_embedding(x)  # (B*V, L, D)

        for block in self.stack:
            x, _ = block(
                x,
                group_vector=group_vector,
                target_mask=target_mask,
                known_covariate_mask=known_covariate_mask,
                state=None,
            )

        x = self.stack_out_norm(x)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.output_patch_embedding(x)  # (B*V, L, Q*P)
        x = torch.unflatten(x, -1, (self.num_quantiles, self.output_patch_size))  # (B*V, L, Q, P)
        x = torch.transpose(x, 1, 2)  # (B*V, Q, L, P)
        x = self.tokenizer.output_transform(x, tokenizer_state)  # (B*V, Q, N)
        return self.scaler.re_scale(x, scaler_state)

    def _scale_like(self, v: torch.Tensor, scaler_state) -> torch.Tensor:
        """Apply the value rows' scaling (loc/scale, arcsinh, binary bypass) to v (B*V, N)."""
        loc, scale, is_binary = scaler_state
        v = (v - loc) / scale
        if self.scaler.use_arcsinh:
            v = torch.arcsinh(v) if is_binary is None else torch.where(is_binary, v, torch.arcsinh(v))
        return v


