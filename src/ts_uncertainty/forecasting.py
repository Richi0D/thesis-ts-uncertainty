"""One wrapper around the forecasting models compared in the thesis, with a unified output.

`ForecastModel(name, ...)` loads one of `MODELS` through its original library
(statsforecast, chronos-forecasting, tirex-2, timestral, timesfm,
continuousintelligence) and `forecast(samples)` turns
Samples into a `QuantileForecast`: quantiles of shape (B, Q, H) on a common grid
of quantile levels, plus the context and ground truth, so every model's output can go
straight into the metrics and `plot_sample`.

    model = ForecastModel("timestral", size="28M")
    fc = model.forecast([gen.sample() for _ in range(8)])   # or a single sample
    plot_sample(s, prediction=fc.quantiles[0], quantiles=fc.quantile_levels)
"""

import functools
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ts_uncertainty.sample import (
    Sample,
    samples_to_ciproto_inputs,
    samples_to_chronos2_inputs,
    samples_to_sf_inputs,
    samples_to_timesfm3_inputs,
    samples_to_timestral_inputs,
    samples_to_tirex2_inputs,
)

# statsforecast models: ForecastModel name -> statsforecast class (= its output column)
STAT_MODELS = {"autoarima": "AutoARIMA", "autotheta": "AutoTheta", "seasonalnaive": "SeasonalNaive"}
MODELS = (*STAT_MODELS, "chronos2", "tirex2", "timestral", "timesfm3", "ciproto")
TIMESTRAL_SIZES = ("5M", "28M", "123M", "209M")
# models that also load a Trainer .pth state dict (models.tirex2 / models.timesfm3)
TRAINABLE_MODELS = ("tirex2", "timesfm3")
# TiRex-2's native levels; every other model outputs these too.
DEFAULT_QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _use_venv_cuda_toolkit() -> None:
    """Build torch extensions (TiRex-2's flashrnn sLSTM kernel) with the venv's CUDA 13 toolkit.

    Without CUDA_HOME, torch falls back to the system nvcc (/usr/bin, CUDA 12) and flashrnn links
    the system libcudart.so.12 next to torch's CUDA 13 runtime. Once ci-proto has been loaded,
    TileLang's global libcudart stub then serves those CUDA 12 calls, can't resolve them and
    aborts the process (kills the Jupyter kernel). flashrnn links with `-L<CUDA_HOME>/lib
    -lcudart -lcublas`, so the pip toolkit also needs the unversioned symlinks a CUDA install has.
    """
    if os.environ.get("CUDA_HOME") or sys.platform != "linux":
        return
    try:
        import nvidia
    except ImportError:
        return
    for root in map(Path, nvidia.__path__):
        home = root / "cu13"
        if not (home / "bin" / "nvcc").is_file():
            continue
        for name in ("libcudart.so", "libcublas.so"):
            link = home / "lib" / name
            if not link.exists() and (home / "lib" / f"{name}.13").exists():
                try:
                    link.symlink_to(f"{name}.13")
                except OSError:
                    return  # read-only venv: keep torch's default toolkit
        os.environ["CUDA_HOME"] = str(home)
        if "torch.utils.cpp_extension" in sys.modules:  # it reads CUDA_HOME once, at import
            sys.modules["torch.utils.cpp_extension"].CUDA_HOME = str(home)
        return


_use_venv_cuda_toolkit()


@dataclass
class QuantileForecast:
    """Unified forecast of B univariate series.

    quantiles:       (B, Q, H) forecast values, non-decreasing along Q
    quantile_levels: (Q,)      probability levels, contains 0.5
    context:         (B, T)    history the forecast was made from
    target:          (B, H)    ground truth over the horizon
    season_length:   (B,)      seasonal period of each series (Sample.season_length) for scaled metrics
    """

    model: str
    quantiles: np.ndarray
    quantile_levels: np.ndarray
    context: np.ndarray
    target: np.ndarray
    season_length: np.ndarray | None = None

    @property
    def median(self) -> np.ndarray:
        """(B, H) median forecast, used as the point forecast."""
        return self.quantile(0.5)

    def quantile(self, level: float) -> np.ndarray:
        """(B, H) forecast at one of the quantile levels."""
        hits = np.flatnonzero(np.isclose(self.quantile_levels, level))
        if len(hits) == 0:
            raise ValueError(f"level {level} is not one of {self.quantile_levels.tolist()}")
        return self.quantiles[:, hits[0]]

    def interval(self, coverage: float) -> tuple[np.ndarray, np.ndarray]:
        """(B, H) lower and upper bound of the central interval, e.g. 0.8 = q0.1–q0.9."""
        return self.quantile((1 - coverage) / 2), self.quantile((1 + coverage) / 2)

    def metric_inputs(self) -> dict:
        """Arrays in the time-first layout of `metrics.py` (rows = time steps, columns = series).

        y_true: (H, B), y_pred: (H, B) median, y_quantiles: (H, B, Q), y_train: (T, B),
        quantiles: list of the Q levels, season_length: (B,) seasonal period per series. Usage:
            m = fc.metric_inputs()
            mean_absolute_scaled_error(m["y_true"], m["y_pred"], m["y_train"], sp=m["season_length"])
            scaled_quantile_loss(m["y_true"], m["y_quantiles"], m["y_train"], m["quantiles"], m["season_length"])
        """
        return {
            "y_true": self.target.T,
            "y_pred": self.median.T,
            "y_quantiles": self.quantiles.transpose(2, 0, 1),
            "y_train": self.context.T,
            "quantiles": self.quantile_levels.tolist(),
            "season_length": np.ones(len(self.target), dtype=int) if self.season_length is None else self.season_length,
        }


class ForecastModel:
    """Load one forecasting model by name and forecast Samples with it.

    Args:
        name: one of MODELS.
        size: Timestral checkpoint size, one of TIMESTRAL_SIZES; ignored by the other models.
        quantile_levels: common levels picked out of every forecast; each must be one of the
            model's native levels, otherwise forecast raises a ValueError. None keeps the
            model's native levels (the statistical models then use DEFAULT_QUANTILE_LEVELS).
        device: torch device for the neural models, defaults to cuda if available.
        checkpoint: override the Hugging Face repo id / local path of a neural model. For
            tirex2 / timesfm3 it may also be a ``.pth`` state dict saved by ``Trainer`` (a trained
            ``models.tirex2.TiRex2Model`` / ``models.timesfm3.TimesFM3Model``), built with
            ``model_kwargs``; it forecasts via the model's ``forecast_samples`` (no postprocessing
            TTA of the released ``predict``; TimesFM-3 quantiles are sorted).
        model_kwargs: ``.pth`` TiRex-2 / TimesFM-3 only: ``__init__`` arguments the checkpoint was
            trained with, ``autoreg_mask`` / ``quantile_bounds`` (both default False); a mismatch
            with the saved weights raises a ValueError.
        forecast_kwargs: default keyword arguments of every ``forecast`` call (overridden by the
            ones given to ``forecast``); for a ``.pth`` checkpoint those of the model's ``forecast``,
            e.g. ``{"autoregressive": True, "feed_median": True, "bound_quantiles": (0.1, 0.9)}``.
        season_length: season length of the statistical models (STAT_MODELS) for all samples;
            None uses each sample's own
            Sample.season_length (samples with different season lengths are fitted in groups).
        n_jobs: statistical-model worker processes (one series per process), -1 = all CPU cores.
        batch_size: series per forward pass of the neural models.
        max_context: give the model only the last max_context context steps (and the matching
            covariate rows) of each sample; None = the whole context. Meant for the statistical
            models, whose fit time grows with the history (fev-bench uses 1000 for AutoTheta,
            AutoETS, AutoARIMA); the neural models already cut to their own maximum context.
        context_len: TiRex-2 only: override the checkpoint config's maximum context length
            (2048); longer contexts are cut to the last context_len steps. None keeps the config.
        future_len: TiRex-2 only: override the checkpoint config's maximum prediction length
            (320, longer horizons are truncated to it); must be a multiple of the patch size 32.
            None keeps the config. Both are plain config values, no weights depend on them, so
            the model runs as trained just with a longer window (outside the trained range).
    """

    def __init__(
        self,
        name: str,
        size: str = "209M",
        quantile_levels: Sequence[float] | None = DEFAULT_QUANTILE_LEVELS,
        device: str | None = None,
        checkpoint: str | None = None,
        season_length: int | None = None,
        n_jobs: int = -1,
        batch_size: int = 256,
        max_context: int | None = None,
        context_len: int | None = None,
        future_len: int | None = None,
        model_kwargs: dict | None = None,
        forecast_kwargs: dict | None = None,
    ) -> None:
        if name not in MODELS:
            raise ValueError(f"name must be one of {MODELS}, got {name!r}")
        if name == "timestral" and size not in TIMESTRAL_SIZES:
            raise ValueError(f"Timestral size must be one of {TIMESTRAL_SIZES}, got {size!r}")
        if quantile_levels is not None:
            q = np.asarray(quantile_levels, dtype=np.float64)
            if q.ndim != 1 or np.any(q <= 0) or np.any(q >= 1) or np.any(np.diff(q) <= 0):
                raise ValueError(f"quantile_levels must be strictly increasing in (0, 1), got {quantile_levels}")
            if not np.isclose(q, 0.5).any():
                raise ValueError("quantile_levels must contain the median 0.5")
        if season_length is not None and season_length < 1:
            raise ValueError(f"season_length must be >= 1, got {season_length}")
        if n_jobs == 0 or n_jobs < -1:
            raise ValueError(f"n_jobs must be -1 or >= 1, got {n_jobs}")
        if max_context is not None and max_context < 1:
            raise ValueError(f"max_context must be >= 1 or None, got {max_context}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if (context_len is not None or future_len is not None) and name != "tirex2":
            raise ValueError(f"context_len / future_len are only supported for tirex2, got {name!r}")
        if context_len is not None and context_len < 1:
            raise ValueError(f"context_len must be >= 1 or None, got {context_len}")
        if future_len is not None and (future_len < 32 or future_len % 32):
            raise ValueError(f"future_len must be a positive multiple of the patch size 32, got {future_len}")

        self.name = name
        self.size = size if name == "timestral" else None
        self.quantile_levels = None if quantile_levels is None else tuple(float(level) for level in quantile_levels)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.season_length = season_length
        self.n_jobs = n_jobs
        self.batch_size = batch_size
        self.max_context = max_context
        self.context_len = context_len
        self.future_len = future_len
        self.model_kwargs = dict(model_kwargs or {})
        self.forecast_kwargs = dict(forecast_kwargs or {})
        self.checkpoint = checkpoint or {
            **dict.fromkeys(STAT_MODELS),
            "chronos2": "amazon/chronos-2",
            "tirex2": "NX-AI/TiRex-2",
            "timestral": f"mistralai/Timestral-{size}",
            "timesfm3": "google/timesfm-3.0-pytorch",
            "ciproto": "ContinuousIntelligence/ci-proto",
        }[name]
        self.trained = name in TRAINABLE_MODELS and str(self.checkpoint).endswith(".pth")
        if self.trained and not Path(self.checkpoint).is_file():
            raise ValueError(f"checkpoint file not found: {self.checkpoint}")
        if self.model_kwargs and not self.trained:
            raise ValueError(f"model_kwargs are only supported for {TRAINABLE_MODELS} with a .pth checkpoint")
        unknown = set(self.model_kwargs) - {"autoreg_mask", "quantile_bounds"}
        if unknown:
            raise ValueError(f"unknown model_kwargs {sorted(unknown)}; allowed: autoreg_mask, quantile_bounds")
        self.model = self._load()

    def __repr__(self) -> str:
        return f"ForecastModel({self.name!r}, checkpoint={self.checkpoint!r}, device={self.device!r})"

    @property
    def config(self):
        """The native model config (None for the statistical models)."""
        if self.name in STAT_MODELS:
            return None
        return {
            "chronos2": lambda: self.model.model.chronos_config,
            "tirex2": lambda: self._tirex2_backbone.stack_config,
            "timestral": lambda: self.model.config,
            "timesfm3": lambda: self.model.to_dict() if self.trained else self.model.config,
            "ciproto": lambda: self.model.info,
        }[self.name]()

    @property
    def native_quantile_levels(self) -> tuple[float, ...]:
        """Quantile levels the model outputs itself."""
        if self.name in STAT_MODELS:
            return DEFAULT_QUANTILE_LEVELS
        if self.name == "chronos2":
            return tuple(self.model.quantiles)
        if self.name == "tirex2":
            return tuple(round(float(q), 6) for q in self._tirex2_backbone.quantiles)
        if self.name == "timesfm3":
            quantiles = self.model.quantiles if self.trained else self.model.config.quantiles
            return tuple(round(float(q), 6) for q in quantiles)
        if self.name == "ciproto":
            return tuple(round(float(q), 6) for q in self.model.quantiles)
        return tuple(self.model.quantile_levels)

    def _load(self):
        if self.name in STAT_MODELS:
            return None  # one StatsForecast per season length, built in _forecast_statsforecast
        if self.name == "chronos2":
            from chronos import Chronos2Pipeline

            return Chronos2Pipeline.from_pretrained(self.checkpoint, device_map=self.device)
        if self.name == "tirex2":
            if self.trained:
                model = backbone = self._load_trained_tirex2()
            else:
                from tirex2 import load_model

                model = load_model(self.checkpoint, device=self.device)
                backbone = model.model  # TiRex2
            # same as editing context_len / future_len in model-config.yaml: TiRex2 only reads
            # them in predict (padding / cutting / horizon cap), no parameter shapes depend on them
            if self.context_len is not None:
                backbone.context_len = self.context_len
            if self.future_len is not None:
                if self.future_len % backbone.output_patch_size:
                    raise ValueError(
                        f"future_len must be a multiple of the patch size {backbone.output_patch_size}, "
                        f"got {self.future_len}"
                    )
                backbone.future_len = self.future_len
            return model
        if self.name == "timesfm3":
            if self.trained:
                return self._load_trained_timesfm3()
            from timesfm3 import ModelConfig, TimesFM3Evaluator

            config = ModelConfig(checkpoint_path=self.checkpoint, per_core_batch_size=self.batch_size, device=self.device)
            return TimesFM3Evaluator(config)
        if self.name == "ciproto":
            import continuousintelligence as ci

            model = ci.load_model(self.checkpoint, device=self.device)
            # Its tta.json clamps forecasts at 0 when the context is non-negative and rounds
            # them when it is integer-valued; turn both off like make_positive for TimesFM-3.
            # Batched calls go through the `series_ids` cohort path; turn off its policies that
            # pool series (chunk_joint, joint_neighbours, static_groups), so every series is
            # forecast on its own. calendar_covariates needs real timestamps, which we don't pass.
            overrides = {
                "clip_nonnegative": 0, "integer_round": 0,
                "chunk_joint": 0, "joint_neighbours": 0, "static_groups": 0, "calendar_covariates": 0,
            }
            model._tta = {**model._tta, **overrides}
            # Contexts longer than its context_len switch to a separately loaded long-context
            # model that reads tta.json again, so it needs the same overrides.
            if model._long_model is not None:
                load_long = model._long_model

                @functools.cache
                def long_model():
                    long = load_long()
                    long._tta = {**long._tta, **overrides}
                    return long

                model._long_model = long_model
            return model
        from timestral import TimestralForecaster

        return TimestralForecaster.from_pretrained(self.checkpoint, device=self.device)

    @property
    def _tirex2_backbone(self):
        """The TiRex2 network (a TiRex2Model itself for a .pth checkpoint)."""
        return self.model if self.trained else self.model.model

    def _load_trained_tirex2(self):
        """TiRex2Model(**model_kwargs) with the weights of a Trainer .pth state dict."""
        from ts_uncertainty.models.tirex2 import TiRex2Model, pretrained_config

        state_dict = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model = TiRex2Model(pretrained_config(), device=self.device, **self.model_kwargs)
        # input channels per patch: values, is-present (+1 autoreg_mask, +2 quantile_bounds)
        saved = state_dict["input_patch_embedding.hidden_layer.weight"].shape[1] // model.input_patch_size
        if saved != model.n_input_channels:
            raise ValueError(
                f"{self.checkpoint} has {saved} input channels, but model_kwargs={self.model_kwargs} give "
                f"{model.n_input_channels} (2 + 1 for autoreg_mask + 2 for quantile_bounds)"
            )
        model.load_state_dict(state_dict, strict=True)
        return model.eval()

    def _load_trained_timesfm3(self):
        """TimesFM3Model(**model_kwargs) with the weights of a Trainer .pth state dict."""
        from ts_uncertainty.models.timesfm3 import TimesFM3Model, pretrained_config

        state_dict = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model = TimesFM3Model(pretrained_config(), device=self.device, **self.model_kwargs)
        # patch-embedding input: 2 (P + O) (+P for autoreg_mask, +2P for quantile_bounds)
        saved = state_dict["pre_transformer_resblock.hidden_layer.weight"].shape[1]
        if saved != model.embedding_input_dim:
            raise ValueError(
                f"{self.checkpoint} has a patch-embedding input of {saved}, but model_kwargs={self.model_kwargs} "
                f"give {model.embedding_input_dim} (2 (P + O) + P for autoreg_mask + 2P for quantile_bounds)"
            )
        model.load_state_dict(state_dict, strict=True)
        return model.eval()

    def forecast(
        self,
        samples: Sample | Sequence[Sample],
        prediction_length: int | None = None,
        **predict_kwargs,
    ) -> QuantileForecast:
        """Forecast the horizon of each sample from its context (and covariates, if any).

        prediction_length defaults to the samples' horizon H (must be the same for all).
        predict_kwargs go to the underlying call, e.g. cross_learning (Chronos-2),
        tta_sign_flip (TiRex-2), symmetric_averaging (Timestral),
        use_symmetric_averaging / univariate (TimesFM-3; for a .pth checkpoint autoregressive, step, ...),
        categorical_future (ci-proto).
        """
        if isinstance(samples, Sample):
            samples = [samples]
        samples = list(samples)
        if self.max_context is not None:
            samples = [_cut_context(s, self.max_context) for s in samples]
        if not samples:
            raise ValueError("need at least one sample")
        horizons = {len(s.target) for s in samples}
        if len(horizons) != 1:
            raise ValueError(f"all samples need the same horizon, got {sorted(horizons)}")
        H = prediction_length or horizons.pop()
        predict_kwargs = {**self.forecast_kwargs, **predict_kwargs}
        levels = self.quantile_levels or self.native_quantile_levels

        quantiles = {  # (B, Q, H) at `levels`
            **dict.fromkeys(STAT_MODELS, self._forecast_statsforecast),
            "chronos2": self._forecast_chronos2,
            "tirex2": self._forecast_tirex2,
            "timestral": self._forecast_timestral,
            "timesfm3": self._forecast_timesfm3,
            "ciproto": self._forecast_ciproto,
        }[self.name](samples, H, levels, **predict_kwargs)

        T = min(len(s.context) for s in samples)  # contexts may differ in length; keep the common tail
        return QuantileForecast(
            model=self.name if self.size is None else f"{self.name}-{self.size}",
            quantiles=np.asarray(quantiles, dtype=np.float32),
            quantile_levels=np.asarray(levels, dtype=np.float64),
            context=np.stack([np.asarray(s.context[-T:], dtype=np.float32) for s in samples]),
            target=np.stack([np.asarray(s.target[:H], dtype=np.float32) for s in samples]),
            season_length=np.array([s.season_length for s in samples]),
        )

    def _forecast_statsforecast(self, samples, H, levels, **predict_kwargs) -> np.ndarray:
        # statsforecast returns central prediction intervals: quantile q is a bound of the
        # (|1 - 2q|·100)% interval, the median is the point forecast. Covariates are only used
        # by AutoARIMA (as regressors); AutoTheta and SeasonalNaive ignore them.
        coverages = {}
        for q in levels:
            if not np.isclose(q, 0.5):
                c = abs(1 - 2 * q) * 100
                if not np.isclose(c, round(c)):
                    raise ValueError(f"{self.name} needs quantile levels on a 0.005 grid, got {q}")
                coverages[q] = round(c)
        import statsforecast.models
        from statsforecast import StatsForecast

        alias = STAT_MODELS[self.name]
        model_cls = getattr(statsforecast.models, alias)
        columns = [alias if q not in coverages else f"{alias}-{'lo' if q < 0.5 else 'hi'}-{coverages[q]}" for q in levels]
        seasons = np.array([self.season_length or s.season_length for s in samples])  # (B,)
        out = np.empty((len(samples), len(levels), H))  # (B, Q, H)
        for m in np.unique(seasons):
            idx = np.flatnonzero(seasons == m)
            df, X_df, _ = samples_to_sf_inputs([samples[i] for i in idx])
            sf = StatsForecast(models=[model_cls(season_length=int(m))], freq=1, n_jobs=self.n_jobs)
            fc = sf.forecast(df=df, h=H, X_df=X_df, level=sorted(set(coverages.values())), **predict_kwargs)
            # statsforecast sorts unique_id as strings ("0", "1", "10", ...): restore sample order
            fc = fc.sort(fc["unique_id"].cast(int), "ds")
            values = fc.select(columns).to_numpy()  # (B_m * H, Q)
            out[idx] = values.reshape(len(idx), H, len(levels)).transpose(0, 2, 1)
        return out

    def _forecast_chronos2(self, samples, H, levels, **predict_kwargs) -> np.ndarray:
        inputs, _ = samples_to_chronos2_inputs(samples)
        predict_kwargs.setdefault("batch_size", self.batch_size)
        out = self.model.predict(inputs, prediction_length=H, **predict_kwargs)  # B x (1, Q, H)
        quantiles = torch.stack([o[0] for o in out]).float().cpu().numpy()
        return select_quantiles(quantiles, self.native_quantile_levels, levels)

    def _forecast_tirex2(self, samples, H, levels, **predict_kwargs) -> np.ndarray:
        if self.trained:  # TiRex2Model: kwargs of TiRex2Model.forecast, e.g. autoregressive
            if H != len(samples[0].target):
                samples = [replace(s, target=s.target[:H]) for s in samples]
            out = self.model.forecast_samples(samples, batch_size=self.batch_size, **predict_kwargs)  # (B, 1, Q, H)
            return select_quantiles(out[:, 0].numpy(), self.native_quantile_levels, levels)
        inputs, _ = samples_to_tirex2_inputs(samples)
        predict_kwargs.setdefault("batch_size", self.batch_size)
        out = self.model.forecast(inputs, prediction_length=H, output_type="numpy", **predict_kwargs)  # B x (1, Q, H)
        return select_quantiles(np.stack([o[0] for o in out]), self.native_quantile_levels, levels)

    def _forecast_timestral(self, samples, H, levels, **predict_kwargs) -> np.ndarray:
        context, past, known, _ = samples_to_timestral_inputs(samples)  # (B, 1, T), None, (B, V, T + H)
        chunks = []
        for i in range(0, len(context), self.batch_size):
            batch = slice(i, i + self.batch_size)
            out = self.model.forecast(
                context[batch],
                prediction_length=H,
                past_covariates=past,
                known_covariates=None if known is None else known[batch],
                **predict_kwargs,
            )
            chunks.append(out.quantiles[:, 0].transpose(1, 2).float().cpu().numpy())  # (b, Q, H)
        return select_quantiles(np.concatenate(chunks), self.native_quantile_levels, levels)

    def _forecast_timesfm3(self, samples, H, levels, **predict_kwargs) -> np.ndarray:
        if self.trained:  # TimesFM3Model: kwargs of TimesFM3Model.forecast, e.g. autoregressive
            if H != len(samples[0].target):
                samples = [replace(s, target=s.target[:H]) for s in samples]
            out = self.model.forecast_samples(samples, batch_size=self.batch_size, **predict_kwargs)  # (B, 1, Q, H)
            return select_quantiles(out[:, 0].numpy(), self.native_quantile_levels, levels)
        contexts, known, _ = samples_to_timesfm3_inputs(samples)  # B x (T,) or (1, T), B x (V, T + H)
        # TimesFM3Evaluator defaults to benchmark settings; make_positive would clamp the
        # (z-normalised, often negative) series at 0, so turn it off unless asked for.
        predict_kwargs.setdefault("make_positive", False)
        predict_kwargs.setdefault("use_symmetric_averaging", False)
        out = self.model.predict_batch(
            contexts=contexts,
            horizon=H,
            past_future_covariates=known,
            return_quantiles=True,
            **predict_kwargs,
        )  # B x quantiles (H, Q), or (1, H, Q) with covariates
        native = self.native_quantile_levels
        quantiles = np.stack([np.asarray(o.quantiles).reshape(H, len(native)).T for o in out])  # (B, Q, H)
        return select_quantiles(quantiles, native, levels)

    def _forecast_ciproto(self, samples, H, levels, **predict_kwargs) -> np.ndarray:
        # One cohort call (`series_ids`) per group of samples with the same covariate count and
        # the same choice of ci-proto's short / long-context model, at most batch_size series,
        # sorted by length. With the pooling policies off (_load) each series is its own case
        # and the package packs the cases into GPU batches. Shorter contexts are left-padded
        # with NaN and get stand-in timestamps padded with int64 min, so the package cuts the
        # padding off instead of reading it as missing values.
        histories, known, _ = samples_to_ciproto_inputs(samples)  # B x (1, T), B x (V, T + H)
        long_model = getattr(self.model, "_long_model", None) is not None
        context_len = self.model._model.config.context_len
        groups: dict[tuple, list[int]] = {}
        for i, (x, k) in enumerate(zip(histories, known)):
            key = (0 if k is None else len(k), long_model and x.shape[-1] > context_len)
            groups.setdefault(key, []).append(i)

        pad_time = torch.iinfo(torch.int64).min
        out: list[torch.Tensor | None] = [None] * len(samples)
        for (V, _), members in groups.items():
            members.sort(key=lambda i: histories[i].shape[-1])
            for start in range(0, len(members), self.batch_size):
                chunk = members[start : start + self.batch_size]
                T = histories[chunk[-1]].shape[-1]  # longest in the chunk
                x = torch.full((len(chunk), T), torch.nan)  # (B, T)
                stamps = torch.full((len(chunk), T + H), pad_time, dtype=torch.int64)  # (B, T + H)
                cov = torch.full((len(chunk), V, T + H), torch.nan) if V else None  # (B, V, T + H)
                for row, i in enumerate(chunk):
                    t = histories[i].shape[-1]
                    x[row, T - t :] = histories[i][0]
                    stamps[row, T - t :] = torch.arange(t + H)
                    if V:
                        cov[row, :, T - t :] = known[i][:, : t + H]
                q = self.model.forecast(
                    x, horizon=H, timestamps=stamps, future_covariates=cov,
                    series_ids=[str(row) for row in range(len(chunk))], **predict_kwargs,
                )  # (B, Q, H)
                for row, i in enumerate(chunk):
                    out[i] = q[row]
        quantiles = torch.stack(out).float().cpu().numpy()  # (B, Q, H)
        return select_quantiles(quantiles, self.native_quantile_levels, levels)


def select_quantiles(
    quantiles: np.ndarray, levels: Sequence[float], new_levels: Sequence[float]
) -> np.ndarray:
    """Pick the (B, Q', H) quantiles at `new_levels` out of (B, Q, H) quantiles at `levels`."""
    levels = np.asarray(levels, dtype=np.float64)
    index = []
    for level in new_levels:
        hits = np.flatnonzero(np.isclose(levels, level))
        if len(hits) == 0:
            raise ValueError(f"quantile level {level} is not in the model output {levels.tolist()}")
        index.append(hits[0])
    return quantiles[:, index]


def _cut_context(s: Sample, max_context: int) -> Sample:
    """Model-input copy of s with only the last max_context context steps (covariate rows too).

    Shift episodes and spike indices are not shifted (no model input uses them).
    """
    cut = len(s.context) - max_context
    if cut <= 0:
        return s
    covariate = None if s.covariate is None else s.covariate[cut:]
    return replace(s, context=s.context[cut:], covariate=covariate)
