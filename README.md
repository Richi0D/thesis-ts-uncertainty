# Uncertainty on Time Series Foundation Models

This thesis investigates whether uncertainty estimates from time series foundation models, remain reliable under distribution shift and check certain autoregressive methods in combination with distribution shift.

# Notation

- (B) = batch size
- (V) = number of variates
- (T) = context length
- (H) = forecast horizon
- (P) = patch size
- (D) = model dimension
- (K) = number of quantiles

## Models
These are the main models used for the thesis:

| Model | Type | Parameters | Context | Horizon | Patch size | Quantiles |
| --- | --- | --- | --- | --- | --- | --- |
| [AutoTheta](https://www.researchgate.net/publication/294420765_Models_for_optimising_the_theta_method_and_their_relationship_to_state_space_models) | local | fit per series | full history | unrestricted | - | any |
| [Chronos-2](https://github.com/amazon-science/chronos-forecasting) | zero-shot | 120M | 8192 | 1024 | 16 | 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99 |
| [TiRex-2](https://github.com/NX-AI/tirex-2) | zero-shot | 38.4M (univariate), 82.5M (multivariate) | 2048 | any (320 default) | 32 | 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 |
| [Timestral](https://github.com/mistralai/timestral) | zero-shot | 5M, 28M, 123M, 209M | 32,768 | 1024 | 32 | 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99 |
| [TimesFM-3](https://github.com/google-research/timesfm) | zero-shot | 330M | 15,360 | 2048 | 32 | 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 |
| [ci-proto](https://github.com/continuousintelligence/ci) | zero-shot | 167M | 16,384 (2M+ with long checkpoint) | any (320 default) | - | 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 |

The common setting for experiments that every model can cover is:
| Context | Horizon | Quantiles |
| --- | --- | --- |
| 2048 | 320 | 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 |


## fev-bench

`ts_uncertainty.fev_bench` turns every evaluation window of a [fev-bench](https://github.com/autogluon/fev) task into `Sample`s (one per series and target column, the full history as context unless `context_length` is set), with the raw fev values: no normalisation, missing values stay NaN. All modifications happen in the `Injector`; use `relative=True`, since fev series are not on a common scale. Metrics are the task's fev metrics (SQL, MASE, WAPE, WQL); without a modification they equal the official `task.evaluation_summary`.

```python
from ts_uncertainty.fev_bench import load_tasks, evaluate_task, run_benchmark

models = {"tirex2": {"name": "tirex2"}, "seasonalnaive": {"name": "seasonalnaive"}}
res = evaluate_task(models, load_tasks(["hospital"])[0], modify=Injector(shift=True, relative=True, seed=0))
res.summary, res.per_sample              # fev metrics per model / MASE, SQL, coverage per sample
bench = run_benchmark(models, modify=None)  # all 100 tasks
```

`modify` can also return several variants of a sample as `{label: Sample}` (or a list), e.g. a shift-point sweep `lambda s: {sp: inj(s, shift_point=sp, shift_type="trend") for sp in (0.5, 0.7, 0.9)}`. The variants are forecast together and scored separately (column `variant` in `summary` / `per_window` / `per_sample`).

`evaluate_task` / `run_benchmark` show tqdm progress bars (tasks, then series forecast per task; `progress=False` turns them off). Forecasts are made in chunks of `chunk_size=1024` series so the bar moves; keep it a multiple of the models' `batch_size` (256) for results identical to `chunk_size=None`.

`run_benchmark` saves every finished (task, model) to `results/fev_bench/<run_name>/<task>/<model>/` (`summary`, `per_window`, `per_sample` as parquet, `fev_summary.json` as the done marker; `run.json` holds the run's settings). Calling it again with the same `run_name` skips what is done, so a stopped benchmark continues where it stopped, and models or tasks can be added later. Each seeded Injector is reseeded per task from (seed, task name), so a continued run sees exactly the same samples. Changed settings under an existing `run_name` raise an error. One run per experiment:

```python
clean  = run_benchmark(models)                                              # run "clean"
spikes = run_benchmark(models, modify=Injector(spikes=True, relative=True, seed=0), run_name="spikes")

results = load_results()                                   # all saved runs (or load_results(runs=["clean", "spikes"]))
aggregate_runs(results.summary, baseline_model="SeasonalNaive")   # per run x model: SQL / MASE mean, gmean, rel (= 1 - skill), skill, win_rate
compare_to_run(results.summary, reference_run="clean")            # per run x model: gmean error ratio vs. the clean run
```

`m_mean` is the arithmetic mean over tasks, `m_rel` the geometric mean of the error relative to the baseline on each task (the "m (1 - skill)" of fev-bench reports), `m_skill = 1 - m_rel` and `m_win_rate` match `fev.leaderboard`. By default all runs and models are scored on the same tasks (`common_tasks=True`). A run over fewer tasks therefore shrinks the comparison for all runs; select the runs to compare first.

The statistical models are slow on long histories (AutoTheta's fit time grows roughly with length^1.7; one window of `proenfo_gfc12` with 37,734 steps takes > 12 min). Cap their input per model as fev-bench does, e.g. `{"name": "autotheta", "max_context": 1000}`; the samples and the metric scale keep the full history.

Past-only, static and non-numeric covariates are dropped; known numeric covariates are used with `covariates=True`. Missing values are ignored by the injector (scale and fits from the observed values, NaN stays NaN) and by the metrics; only the statsforecast models get a filled copy of their input, the neural models get the NaNs (`fill_missing=None`, auto; `True` / `False` forces it for all models).


## Synthetic Data Generator

Data generation has two steps. First, a **generator** produces a clean series. Then an **`Injector`** perturbs it with noise, spikes and a distribution shift, and adds indicator covariates. The injector works on any series, so the same perturbations can be applied to synthetic, chaotic or real data. This makes it possible to test forecasts and uncertainty estimates under controlled, labelled distribution shifts.

| Step | Class | Module | Produces |
| --- | --- | --- | --- |
| generate | `SyntheticGenerator` | [synthetic.py](src/ts_uncertainty/synthetic.py) | `level + slope * t + seasonal_t`, optional seasonal-phase covariates |
| generate | `ChaoticGenerator` | [chaotic.py](src/ts_uncertainty/chaotic.py) | `level + slope * t + amplitude * x_t`, with `x_t` one coordinate of a dysts chaotic flow; optional dynamics shift |
| generate | `RealSampler` | [real.py](src/ts_uncertainty/real.py) | random window of a real univariate series from a long polars DataFrame, z-normalised with the context statistics |
| perturb | `Injector` | [injection.py](src/ts_uncertainty/injection.py) | shift, noise, spikes, shift/spike indicator covariates |

All of them work on `Sample` objects ([sample.py](src/ts_uncertainty/sample.py)). Each series has length T + H and is split into a context of length T and a forecast target of length H. All parameters are drawn at random for every series.

```python
from ts_uncertainty import Injector, Sample, SyntheticGenerator, stack_samples
from ts_uncertainty.chaotic import ChaoticGenerator

gen = SyntheticGenerator(context_length=96, horizon=24, covariate=True, seed=0)   # or ChaoticGenerator(96, 24, seed=0)
inj = Injector(spikes=True, shift=True, shift_covariate=True, seed=1)

s = inj(next(gen))            # one perturbed series
s.context                     # (T,)
s.target                      # (H,)
s.covariate                   # (T + H, C) or None, columns named in s.covariate_names
s.shift_type, s.shift_point   # e.g. "trend", 114  (None if no shift; start of the first episode)
s.shift_episodes              # e.g. ((114, 120),), (start, end) of each shift episode, end exclusive
s.shift_info                  # magnitude, e.g. {"delta_slope": 0.03}
s.spike_idx                   # indices of spikes in the T + H window
s.season_length               # dominant seasonal period in steps (1 = no season), e.g. for AutoARIMA
s.info                        # source metadata, e.g. {"periods": (24,)} or {"system": "Lorenz", ...}

stream = map(inj, gen)        # endless stream of perturbed series
batch = stack_samples([inj(next(gen)) for _ in range(32)])  # context (B, T), target (B, H), covariate (B, T + H, C) or None, shift_point (B,), shift_mask (B, T + H)

real = inj(Sample.from_series(y, context_length=96))        # any (T + H,) series
real = inj(next(RealSampler(df, context_length=96, horizon=24, seed=0)))  # random window of a real series
```

### SyntheticGenerator

| Option | Default | Description |
| --- | --- | --- |
| `seasonal` | `True` | Adds `n_periods` seasonal patterns, with periods drawn from `periods` (default 7, 12, 24, 52). Each pattern is a random Fourier series with `n_harmonics` terms and a random start phase. `season_length` is the drawn period with the largest amplitude, or 1 with `seasonal=False`. |
| `covariate` | `False` | Returns sin/cos features of the seasonal phase over the full T + H window, so they are also known during the forecast horizon, like calendar features. They give the timing of the season but not its amplitude or shape. Requires `seasonal=True`. |
| `level_range`, `slope_range`, `amplitude_range` | `(-1, 1)`, `(-0.01, 0.01)`, `(0.5, 2)` | Ranges of the constant level, the slope per time step and the seasonal amplitude per period. |

### ChaoticGenerator

Takes one coordinate of a chaotic ODE system from [dysts](https://github.com/williamgilpin/dysts) (Lorenz, Rössler, …, see `DEFAULT_SYSTEMS`), z-normalises it with the context statistics and scales it by `amplitude_range`. The system, the observed coordinate (`dim`), the sampling rate (`pts_per_period_range`) and the initial condition are drawn per series.

Two shifts change the dynamics themselves. They can't be applied to a finished series, so they stay in the generator (`shift=True`, `shift_types`):

| Type | Effect while the shift is active | Magnitude |
| --- | --- | --- |
| `timescale` | the system runs faster or slower | `shift_scale_range` |
| `parameter` | one system parameter is perturbed; the trajectory continues under the new equations | `shift_param_range` (relative) |

The episodes are drawn as for the injector (see below). A sample that already has a dynamics shift keeps it, and the injector adds no second shift.

The flows are aperiodic, so `season_length` is 1. `period_as_season=True` sets it to `round(pts_per_period)`, the dominant period of the spectrum. That is only a quasi-period: the autocorrelation at that lag is mostly low (median ≈ 0.2), but seasonal AutoARIMA still gains a little on some systems.

### RealSampler

Draws random windows of length T + H from real univariate series. The input is a long polars DataFrame with one row per time step (columns `timestamp`, `value`, `series_index`, `series_name`, as written by [data_download.ipynb](notebooks/data_download.ipynb); names configurable). Only the value column is used, there are no covariates.

| Option | Default | Description |
| --- | --- | --- |
| `series` | `None` | Restrict to these series ids; `None` uses all series. |
| `weight` | `"series"` | `"series"` draws every series with equal probability, `"windows"` every valid window, so long series are drawn more often. |
| `normalize` | `"context"` | `"context"` z-normalises the window with the context mean and std, so the series has scale ≈ 1 like the generated ones and the injector defaults fit. `"none"` keeps the raw values. |
| `season`, `season_col` | `timedelta(days=1)`, `None` | `season_length = season / sampling step` per series, so the daily cycle of energy data gives 288 / 96 / 24 steps at 5 / 15 / 60 min. `None` gives 1. `season_col` names an optional column with a season length per series that overrides it. |
| `check_gaps` | `True` | Rejects windows with a gap in the timestamps (step differs from the most common step of the series). Windows with missing values are always rejected. |

Series without a valid window are dropped (`sampler.series_ids` lists the rest). Windows with a constant context are redrawn. `sampler.season_lengths` maps series id to season length. `info` holds `series_index`, `series_name`, `start` (row index), `start_time`, `freq`, and `loc` / `scale` to undo the normalisation (`y * scale + loc`). `sampler.sample(series=0, start=100)` picks a specific window.

### Injector

| Option | Default | Description |
| --- | --- | --- |
| `noise` | `True` | Gaussian observation noise, with std drawn from `noise_std_range`. |
| `noise_region` | `"both"` | Where noise is added: `"both"` (T + H), `"context"` or `"horizon"`. |
| `spikes` | `False` | Each time step gets a spike with probability `spike_prob`. Spike heights are drawn from `spike_magnitude_range` and can be positive or negative. |
| `spike_region` | `"both"` | Where spikes may occur: `"both"` (T + H), `"context"` or `"horizon"`. |
| `spike_period` | `None` | If set, spikes occur every `spike_period` steps from a random phase (over the whole window, so the pattern continues across the forecast start) instead of at random steps. All periodic spikes of a series share one height and sign, so the pattern can be learned from the context. `spike_prob` is then ignored. |
| `shift` | `False` | One abrupt distribution shift at a random change point τ (see below). |
| `shift_covariate` | `False` | Adds shift covariates over T + H (all zeros if the series has no shift). `True` means `"step"`; a string or a list of variants adds one column each, in the given order (see the table below). |
| `relative` | `True` | Multiplies all additive magnitudes (noise std, spike height, level jump, slope change) by the std of the clean context, stored as `info["injection_scale"]`. Use it for unnormalised series of any scale, e.g. `RealSampler(normalize="none")`. Models that standardise with the context then see the same perturbation strength on every series. Scale factors (`shift_scale_range`) are already relative. `inj(sample, relative=True)` overrides it per sample, so one injector can serve normalised and unnormalised sources. |
| `spike_covariate` | `False` | Adds a signed pulse-indicator covariate over T + H that is +1 at upward and −1 at downward spikes (0 elsewhere), like a known event calendar with the event direction. It does not give the spike height. Requires `spikes=True`. |

Indicator covariates are appended after any covariates the source already returned.

| `shift_covariate` variant | Column | Value |
| --- | --- | --- |
| `"step"` | `shift` | 1 while a shift episode is active, 0 elsewhere. It marks when the regime changes, but not the shift type or magnitude. |
| `"ramp"` | `shift_ramp` | (t − start) / (T + H) inside each episode, 0 elsewhere. It grows steadily with the time since the shift started, like the added trend of a `trend` shift, but gives neither direction nor magnitude. |
| `"effect"` | `shift_effect` | The exact signed shift profile (an oracle): δ while active for `level`, δ_slope · (t − start) for `trend` (the added trend itself), log(factor) while active for `noise` / `amplitude`. |

`"step"` and `"ramp"` also mark dynamics shifts from `ChaoticGenerator`; for those `"effect"` falls back to the step. Example: `Injector(shift=True, shift_covariate=["step", "ramp", "effect"])`.

### Distribution Shift

The change point τ is drawn from `shift_position_range`, given as a fraction of T + H (default 0.5–1.0). With the default range, a shift can therefore appear either in the context, where the model can react to it, or only in the forecast horizon, where the model cannot see it and its uncertainty estimates are put to the test. Use `shift_position_range=(T / (T + H), 1.0)` to place shifts only in the horizon.

`shift_region` places a (non-recurring) shift more explicitly. `shift_position_range` is then a fraction of that region:

| `shift_region` | Change point τ | Episode |
| --- | --- | --- |
| `"any"` (default) | in T + H | τ to the end of the window |
| `"horizon"` | in the horizon | τ to the end of the window; never visible in the context |
| `"context"` | in the context | τ to the forecast start; the horizon is back to normal |
| `"both"` | in the context | τ to the end of the window; visible in the context and persists |

With the default range (0.5–1.0), `"horizon"` puts τ in the second half of the horizon; use `shift_position_range=(0.0, 1.0)` to cover all of it. Any region other than `"any"` requires `shift_recurring_prob=0`.

For each series, the injector draws one shift type from `shift_types`:

| Type | Effect while the shift is active | Magnitude |
| --- | --- | --- |
| `level` | level jumps up or down | `shift_level_range` |
| `trend` | slope changes | `shift_slope_range` |
| `noise` | noise std is multiplied by a factor > 1 (always more noise) | `shift_scale_range` |
| `amplitude` | deviation from the linear trend (fitted outside the shift) is multiplied or divided by a factor | `shift_scale_range` |

`noise` multiplies the std of the added noise (drawn from `noise_std_range`) by the factor inside the episodes. With `noise=False`, no noise is added anywhere else, so the episodes get noise with std factor × drawn std and the rest of the series stays clean; likewise an episode outside `noise_region`. `shift_scale_range` must have a lower bound of at least 1. `amplitude` on a series without a periodic or chaotic component has almost no effect. The default magnitude ranges assume the series has a scale of about 1. For other series, use `relative=True`, standardise first, or rescale the shift and spike ranges. Missing values (NaN) are ignored: the context std and the amplitude baseline use the observed values only, spikes land only on observed values, and a missing value stays missing.

`inj(sample, shift_point=0.6, shift_type="level", shift_sign=1)` forces a specific shift on one sample, even with `shift=False`. `shift_sign` fixes the direction: `+1` shifts the level or slope up or multiplies the noise / amplitude by the factor, `-1` shifts down or divides by it; `None` (default) picks the direction at random. A `noise` shift always goes up: `shift_sign=-1` is refused for `shift_type="noise"` and ignored when the noise type is drawn.

#### Recurring Shifts

With probability `shift_recurring_prob` (default 0), a shift is recurring instead of persistent. The shift then has two episodes with the same type and magnitude:

1. The first episode lies entirely inside the context. Its length is drawn from `shift_duration_range`, given as a fraction of T (default 0.1–0.25). The series then returns to normal for at least as long as the episode lasted.
2. The second episode starts at a random step in the horizon and lasts equally long, unless the window ends first.

This tests whether a model learns the shift from the context and expects it again in the horizon. During a `trend` episode, the ramp starts from 0 at each episode start, and the series drops back to its normal path when the episode ends.

For a single sample, `inj(s, recurring=True)` forces a recurring shift and `inj(s, recurring=False)` forces a persistent one. `inj(s, shift_episodes=[(0.1, 0.2), (0.85, 1.0)])` places episodes explicitly as fractions of T + H; they must be sorted and must not overlap. `ChaoticGenerator.sample` takes the same arguments for dynamics shifts.


## Experiments

Each experiment should be done with the synthetic, chaotic generator and on a real time series.
General question: does more context help?

### Noise

#### Univariate case without covariates

Only a single univariate time series.

1. Inject noise only into the forecast horizon. Assumption: models can not detect noise. Never appear in context. Same forecast as without injection, error increase.
2. Inject noise only into the context horizon. Assumption: models will halucinate and predict noise. Uncertainty should increase.
3. Inject noise into context and forecast horizon. Assumption: models should detect noise. Uncertainty should increase due to noise.

### Spikes

#### Univariate case without covariates

Only a single univariate time series.

1. Inject spikes only into the forecast horizon. Assumption: models can not detect spikes. Never appear in context. Same forecast as without injection, error increase.
2. Inject spikes only into the context horizon. Assumption: models will halucinate and predict random spikes. Uncertainty should increase.
3. Inject spikes into context and forecast horizon. (at a defined period). Assumption: models should detect spikes. Uncertainty should increase.
4. Inject spikes into context and forecast horizon. (at random timesteps). Assumption: models can not detect it. Uncertainty should increase.

#### Univariate case with covariates

A single univariate time series with a covariate (1/0) for spikes.

1. Inject spikes only into the forecast horizon. Assumption: models can detect spikes with the covariate. Uncertainty should increase.
2. Inject spikes only into the context horizon. Assumption: models will know there are not spikes due to covariate. Uncertainty should stay same.
3. Inject spikes into context and forecast horizon. (at a defined period). Assumption: models should detect spikes. Uncertainty should increase.
4. Inject spikes into context and forecast horizon. (at random timesteps). Assumption: models will know there are spikes due to covariate. Uncertainty should increase.

### Continous Shift

#### Univariate case without covariates

Only a single univariate time series.

1. Inject shift only into the forecast horizon. Assumption: models can not detect shift. Never appear in context. Same forecast as without injection, error increase.
2. Inject shift only into the context horizon. Assumption: models will halucinate and predict shift which then not appear. Uncertainty should increase.
3. Inject shift into context and forecast horizon. Assumption: models should detect shift. Uncertainty should increase.
4. Inject reccurent shift patterns. Assumption: models should detect shift. Uncertainty should increase.

#### Univariate case with covariates

A single univariate time series with a covariate for shift.

1. Inject shift only into the forecast horizon. Assumption: models can detect shift with the covariate. Uncertainty should increase.
2. Inject shift only into the context horizon. Assumption: models will know there is no shift due to covariate. Uncertainty should increase.
3. Inject shift into context and forecast horizon. Assumption: models should detect shift. Uncertainty should increase.
4. Inject reccurent shift patterns. Assumption: models should detect shift. Uncertainty should increase.

### Other experiments

- add a trend for each timestep on a series. Shows how much context is needed to detect trend (do for up and down trend)
- continously remove context and replace with null values. How much loss of context each model can handle.


### Autoregressive prediction

Check different autoregressive methods + injection of noise, spikes and shift.
How the models will react to this? Quantile collapse or uncertainty increase?

- Median
- Mean
- Autoregressive multi-quantile decoding (Morai 2.0)
- Only xlstm: keep state from previous generation. (or out of scope: fix state of real context and use it as streaming state)

training a new model and add a additional mask for auto regressive values. might also add 2 additional axis for upper and lower quantile.


## Licensing

- Source code written for this project is licensed under the [Apache License 2.0](LICENSE).
- Thesis text, documentation, and figures are licensed under [CC BY 4.0](LICENSE-CC-BY-4.0).
- Parts of the code are adapted from third-party projects. See [NOTICE](NOTICE) for the full
  list of attributions.
- Datasets and pretrained weights are not part of this repository and are subject
  to their own licenses.
