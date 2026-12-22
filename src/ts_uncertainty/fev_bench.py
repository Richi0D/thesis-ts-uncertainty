"""fev-bench tasks as Samples, with optional modifications (Injector), evaluated with ForecastModel.

Every evaluation window of an fev Task becomes one list of Samples: one Sample per
(series, target column), so multivariate tasks are forecast univariately, one target at a time.
A Sample's context is the full history up to the cutoff (only the last `context_length` steps if set),
its target is the horizon, and `info` holds where it came from (task, window, item_id,
target_column, cutoff). The values are the raw fev values (no normalisation, missing values stay
NaN): every modification is left to `modify`, e.g. an Injector. fev series are not on a common
scale, so use `Injector(..., relative=True)` to make the injected magnitudes relative to the
context std of each series.

    tasks = load_tasks(["hospital", "ETT_1H"])
    windows = task_to_windows(tasks[0])                      # list[FevWindow]
    s = windows[0].samples[0]                                # a Sample, like from RealSampler

    models = {"tirex2": {"name": "tirex2"}, "seasonalnaive": {"name": "seasonalnaive"}}
    inj = Injector(shift=True, shift_types=("trend",), relative=True, seed=0)
    res = evaluate_task(models, tasks[0], modify=inj)        # TaskResult
    res.summary                                              # fev-bench metrics per model
    res.per_sample                                           # MASE / SQL / coverage per Sample

    # several modifications per sample: return {label: Sample}, scored per label ("variant")
    sweep = lambda s: {sp: inj(s, shift_point=sp, shift_type="trend") for sp in (0.5, 0.7, 0.9)}
    res = evaluate_task(models, tasks[0], modify=sweep, run_name="trend_sweep")

    bench = run_benchmark(models, load_tasks(), modify=inj)  # all 100 fev-bench tasks
    fev.leaderboard(bench.fev_summaries, baseline_model="seasonalnaive")

Metrics: the task's own fev metrics (eval_metric + extra_metrics, e.g. SQL, MASE, WAPE, WQL)
are computed with fev's metric classes, on the raw values and with fev's
aggregation (per window over all series, then averaged over windows). Without a modification
they equal `task.evaluation_summary` of the same forecasts, i.e. the official fev-bench numbers.
With a modification the ground truth is the modified target, and the scale of MASE / SQL comes
from the clean history (`scale_from="clean"`), so an injection in the context doesn't change the
denominator. `per_sample` holds the same scaled errors per Sample (from `metrics.py`, scale from
the Sample's context, not the full history; null where that scale is undefined or zero).

What a Sample doesn't carry is left out: past-only dynamic covariates, static covariates and
non-numeric known covariates. Known numeric covariates are only used with `covariates=True`.
Missing values stay NaN in the Samples and are ignored everywhere: by the Injector (its scale
and fits use the observed values only, a missing value stays missing) and by the metrics. Only
the model input of models that can't handle NaN gets a filled copy (forward, then backward fill):
by default (`fill_missing=None`) only the statsforecast models (NEEDS_FILLED_INPUT); the neural
models get the NaNs as they are and treat them as missing.
"""

import functools
import inspect
import json
import re
import time
import warnings
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import fev
import numpy as np
import polars as pl
from fev.metrics import get_metric
from tqdm.auto import tqdm

from ts_uncertainty.forecasting import STAT_MODELS, ForecastModel, QuantileForecast
from ts_uncertainty.metrics import seasonal_scale
from ts_uncertainty.sample import Sample


def _results_root() -> Path:
    """<repo>/results when the package runs from the repo (editable install), else ./results."""
    repo = Path(__file__).resolve().parents[2]
    return (repo if (repo / "pyproject.toml").exists() else Path.cwd()) / "results"


RESULTS_DIR = _results_root() / "fev_bench"
FEV_BENCH_URL = "https://raw.githubusercontent.com/autogluon/fev/main/benchmarks/fev_bench/tasks.yaml"
FEV_BENCH_MINI_URL = "https://raw.githubusercontent.com/autogluon/fev/main/benchmarks/fev_bench/tasks_mini.yaml"
FEV_BENCH_EXAMPLE_URL = "https://raw.githubusercontent.com/autogluon/fev/main/benchmarks/example/tasks.yaml"
SCALE_FROM = ("clean", "modified")
# Models whose input conversion stacks the contexts, so one forecast call needs equal context lengths.
EQUAL_CONTEXT_MODELS = ("timestral",)
# Models that don't support NaN in their input (statsforecast: AutoTheta fails to fit, AutoARIMA
# fails on NaN covariates, SeasonalNaive repeats a NaN). Chronos-2, TiRex-2, Timestral, TimesFM-3
# and ci-proto forecast fine with NaNs in context and covariates.
NEEDS_FILLED_INPUT = tuple(STAT_MODELS)

# One modified Sample, or several variants of it: a list (labels 0..K-1) or {label: Sample}.
Modification = Callable[[Sample], Sample | Sequence[Sample] | Mapping[object, Sample]]


def load_tasks(names: Sequence[str] | None = None, source: str = FEV_BENCH_URL) -> list[fev.Task]:
    """fev Tasks of a benchmark YAML (URL or path), by default fev-bench (100 tasks).

    names: keep only these task names (Task.task_name, = dataset_config unless set), in this order.
    """
    tasks = fev.Benchmark.from_yaml(source).tasks
    if names is None:
        return tasks
    by_name = {t.task_name: t for t in tasks}
    if missing := [n for n in names if n not in by_name]:
        raise ValueError(f"unknown task names {missing}, available: {sorted(by_name)}")
    return [by_name[n] for n in names]


@dataclass
class FevWindow:
    """One evaluation window of a task as Samples.

    samples: one per (item, target column), item-major (all targets of item 0, then item 1, ...),
        raw fev values (NaN where missing), ready for ForecastModel.forecast or an Injector.
    past:    per sample, the full history before the cutoff (L_i,), of which the context is the
        last T steps; fev scales MASE / SQL with it.
    item_ids, target_columns: the N items and D target columns, len(samples) == N * D.
    """

    task_name: str
    window: int
    cutoff: int | str
    samples: list[Sample]
    past: list[np.ndarray] = field(repr=False)
    item_ids: list[str] = field(repr=False)
    target_columns: list[str]


def task_to_windows(
    task: fev.Task,
    context_length: int | None = None,
    covariates: bool = False,
    windows: Sequence[int] | None = None,
    progress: bool = False,
) -> list[FevWindow]:
    """Convert the evaluation windows of `task` (all, or the given indices) to Samples.

    progress: show a tqdm progress bar over the windows.

    context_length: keep only the last T steps of the history as context; None (default) keeps the
        full history, each model then cuts it to its own maximum context. fev's MASE / SQL scale
        always uses the full history.
    covariates: add the task's numeric known dynamic columns as Sample.covariate (T + H, C),
        raw like the target (NaN where missing).
    """
    if context_length is not None and context_length < 1:
        raise ValueError(f"context_length must be >= 1 or None, got {context_length}")
    indices = range(task.num_windows) if windows is None else windows
    if any(not 0 <= i < task.num_windows for i in indices):
        raise ValueError(f"window indices must be in [0, {task.num_windows}), got {list(indices)}")
    return [
        window_to_samples(task, i, context_length=context_length, covariates=covariates)
        for i in tqdm(indices, desc=f"{task.task_name}: samples", unit="window", disable=not progress, leave=False)
    ]


def window_to_samples(
    task: fev.Task,
    window: int,
    context_length: int | None = None,
    covariates: bool = False,
) -> FevWindow:
    """Convert one evaluation window of `task` to Samples, see task_to_windows."""
    fev_window = task.get_window(window)
    past_ds, future_ds = fev_window.get_input_data()
    truth_ds = fev_window.get_ground_truth()
    past = pl.from_arrow(past_ds.data.table)
    future = pl.from_arrow(future_ds.data.table)
    truth = pl.from_arrow(truth_ds.data.table)
    id_col, targets = task.id_column, task.target_columns
    if not (past[id_col].to_list() == future[id_col].to_list() == truth[id_col].to_list()):
        raise RuntimeError("fev returned past / future / ground truth in a different item order")

    cov_cols = _numeric_list_columns(future, task.known_dynamic_columns) if covariates else []
    samples, raw_past = [], []
    for i, item_id in enumerate(past[id_col].to_list()):
        cov = None
        if cov_cols:
            cov = np.stack(  # (L + H, C)
                [np.concatenate([_row(past, c, i), _row(future, c, i)]) for c in cov_cols], axis=1
            )
        for col in targets:
            history = _row(past, col, i)  # (L,)
            y_true = _row(truth, col, i)  # (H,)
            T = len(history) if context_length is None else min(context_length, len(history))
            samples.append(
                Sample.from_series(
                    np.concatenate([history[-T:], y_true]),
                    context_length=T,
                    covariate=None if cov is None else cov[len(history) - T :].astype(np.float32),
                    covariate_names=cov_cols,
                    season_length=task.seasonality,
                    task=task.task_name,
                    window=window,
                    cutoff=fev_window.cutoff,
                    item_id=str(item_id),
                    target_column=col,
                    n_missing_context=int(np.isnan(history[-T:]).sum()),
                )
            )
            raw_past.append(history)
    return FevWindow(
        task_name=task.task_name,
        window=window,
        cutoff=fev_window.cutoff,
        samples=samples,
        past=raw_past,
        item_ids=[str(x) for x in past[id_col].to_list()],
        target_columns=list(targets),
    )


@dataclass
class TaskResult:
    """Evaluation of several models on one task.

    summary:      one row per (variant, model): task, run, variant, model, test_error
                  (= task.eval_metric), every fev metric of the task averaged over windows,
                  inference_time_s (all variants together), n_samples (per variant).
    per_window:   the fev metrics per (variant, model, window).
    per_sample:   one row per (variant, model, window, sample): item_id, target_column, mase, sql,
                  coverage_80 (share of the horizon inside q0.1–q0.9, if both levels exist),
                  shift_type, shift_point, context_length.
    fev_summaries: dicts in the format of task.evaluation_summary, for fev.leaderboard.
    variant is the label of the modification (key / index of what modify returned), None when
    modify returns a single Sample or is None.
    windows:      the clean FevWindows.
    modified:     per window, {variant: Samples the models saw}.
    forecasts:    model -> per window {variant: QuantileForecast} (raw units, rows in the order of
                  modified[w][variant]), if keep_forecasts; None otherwise.
    """

    summary: pl.DataFrame
    per_window: pl.DataFrame
    per_sample: pl.DataFrame
    fev_summaries: list[dict]
    windows: list[FevWindow] = field(repr=False)
    modified: list[dict[object, list[Sample]]] = field(repr=False)
    forecasts: dict[str, list[dict[object, QuantileForecast]]] | None = field(default=None, repr=False)


def evaluate_task(
    models: Mapping[str, ForecastModel | Mapping],
    task: fev.Task,
    modify: Modification | None = None,
    context_length: int | None = None,
    covariates: bool = False,
    windows: Sequence[int] | None = None,
    scale_from: str = "clean",
    fill_missing: bool | None = None,
    keep_forecasts: bool = False,
    run_name: str | None = None,
    chunk_size: int | None = 1024,
    progress: bool = True,
    _leave: bool = True,
    **forecast_kwargs,
) -> TaskResult:
    """Forecast every window of `task` with every model and score it with the task's fev metrics.

    models: name -> ForecastModel, or name -> ForecastModel kwargs (loaded here, once).
    modify: applied to every clean sample before forecasting, e.g. an Injector (must keep NaNs
        for missing values, as the Injector does). It returns one Sample, or several variants of
        it as a list or {label: Sample} (same labels for every sample), e.g.
            lambda s: {sp: inj(s, shift_point=sp, shift_type="trend") for sp in shift_points}
        Every variant is scored on its own (column "variant"); the variants of one window are
        forecast in one call per model.
        Reproducibility: every seeded Injector used by modify (modify itself, or one a lambda /
        functools.partial refers to) gets a fresh rng from (its seed, task name) before the task
        (see reseed_for_task), so a task's modified samples depend only on the seed and the task,
        not on which tasks ran before. All samples are modified before any model runs.
    scale_from: history that scales MASE / SQL: "clean" (before modify) or "modified".
    fill_missing: fill NaNs of the context / covariates in the model input, see forecast_samples;
        None (default) only for the models in NEEDS_FILLED_INPUT, True / False for every model.
    run_name: label of the modification in the outputs (column "run" / extra_info), default
        "clean" without modify, else the class name of modify.
    windows, context_length, covariates: see task_to_windows.
    chunk_size: series per forecast call (the progress bar moves per chunk). Every series is
        forecast on its own, but neural models on GPU give slightly different numbers depending
        on which series share a forward pass; keep chunk_size a multiple of the models'
        batch_size (default 256) and the batches, so the results, are identical to chunk_size=None.
        None = one call per window and model, needed for cross-series options such as
        Chronos-2's cross_learning=True.
    progress: tqdm progress bars: converting the windows, then one bar per model (counted in
        series over all windows and variants; postfix = current window).
    forecast_kwargs: passed to every ForecastModel.forecast call.
    """
    models = _load_models(models)
    prep = _prepare_task(task, modify, run_name, context_length, covariates, windows, progress)
    parts = {
        name: _evaluate_model(
            prep, name, model, scale_from, fill_missing, chunk_size, keep_forecasts, progress, _leave, forecast_kwargs
        )
        for name, model in models.items()
    }
    return TaskResult(
        summary=pl.concat([p.summary for p in parts.values()], how="diagonal_relaxed"),
        per_window=pl.concat([p.per_window for p in parts.values()], how="diagonal_relaxed"),
        per_sample=pl.concat([p.per_sample for p in parts.values()], how="diagonal_relaxed"),
        fev_summaries=[s for p in parts.values() for s in p.fev_summaries],
        windows=prep.windows,
        modified=prep.modified,
        forecasts={name: p.forecasts for name, p in parts.items()} if keep_forecasts else None,
    )


@dataclass
class _PreparedTask:
    """A task's clean and modified samples, shared by all models."""

    task: fev.Task
    run: str
    metrics: list
    windows: list[FevWindow]
    modified: list[dict[object, list[Sample]]]  # per window {variant: samples}
    context_length: int | None
    covariates: bool


@dataclass
class _ModelResult:
    """Scores of one model on one task (the unit that run_benchmark saves)."""

    summary: pl.DataFrame
    per_window: pl.DataFrame
    per_sample: pl.DataFrame
    fev_summaries: list[dict]
    forecasts: list[dict[object, QuantileForecast]] | None = None


def _prepare_task(task, modify, run_name, context_length, covariates, windows, progress) -> _PreparedTask:
    reseed_for_task(modify, task.task_name)
    fev_windows = task_to_windows(task, context_length, covariates, windows, progress=progress)
    return _PreparedTask(
        task=task,
        run=run_name or ("clean" if modify is None else type(modify).__name__),
        metrics=[get_metric(m) for m in [task.eval_metric, *task.extra_metrics]],
        windows=fev_windows,
        modified=[_apply_modify(modify, w.samples) for w in fev_windows],
        context_length=context_length,
        covariates=covariates,
    )


def _evaluate_model(
    prep: _PreparedTask, name, model: ForecastModel, scale_from, fill_missing, chunk_size, keep_forecasts,
    progress, leave, forecast_kwargs,
) -> _ModelResult:
    """Forecast and score all windows and variants of a prepared task with one model."""
    task, run = prep.task, prep.run
    if scale_from not in SCALE_FROM:
        raise ValueError(f"scale_from must be one of {SCALE_FROM}, got {scale_from!r}")
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 or None, got {chunk_size}")
    levels = model.quantile_levels or model.native_quantile_levels
    if missing := [q for q in task.quantile_levels if not np.isclose(levels, q).any()]:
        raise ValueError(f"model {name} has no quantile levels {missing} that task {task.task_name} needs")

    n_series = sum(len(s) for variants in prep.modified for s in variants.values())
    bar = tqdm(total=n_series, desc=f"{task.task_name}: {name}", unit="series", disable=not progress, leave=leave)
    window_rows, sample_rows, forecasts = [], [], []
    inference_time = 0.0
    for w, variants in zip(prep.windows, prep.modified):
        bar.set_postfix(window=w.window)
        batch = [s for samples in variants.values() for s in samples]  # all variants, variant-major
        B = len(w.samples)
        step = chunk_size or len(batch)
        parts = []
        for i in range(0, len(batch), step):
            chunk = batch[i : i + step]
            start = time.perf_counter()
            parts.append(forecast_samples(model, chunk, fill_missing=fill_missing, **forecast_kwargs))
            inference_time += time.perf_counter() - start
            bar.update(len(chunk))
        fc_all = _concat_forecasts(parts)
        fcs = {label: _take(fc_all, slice(k * B, (k + 1) * B)) for k, label in enumerate(variants)}
        if keep_forecasts:
            forecasts.append(fcs)
        for label, samples in variants.items():
            scores = _fev_scores(task, w, samples, fcs[label], prep.metrics, scale_from)
            window_rows.append(
                {"task": task.task_name, "run": run, "variant": label, "model": name, "window": w.window, **scores}
            )
            sample_rows.append(_sample_scores(task, w, samples, fcs[label], scale_from, run, name, label))
    bar.close()

    keys = ("task", "run", "variant", "model")
    per_window = pl.DataFrame(window_rows, strict=False)
    metric_cols = [c for c in per_window.columns if c not in (*keys, "window")]
    n_samples = sum(len(w.samples) for w in prep.windows)  # per variant
    summary = (
        per_window.group_by(*keys, maintain_order=True)
        .agg(pl.col(metric_cols).mean())
        .with_columns(
            test_error=pl.col(prep.metrics[0].name),
            inference_time_s=pl.lit(inference_time),
            n_samples=pl.lit(n_samples),
        )
        .select(*keys, "test_error", *metric_cols, "inference_time_s", "n_samples")
    )
    fev_summaries = [
        {
            "model_name": row["model"],
            **task.to_dict(),
            "test_error": row["test_error"],
            "training_time_s": None,
            "inference_time_s": row["inference_time_s"],
            "num_forecasts": n_samples,
            "dataset_fingerprint": getattr(task, "_dataset_fingerprint", None),
            "trained_on_this_dataset": False,
            "fev_version": fev.__version__,
            **{c: row[c] for c in metric_cols},
            "run": run,
            "variant": row["variant"],
            "context_length": prep.context_length,
            "covariates": prep.covariates,
        }
        for row in summary.iter_rows(named=True)
    ]
    return _ModelResult(
        summary=summary,
        per_window=per_window,
        per_sample=pl.concat(sample_rows, how="diagonal_relaxed"),
        fev_summaries=fev_summaries,
        forecasts=forecasts if keep_forecasts else None,
    )


@dataclass
class BenchmarkResult:
    """Scores of several tasks (and runs); summary / per_window / per_sample are concatenated.

    tasks: task name -> TaskResult, only with keep_task_results (tasks computed in this call).
    failed: "task" or "task / model" -> error message.
    """

    summary: pl.DataFrame
    per_window: pl.DataFrame
    per_sample: pl.DataFrame
    fev_summaries: list[dict]
    tasks: dict[str, TaskResult] = field(default_factory=dict, repr=False)
    failed: dict[str, str] = field(default_factory=dict)


def run_benchmark(
    models: Mapping[str, ForecastModel | Mapping],
    tasks: Iterable[fev.Task] | None = None,
    modify: Modification | None = None,
    run_name: str | None = None,
    output_dir: str | Path | None = RESULTS_DIR,
    skip_errors: bool = False,
    keep_task_results: bool = False,
    progress: bool = True,
    context_length: int | None = None,
    covariates: bool = False,
    windows: Sequence[int] | None = None,
    scale_from: str = "clean",
    fill_missing: bool | None = None,
    chunk_size: int | None = 1024,
    **forecast_kwargs,
) -> BenchmarkResult:
    """Evaluate every model on every task (default: all fev-bench tasks), saving and resuming.

    Tasks are the outer loop (a task's samples are built once and shared by all models), models
    the inner one. With output_dir, every finished (task, model) is written to
        output_dir / run_name / task / model / {summary, per_window, per_sample}.parquet
    plus fev_summary.json (written last, marks the unit as done); run.json holds the run's
    settings and model configs, task.json the task definition. Calling run_benchmark again with
    the same run_name skips the finished units and computes only the missing ones: stop it at any
    time and call it again to continue, or add models / tasks later. Because each Injector is
    reseeded per task (see evaluate_task), the continued run sees exactly the same samples.
    A unit that failed (skip_errors=True) is not marked done and is retried on the next call.
    Changed settings under an existing run_name raise a ValueError: use a new run_name.

    run_name: label of the run (experiment), e.g. "clean", "spikes_horizon", "trend_sweep";
        required with output_dir unless modify is None (then "clean").
    output_dir: folder of all runs (default RESULTS_DIR = <repo>/results/fev_bench); None keeps
        everything in memory only.
    skip_errors: record a failing task / model in `failed` and go on instead of raising.
    keep_task_results: keep each TaskResult computed in this call (with all Samples; memory-heavy).
    progress: a progress bar over the tasks, plus the bars of the current task.
    The returned BenchmarkResult holds all units of the run, the loaded and the newly computed.
    Other arguments: see evaluate_task.
    """
    tasks = load_tasks() if tasks is None else list(tasks)
    if output_dir is not None and run_name is None:
        if modify is not None:
            raise ValueError("give each saved run a clear run_name, e.g. run_name='spikes_horizon'")
        run_name = "clean"
    run = run_name or ("clean" if modify is None else type(modify).__name__)
    settings = {
        "run_name": run,
        "modify": describe_modification(modify),
        "context_length": context_length,
        "covariates": covariates,
        "windows": None if windows is None else list(windows),
        "scale_from": scale_from,
        "fill_missing": fill_missing,
        "chunk_size": chunk_size,
        "forecast_kwargs": forecast_kwargs,
    }
    model_configs = {name: _model_config(m) for name, m in models.items()}
    run_dir = None
    if output_dir is not None:
        run_dir = Path(output_dir) / _slug(run)
        _check_run_config(run_dir, settings, model_configs)
        if modify is not None and any(getattr(o, "seed", None) is None for o in _seeded_objects(modify)):
            warnings.warn("modify uses an unseeded rng: a resumed run will see different samples", stacklevel=2)

    loaded: dict[str, ForecastModel] = {}

    def get_model(name):  # load each model once, only when a task still needs it
        if name not in loaded:
            m = models[name]
            loaded[name] = m if isinstance(m, ForecastModel) else _load_models({name: m})[name]
        return loaded[name]

    units, task_results, failed = [], {}, {}
    task_bar = tqdm(tasks, desc=f"benchmark {run}", unit="task", disable=not progress)
    for task in task_bar:
        task_bar.set_postfix(task=task.task_name, failed=len(failed))
        task_dir = None if run_dir is None else run_dir / _slug(task.task_name)
        pending = list(models)
        if task_dir is not None:
            _check_task_config(task_dir, task)
            done = [name for name in models if (task_dir / _slug(name) / "fev_summary.json").exists()]
            units += [_read_unit(task_dir / _slug(name)) for name in done]
            pending = [name for name in models if name not in done]
        if not pending:
            continue
        try:
            prep = _prepare_task(task, modify, run, context_length, covariates, windows, progress)
        except Exception as e:
            if not skip_errors:
                raise
            failed[task.task_name] = f"{type(e).__name__}: {e}"
            tqdm.write(f"{task.task_name} failed: {failed[task.task_name]}")
            continue
        new = {}
        for name in pending:
            try:
                res = _evaluate_model(
                    prep, name, get_model(name), scale_from, fill_missing, chunk_size, False, progress, False,
                    forecast_kwargs,
                )
            except Exception as e:
                if not skip_errors:
                    raise
                failed[f"{task.task_name} / {name}"] = f"{type(e).__name__}: {e}"
                tqdm.write(f"{task.task_name} / {name} failed: {failed[f'{task.task_name} / {name}']}")
                continue
            if task_dir is not None:
                _write_unit(task_dir / _slug(name), res)
            units.append(res)
            new[name] = res
        if keep_task_results and new:
            task_results[task.task_name] = TaskResult(
                summary=pl.concat([r.summary for r in new.values()], how="diagonal_relaxed"),
                per_window=pl.concat([r.per_window for r in new.values()], how="diagonal_relaxed"),
                per_sample=pl.concat([r.per_sample for r in new.values()], how="diagonal_relaxed"),
                fev_summaries=[s for r in new.values() for s in r.fev_summaries],
                windows=prep.windows,
                modified=prep.modified,
            )
    task_bar.close()
    return _combine_units(units, tasks=task_results, failed=failed)


def load_results(path: str | Path = RESULTS_DIR, runs: Sequence[str] | None = None) -> BenchmarkResult:
    """Read saved results back: one run folder, or the folder of all runs (default RESULTS_DIR).

    runs: only these run names (folder names below path). Feed .summary to aggregate_runs /
    compare_to_run. Only finished units (with fev_summary.json) are read.
    """
    path = Path(path)
    markers = sorted(path.glob("**/fev_summary.json"))
    if runs is not None:
        keep = {_slug(r) for r in runs}
        markers = [m for m in markers if m.relative_to(path).parts[0] in keep]
    return _combine_units([_read_unit(m.parent) for m in markers])


def reseed_for_task(modify: Modification | None, task_name: str) -> None:
    """Give every seeded rng that modify uses a fresh Generator from (seed, task name).

    Finds objects with a numpy Generator `rng` and a `seed` attribute (e.g. Injector): modify
    itself, a bound method's object, functools.partial arguments, closure variables and the
    globals a function / lambda refers to. Unseeded ones (seed None) are left as they are.
    """
    for obj in _seeded_objects(modify):
        if obj.seed is not None:
            obj.rng = np.random.default_rng([int(obj.seed), zlib.crc32(task_name.encode())])


def describe_modification(modify: Modification | None) -> dict | None:
    """JSON description of modify: its source (or type) and the settings of its Injectors."""
    if modify is None:
        return None
    try:
        source = inspect.getsource(modify).strip()
    except (OSError, TypeError):
        source = type(modify).__name__
    objects = [
        {"type": type(o).__name__, **{k: _jsonable(v) for k, v in vars(o).items() if k != "rng"}}
        for o in _seeded_objects(modify)
    ]
    return {"source": source, "objects": objects}


def _seeded_objects(modify, depth: int = 3) -> list:
    found, seen = [], set()

    def visit(obj, d):
        if obj is None or d < 0 or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(getattr(obj, "rng", None), np.random.Generator) and hasattr(obj, "seed"):
            found.append(obj)
            return
        if isinstance(obj, functools.partial):
            for x in (obj.func, *obj.args, *obj.keywords.values()):
                visit(x, d - 1)
        if hasattr(obj, "__self__"):  # bound method
            visit(obj.__self__, d - 1)
        code = getattr(obj, "__code__", None)
        if code is not None:
            for cell in getattr(obj, "__closure__", None) or ():
                try:
                    visit(cell.cell_contents, d - 1)
                except ValueError:  # empty cell
                    pass
            globals_ = getattr(obj, "__globals__", {})
            for n in code.co_names:
                if n in globals_:
                    visit(globals_[n], d - 1)

    visit(modify, depth)
    return found


def _model_config(m: ForecastModel | Mapping) -> dict:
    if isinstance(m, ForecastModel):
        return {
            "name": m.name,
            "size": m.size,
            "checkpoint": m.checkpoint,
            "quantile_levels": m.quantile_levels,
            "season_length": m.season_length,
            "batch_size": m.batch_size,
            "max_context": m.max_context,
        }
    return dict(m)


def _jsonable(x):
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return repr(x)


def _normalized(x):
    return json.loads(json.dumps(_jsonable(x)))


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(data), indent=2))
    tmp.replace(path)


def _check_run_config(run_dir: Path, settings: dict, model_configs: dict) -> None:
    """Write run.json, or check that it matches an existing one (new models are added)."""
    path = run_dir / "run.json"
    settings, model_configs = _normalized(settings), _normalized(model_configs)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["settings"] != settings:
            diff = {k: (saved["settings"].get(k), v) for k, v in settings.items() if saved["settings"].get(k) != v}
            raise ValueError(
                f"run {run_dir.name!r} exists with other settings (saved, now): {diff}; use a new run_name"
            )
        for name, cfg in model_configs.items():
            if name in saved["models"] and saved["models"][name] != cfg:
                raise ValueError(
                    f"model {name!r} of run {run_dir.name!r} was saved with {saved['models'][name]}, now {cfg}; "
                    "use another model name or run_name"
                )
        model_configs = {**saved["models"], **model_configs}
        created = saved.get("created")
    else:
        created = datetime.now().isoformat(timespec="seconds")
    _write_json(path, {"settings": settings, "models": model_configs, "created": created, "fev_version": fev.__version__})


def _check_task_config(task_dir: Path, task: fev.Task) -> None:
    path = task_dir / "task.json"
    config = _normalized(task.to_dict())
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f"task {task.task_name!r} in {task_dir.parent} was saved with another definition")
    else:
        _write_json(path, config)


def _write_unit(unit_dir: Path, res: _ModelResult) -> None:
    unit_dir.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "per_window", "per_sample"):
        tmp = unit_dir / f"{name}.parquet.tmp"
        getattr(res, name).write_parquet(tmp)
        tmp.replace(unit_dir / f"{name}.parquet")
    _write_json(unit_dir / "fev_summary.json", res.fev_summaries)  # last: marks the unit as done


def _read_unit(unit_dir: Path) -> _ModelResult:
    return _ModelResult(
        summary=pl.read_parquet(unit_dir / "summary.parquet"),
        per_window=pl.read_parquet(unit_dir / "per_window.parquet"),
        per_sample=pl.read_parquet(unit_dir / "per_sample.parquet"),
        fev_summaries=json.loads((unit_dir / "fev_summary.json").read_text()),
    )


def _combine_units(units: Sequence[_ModelResult], **kwargs) -> BenchmarkResult:
    def cat(attr):
        frames = [getattr(u, attr) for u in units]
        return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()

    return BenchmarkResult(
        summary=cat("summary"),
        per_window=cat("per_window"),
        per_sample=cat("per_sample"),
        fev_summaries=[s for u in units for s in u.fev_summaries],
        **kwargs,
    )


def _slug(name: str) -> str:
    """Folder name for a run / task / model name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "_"


RUN_KEYS = ("run", "variant", "model")


def aggregate_runs(
    summary: pl.DataFrame,
    baseline_model: str | None = None,
    metrics: Sequence[str] = ("SQL", "MASE"),
    common_tasks: bool = True,
    min_relative_error: float = 1e-2,
    max_relative_error: float = 100.0,
) -> pl.DataFrame:
    """One total score per (run, variant, model) over all tasks of a run, for each metric.

    summary: BenchmarkResult.summary / TaskResult.summary, or several of them concatenated
        (pl.concat(..., how="diagonal_relaxed")), e.g. one run per experiment: clean, spikes, ...
    Columns per metric m (all lower = better, except skill and win_rate):
        m_mean      arithmetic mean over tasks (as ci-proto reports SQL on fev-bench)
        m_gmean     geometric mean over tasks
        m_rel       geometric mean of m / m of baseline_model on the same task and run, each ratio
                    clipped to [min_relative_error, max_relative_error] = "m (1 - skill)" as in the
                    Timestral report; 0.8 = 20 % lower error than the baseline on a typical task
        m_skill     1 - m_rel, fev's skill score (fev.leaderboard)
        m_win_rate  share of pairwise (task, other model) comparisons won within the run, ties 1/2
    m_rel / m_skill only with baseline_model (which then must be among the models of each run).
    common_tasks: score every (run, variant, model) on the same tasks, those where all of them
        have a result (a task that failed for one model or run is dropped everywhere), so runs and
        models stay comparable. n_tasks says how many tasks went in.
    """
    missing = [m for m in metrics if m not in summary.columns]
    if missing:
        raise ValueError(f"metrics {missing} not in summary, available: {summary.columns}")
    df = summary.select("task", *RUN_KEYS, *metrics).filter(
        pl.all_horizontal(pl.col(m).is_not_null() & pl.col(m).is_not_nan() for m in metrics)
    )
    if common_tasks:
        n_groups = df.select(RUN_KEYS).unique().height
        complete = df.group_by("task").agg(n=pl.struct(RUN_KEYS).n_unique()).filter(pl.col("n") == n_groups)
        df = df.filter(pl.col("task").is_in(complete["task"].implode()))

    rel_cols = []
    if baseline_model is not None:
        base = df.filter(pl.col("model") == baseline_model)
        if base.is_empty():
            raise ValueError(f"baseline_model {baseline_model!r} not in the summary models {df['model'].unique().to_list()}")
        base = base.select("task", "run", "variant", *[pl.col(m).alias(f"_{m}_base") for m in metrics])
        df = df.join(base, on=["task", "run", "variant"], how="inner", nulls_equal=True)
        df = df.with_columns(
            (pl.col(m) / pl.col(f"_{m}_base")).clip(min_relative_error, max_relative_error).alias(f"_{m}_rel")
            for m in metrics
        )
        rel_cols = [f"_{m}_rel" for m in metrics]

    def gmean(c):
        return pl.col(c).log().mean().exp()

    aggs = [pl.col("task").n_unique().alias("n_tasks")]
    for m in metrics:
        aggs += [pl.col(m).mean().alias(f"{m}_mean"), gmean(m).alias(f"{m}_gmean")]
        if rel_cols:
            aggs += [gmean(f"_{m}_rel").alias(f"{m}_rel"), (1 - gmean(f"_{m}_rel")).alias(f"{m}_skill")]
    out = df.group_by(RUN_KEYS, maintain_order=True).agg(aggs)

    # win rate per (run, variant): tasks x models matrix of (relative) errors, complete tasks only
    win_rows = []
    for (run, variant), part in df.group_by("run", "variant", maintain_order=True):
        models = part["model"].unique(maintain_order=True).to_list()
        row = {"run": run, "variant": variant}
        for m in metrics:
            value = f"_{m}_rel" if rel_cols else m
            wide = part.pivot(on="model", index="task", values=value).drop_nulls()
            errors = wide.select(models).to_numpy()  # (n_tasks, n_models)
            row[m] = dict(zip(models, _win_rate(errors)))
        for model in models:
            win_rows.append(
                {"run": run, "variant": variant, "model": model, **{f"{m}_win_rate": row[m][model] for m in metrics}}
            )
    wins = pl.DataFrame(win_rows, strict=False).with_columns(pl.col("variant").cast(out.schema["variant"]))
    out = out.join(wins, on=list(RUN_KEYS), how="left", nulls_equal=True)
    cols = ["n_tasks"] + [f"{m}_{k}" for m in metrics for k in ("mean", "gmean", "rel", "skill", "win_rate")]
    return out.select(*RUN_KEYS, *[c for c in cols if c in out.columns])


def compare_to_run(
    summary: pl.DataFrame,
    reference_run: str = "clean",
    metrics: Sequence[str] = ("SQL", "MASE"),
) -> pl.DataFrame:
    """How much each run (experiment) changes a model's error compared to reference_run.

    For every (run, variant, model): over the tasks both runs have, the geometric mean of
    m / m of the same model and task in reference_run (m_ratio: 1.25 = 25 % higher error than
    without the modification on a typical task) and the change of the arithmetic mean
    (m_mean_diff = mean(m) - mean(m in reference_run)). The reference run has variant None.
    """
    df = summary.select("task", *RUN_KEYS, *metrics)
    ref = df.filter(pl.col("run") == reference_run)
    if ref.is_empty():
        raise ValueError(f"reference_run {reference_run!r} not in the runs {df['run'].unique().to_list()}")
    if ref["variant"].is_not_null().any():
        raise ValueError("reference_run must have a single variant (modify returning one Sample, or None)")
    ref = ref.select("task", "model", *[pl.col(m).alias(f"_{m}_ref") for m in metrics])
    df = df.join(ref, on=["task", "model"], how="inner")
    aggs = [pl.col("task").n_unique().alias("n_tasks")]
    for m in metrics:
        aggs += [
            (pl.col(m) / pl.col(f"_{m}_ref")).log().mean().exp().alias(f"{m}_ratio"),
            (pl.col(m).mean() - pl.col(f"_{m}_ref").mean()).alias(f"{m}_mean_diff"),
        ]
    return df.group_by(RUN_KEYS, maintain_order=True).agg(aggs)


def _win_rate(errors: np.ndarray) -> np.ndarray:
    """(n_models,) share of pairwise wins (lower error) over tasks and other models, ties 1/2 (as fev)."""
    if errors.shape[1] < 2 or errors.shape[0] == 0:
        return np.full(errors.shape[1], np.nan)
    a, b = errors[:, :, None], errors[:, None, :]
    wins = (a < b).mean(0) + 0.5 * (a == b).mean(0)  # (n_models, n_models)
    np.fill_diagonal(wins, np.nan)
    return np.nanmean(wins, axis=1)


def forecast_samples(
    model: ForecastModel, samples: Sequence[Sample], fill_missing: bool | None = None, **kwargs
) -> QuantileForecast:
    """model.forecast(samples); models that need equal context lengths get one call per length.

    fill_missing: give the model a copy of each sample with NaNs in the context and covariates
        filled (forward, then backward; all-NaN -> 0). The samples themselves are not changed.
        None fills only for models in NEEDS_FILLED_INPUT (the statsforecast models).
    The returned QuantileForecast keeps the sample order; its context and target are those of
    the samples (NaN where missing), the context cut to the common tail (shortest T).
    """
    originals = samples
    if fill_missing is None:
        fill_missing = model.name in NEEDS_FILLED_INPUT
    if fill_missing:
        samples = [_fill_sample(s) for s in samples]
    fc = _forecast_grouped(model, samples, **kwargs)
    T = fc.context.shape[1]
    return replace(
        fc,
        context=np.stack([s.context[-T:] for s in originals]),
        target=np.stack([s.target for s in originals]),
    )


def _fill_sample(s: Sample) -> Sample:
    """Copy of s with NaNs in context and covariates filled, or s itself without NaNs."""
    cov_missing = s.covariate is not None and np.isnan(s.covariate).any()
    if not (np.isnan(s.context).any() or cov_missing):
        return s
    covariate = s.covariate
    if cov_missing:
        covariate = np.stack([_fill(c) for c in s.covariate.T], axis=1).astype(np.float32)
    return replace(s, context=_fill(s.context).astype(np.float32), covariate=covariate)


def _forecast_grouped(model: ForecastModel, samples: Sequence[Sample], **kwargs) -> QuantileForecast:
    lengths = np.array([len(s.context) for s in samples])
    if model.name not in EQUAL_CONTEXT_MODELS or len(np.unique(lengths)) == 1:
        return model.forecast(samples, **kwargs)
    parts = {
        T: (idx := np.flatnonzero(lengths == T), model.forecast([samples[i] for i in idx], **kwargs))
        for T in np.unique(lengths)
    }
    first = next(iter(parts.values()))[1]
    quantiles = np.empty((len(samples), *first.quantiles.shape[1:]), dtype=np.float32)  # (B, Q, H)
    for idx, fc in parts.values():
        quantiles[idx] = fc.quantiles
    T = int(lengths.min())
    return QuantileForecast(
        model=first.model,
        quantiles=quantiles,
        quantile_levels=first.quantile_levels,
        context=np.stack([s.context[-T:] for s in samples]),
        target=np.stack([s.target for s in samples]),
        season_length=np.array([s.season_length for s in samples]),
    )


def _apply_modify(modify: Modification | None, samples: list[Sample]) -> dict[object, list[Sample]]:
    """{variant label: modified samples}; {None: samples} without modify or for one Sample each."""
    if modify is None:
        return {None: samples}
    outs = [modify(s) for s in samples]
    if all(isinstance(o, Sample) for o in outs):
        return {None: outs}
    as_dicts = [dict(o) if isinstance(o, Mapping) else dict(enumerate(o)) for o in outs]
    labels = list(as_dicts[0])
    if not labels:
        raise ValueError("modify returned no variants")
    if any(list(d) != labels for d in as_dicts):
        raise ValueError("modify must return the same variant labels (in the same order) for every sample")
    if any(not isinstance(x, Sample) for d in as_dicts for x in d.values()):
        raise ValueError("modify must return a Sample, a list of Samples or {label: Sample}")
    return {label: [d[label] for d in as_dicts] for label in labels}


def _concat_forecasts(parts: Sequence[QuantileForecast]) -> QuantileForecast:
    """Forecasts of consecutive chunks of series as one; context cut to the common tail."""
    if len(parts) == 1:
        return parts[0]
    T = min(p.context.shape[1] for p in parts)
    seasons = [p.season_length for p in parts]
    return replace(
        parts[0],
        quantiles=np.concatenate([p.quantiles for p in parts]),  # (B, Q, H)
        context=np.concatenate([p.context[:, -T:] for p in parts]),  # (B, T)
        target=np.concatenate([p.target for p in parts]),  # (B, H)
        season_length=None if any(x is None for x in seasons) else np.concatenate(seasons),
    )


def _take(fc: QuantileForecast, idx: slice) -> QuantileForecast:
    """The forecasts of a subset of the series."""
    return replace(
        fc,
        quantiles=fc.quantiles[idx],
        context=fc.context[idx],
        target=fc.target[idx],
        season_length=None if fc.season_length is None else fc.season_length[idx],
    )


def _load_models(models: Mapping[str, ForecastModel | Mapping]) -> dict[str, ForecastModel]:
    loaded = {}
    for name, m in models.items():
        if not isinstance(m, ForecastModel):
            print(f"Loading model: {name}")
            m = ForecastModel(**m)
        loaded[name] = m
    return loaded


def _fev_scores(task, w: FevWindow, samples, fc: QuantileForecast, metrics, scale_from) -> dict[str, float]:
    """fev metrics of one window: y_true (N, H, D), q_pred (N, H, D, Q), ragged y_past."""
    N, D = len(w.item_ids), len(w.target_columns)
    y_true = np.stack([s.target for s in samples])  # (B, H)
    y_pred = fc.median  # (B, H)
    if task.quantile_levels:
        q = np.stack([fc.quantile(level) for level in task.quantile_levels], axis=-1)  # (B, H, Q)
    else:  # point-forecast task: fev expects an empty quantile axis
        q = np.empty((*y_pred.shape, 0))  # (B, H, 0)

    past = w.past
    if scale_from == "modified":  # history with its last T steps replaced by the modified context
        past = [
            np.concatenate([p[: len(p) - len(s.context)], s.context])
            for p, s in zip(w.past, samples)
        ]
    # samples are item-major: sample b = item b // D, target column b % D
    lengths = np.array([len(p) for p in past]).reshape(N, D)
    if (lengths != lengths[:, :1]).any():
        raise RuntimeError("target columns of one item have histories of different length")
    y_past = np.concatenate([np.stack(past[i * D : (i + 1) * D], axis=1) for i in range(N)])  # (sum L, D)

    def items_first(x):  # (B, H, ...) -> (N, H, D, ...)
        return np.moveaxis(x.reshape(N, D, *x.shape[1:]), 1, 2).astype(np.float64)

    scores = {}
    for metric in metrics:
        scores |= metric.compute_scores(
            y_true=items_first(y_true),
            y_pred=items_first(y_pred),
            y_past=y_past.astype(np.float64),
            y_past_lengths=lengths[:, 0],
            q_pred=items_first(q),
            seasonality=task.seasonality,
            quantile_levels=list(task.quantile_levels),
        )
    return scores


def _sample_scores(task, w: FevWindow, samples, fc: QuantileForecast, scale_from, run, model, variant) -> pl.DataFrame:
    """Per-sample MASE / SQL (metrics.py conventions, scale from the sample's context) and coverage."""
    contexts = [c.context for c in (w.samples if scale_from == "clean" else samples)]
    scale = np.array([seasonal_scale(c[:, None], s.season_length)[0] for c, s in zip(contexts, samples)])  # (B,)
    y = np.stack([s.target for s in samples])  # (B, H)
    levels = fc.quantile_levels
    diff = y[:, None, :] - fc.quantiles  # (B, Q, H)
    ql = 2.0 * np.maximum(levels[None, :, None] * diff, (levels[None, :, None] - 1) * diff).mean(axis=1)  # (B, H)
    cols = {
        "task": task.task_name,
        "run": run,
        "variant": [variant] * len(samples),
        "model": model,
        "window": w.window,
        "item_id": [s.info["item_id"] for s in samples],
        "target_column": [s.info["target_column"] for s in samples],
        "mase": _scaled_or_null(np.nanmean(np.abs(y - fc.median), axis=1), scale),
        "sql": _scaled_or_null(np.nanmean(ql, axis=1), scale),
    }
    if np.isclose(levels, 0.1).any() and np.isclose(levels, 0.9).any():
        lo, hi = fc.interval(0.8)
        inside = np.where(np.isnan(y), np.nan, (y >= lo) & (y <= hi))
        cols["coverage_80"] = np.nanmean(inside, axis=1)
    cols |= {
        "shift_type": [s.shift_type for s in samples],
        "shift_point": [-1 if s.shift_point is None else s.shift_point for s in samples],
        "context_length": [len(s.context) for s in samples],
    }
    return pl.DataFrame(cols, strict=False)


def _scaled_or_null(err: np.ndarray, scale: np.ndarray) -> list[float | None]:
    """err / scale per sample, None (null) where the scale is undefined or zero (excluded, as in fev)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = err / scale  # (B,)
    return [float(v) if np.isfinite(v) else None for v in x]


def _row(df: pl.DataFrame, col: str, i: int) -> np.ndarray:
    """Row i of a list column as float64 (nulls -> NaN)."""
    return df[col][i].cast(pl.Float64).fill_null(np.nan).to_numpy()


def _numeric_list_columns(df: pl.DataFrame, columns: Sequence[str]) -> list[str]:
    """The given list columns with a numeric or boolean inner type (others can't be covariates)."""
    keep = []
    for c in columns:
        inner = df.schema[c].inner
        if inner.is_numeric() or inner == pl.Boolean:
            keep.append(c)
    return keep


def _fill(x: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs, then backward-fill the leading ones; all-NaN -> zeros."""
    x = np.asarray(x, dtype=np.float64)
    missing = np.isnan(x)
    if not missing.any():
        return x
    if missing.all():
        return np.zeros_like(x)
    idx = np.where(missing, 0, np.arange(len(x)))
    np.maximum.accumulate(idx, out=idx)
    out = x[idx]
    first = int(np.argmax(~missing))
    out[:first] = x[first]
    return out
