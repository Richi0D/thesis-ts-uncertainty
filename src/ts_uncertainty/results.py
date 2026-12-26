"""Save and load the scores of notebook experiments (outside fev-bench) as polars tables.

A run is stored as

    results/<experiment>/<run>/
        per_sample.parquet   one row per (dataset, model, sample row), metric columns + descriptive columns
        summary.parquet      optional aggregated table (e.g. summarize_scores of the notebook)
        run.json             settings of the run (context length, seed, models, ...) and creation time

Typical use:

    per_sample = scores_frame(
        {"mase": fc_scores_mase_per_sample, "sql": fc_scores_sql_per_sample},  # {metric: {dataset: [(B,) per model]}}
        model_names=list(models),
        columns=grid_columns(n_samples, n_missing=loss_steps, missing_fraction=loss_fraction),
    )
    save_run("dataloss", "T256_seed42", per_sample, settings={"context_length": 256, "seed": 42})

    res = load_runs("dataloss")                                   # all runs, with a `run` column
    plot_scores_per_sample(**model_scores(res.per_sample, "sql", x="missing_fraction", dataset="synthetic"))
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl


def _results_root() -> Path:
    """<repo>/results when the package runs from the repo (editable install), else ./results."""
    repo = Path(__file__).resolve().parents[2]
    return (repo if (repo / "pyproject.toml").exists() else Path.cwd()) / "results"


RESULTS_DIR = _results_root()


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


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(data), indent=2))
    tmp.replace(path)


def _check_name(name: str, what: str) -> str:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"invalid {what} name {name!r}: must be non-empty, without slashes, not starting with '.'")
    return name


# --------------------------------------------------------------------------- building tables


def grid_columns(n_samples: int, sample_name: str = "sample", **per_step: Sequence) -> dict[str, np.ndarray]:
    """Descriptive columns for a sample-major grid: sample i, step k at row i * n_steps + k.

    per_step: one or more arrays of length n_steps (e.g. n_missing=loss_steps,
    missing_fraction=loss_fraction), tiled over the samples; the sample index is repeated.
    Returns {sample_name: (n_samples * n_steps,), **{name: (n_samples * n_steps,)}}.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if not per_step:
        return {sample_name: np.arange(n_samples)}
    steps = {k: np.asarray(v) for k, v in per_step.items()}
    lengths = {len(v) for v in steps.values()}
    if len(lengths) != 1:
        raise ValueError(f"all per-step arrays must have the same length, got {sorted(lengths)}")
    n_steps = lengths.pop()
    return {sample_name: np.repeat(np.arange(n_samples), n_steps), **{k: np.tile(v, n_samples) for k, v in steps.items()}}


def scores_frame(
    scores: Mapping[str, Mapping[str, Sequence[np.ndarray]]],
    model_names: Sequence[str],
    columns: Mapping[str, Sequence] | Callable[[str], Mapping[str, Sequence]] | None = None,
) -> pl.DataFrame:
    """Long table of per-sample scores: one row per (dataset, model, sample row).

    scores: {metric: {dataset: [per-sample scores (B,) per model, in the order of model_names]}},
        e.g. {"mase": fc_scores_mase_per_sample, "sql": fc_scores_sql_per_sample}.
    model_names: model names, e.g. list(models).
    columns: descriptive columns of length B per row (e.g. from grid_columns), the same for every
        dataset; or a function dataset -> columns when datasets differ. None adds only `row`.
    Returns columns dataset, model, row (index within the dataset), the descriptive columns and one
    float64 column per metric.
    """
    if not scores:
        raise ValueError("scores must contain at least one metric")
    metrics = list(scores)
    names = list(model_names)
    datasets = list(scores[metrics[0]])
    for m in metrics:
        if list(scores[m]) != datasets:
            raise ValueError(f"metric {m!r} has datasets {list(scores[m])}, expected {datasets}")

    frames = []
    for ds in datasets:
        cols = columns(ds) if callable(columns) else (columns or {})
        for i, name in enumerate(names):
            values = {}
            for m in metrics:
                per_model = scores[m][ds]
                if len(per_model) != len(names):
                    raise ValueError(f"{m!r} / {ds!r}: {len(per_model)} score arrays but {len(names)} model names")
                values[m] = np.asarray(per_model[i], dtype=np.float64).ravel()  # (B,)
            n = len(values[metrics[0]])
            for k, v in [*values.items(), *cols.items()]:
                if len(v) != n:
                    raise ValueError(f"{ds!r} / {name!r}: column {k!r} has {len(v)} values, expected {n}")
            frames.append(
                pl.DataFrame({"dataset": ds, "model": name, "row": np.arange(n), **{k: np.asarray(v) for k, v in cols.items()}, **values})
            )
    return pl.concat(frames)


def summarize(
    per_sample: pl.DataFrame,
    by: Sequence[str] = ("dataset", "model"),
    metrics: Sequence[str] = ("mase", "sql"),
) -> pl.DataFrame:
    """Mean of each metric per group (NaN scores skipped), plus the number of rows `n`.

    by: grouping columns, e.g. ("dataset", "model", "missing_fraction") for a curve per model.
    metrics: metric columns to average.
    """
    by = list(by)
    missing = [c for c in [*by, *metrics] if c not in per_sample.columns]
    if missing:
        raise ValueError(f"unknown columns {missing}, columns are {per_sample.columns}")
    return (
        per_sample.group_by(by, maintain_order=True)
        .agg(*[pl.col(m).fill_nan(None).mean() for m in metrics], pl.len().alias("n"))
    )


def model_scores(
    per_sample: pl.DataFrame,
    metric: str,
    x: str | None = None,
    model_names: Sequence[str] | None = None,
    **filters,
) -> dict:
    """Arguments for plot_scores_per_sample from a per-sample table.

    metric: score column, e.g. "sql". x: column used as x value per row (e.g. "missing_fraction"),
    None = row index. model_names: models and their order, None = order of appearance.
    filters: column == value conditions, e.g. dataset="synthetic", run="T256_seed42".
    Returns {"scores": [(B,) per model], "model_names": [...], "x": (B,) or None}, so
        plot_scores_per_sample(**model_scores(df, "sql", x="missing_fraction", dataset="real"), ...)
    """
    df = per_sample
    for col, value in filters.items():
        if col not in df.columns:
            raise ValueError(f"unknown filter column {col!r}, columns are {df.columns}")
        df = df.filter(pl.col(col) == value)
    if df.is_empty():
        raise ValueError(f"no rows left after filters {filters}")
    if "run" in df.columns and df["run"].n_unique() > 1:
        raise ValueError(f"rows of several runs {df['run'].unique().to_list()}, filter with run=...")
    if "dataset" in df.columns and df["dataset"].n_unique() > 1:
        raise ValueError(f"rows of several datasets {df['dataset'].unique().to_list()}, filter with dataset=...")
    names = list(model_names) if model_names is not None else df["model"].unique(maintain_order=True).to_list()

    scores, xs = [], None
    for name in names:
        part = df.filter(pl.col("model") == name)
        if part.is_empty():
            raise ValueError(f"no rows for model {name!r}")
        part = part.sort("row") if "row" in part.columns else part
        scores.append(part[metric].to_numpy())
        if x is not None:
            x_m = part[x].to_numpy()
            if xs is not None and not np.array_equal(xs, x_m):
                raise ValueError(f"model {name!r} has different {x!r} values than {names[0]!r}")
            xs = x_m
    return {"scores": scores, "model_names": names, "x": xs}


_LATEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


_FONT_SIZES = ("tiny", "scriptsize", "footnotesize", "small", "normalsize", "large")


def _latex_escape(text) -> str:
    return "".join(_LATEX_ESCAPES.get(c, c) for c in str(text))


def latex_table(
    table: pl.DataFrame,
    row: str,
    column: str,
    value: str,
    group: str | None = None,
    columns: Sequence[str] | None = None,
    row_title: str | None = None,
    row_format: Callable[[object], str] = str,
    decimals: int = 2,
    best: str | Mapping[object, str | None] | None = "min",
    caption: str | None = None,
    short_caption: str | None = None,
    label: str | None = None,
    font_size: str | None = None,
    row_stretch: float | None = None,
) -> str:
    """LaTeX (booktabs) table of one value per (row, column), e.g. mean SQL per missing fraction x model.

    table: long table with one row per (group, row, column), e.g. from summarize.
    row / column / value: columns giving the table rows, the table columns and the cell values.
    group: optional column whose values split the rows into blocks, each under a header row
        (e.g. "dataset"); blocks and rows keep the order of their first appearance in `table`.
    columns: table columns and their order, None = order of appearance.
    row_title: header of the row column, default `row`.
    row_format: formats a row value for the first column (LaTeX, not escaped), e.g.
        lambda p: f"{p:.0f}\\,\\%".
    best: "min" or "max" marks the best value of each row in bold (ties all bold), None marks none.
        A mapping {row value: "min" / "max" / None} sets it per row, e.g. for rows of different metrics;
        rows not in it are not marked.
    font_size: LaTeX size command for the table, e.g. "small" or "footnotesize"; None keeps the text size.
    row_stretch: \\arraystretch for the table, e.g. 0.9 for tighter rows; None keeps LaTeX's 1.0.
        Both apply only inside this table.
    Missing or NaN cells are shown as "--". Returns the table as a string, ready for \\input.
    """
    for b in best.values() if isinstance(best, Mapping) else [best]:
        if b not in ("min", "max", None):
            raise ValueError(f"best must be 'min', 'max' or None, got {b!r}")
    if row_stretch is not None and row_stretch <= 0:
        raise ValueError(f"row_stretch must be > 0, got {row_stretch}")
    if font_size is not None and font_size not in _FONT_SIZES:
        raise ValueError(f"font_size must be one of {_FONT_SIZES}, got {font_size!r}")
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")
    keys = [c for c in (group, row, column) if c is not None]
    missing = [c for c in [*keys, value] if c not in table.columns]
    if missing:
        raise ValueError(f"unknown columns {missing}, columns are {table.columns}")
    if table.select(keys).is_duplicated().any():
        raise ValueError(f"several values per {tuple(keys)}, aggregate first (e.g. with summarize)")
    cols = list(columns) if columns is not None else table[column].unique(maintain_order=True).to_list()

    cells = {tuple(k): v for *k, v in table.select(*keys, value).iter_rows()}
    groups = table[group].unique(maintain_order=True).to_list() if group is not None else [None]

    def fmt(v, is_best: bool) -> str:
        if v is None or not np.isfinite(v):
            return "--"
        text = f"{v:.{decimals}f}"
        return rf"\textbf{{{text}}}" if is_best else text

    lines = [r"\begin{table}[htbp]", "\t" + r"\centering"]
    if caption is not None:
        short = f"[{short_caption}]" if short_caption is not None else ""
        lines.append("\t" + rf"\caption{short}{{{caption}}}")
    if label is not None:
        lines.append("\t" + rf"\label{{{label}}}")
    if font_size is not None:  # after the caption, so only the tabular is resized
        lines.append("\t" + rf"\{font_size}")
    if row_stretch is not None:
        lines.append("\t" + rf"\renewcommand{{\arraystretch}}{{{row_stretch:g}}}")
    lines += [
        "\t" + rf"\begin{{tabular}}{{l{'r' * len(cols)}}}",
        "\t\t" + r"\toprule",
        "\t\t" + " & ".join([_latex_escape(row_title or row), *map(_latex_escape, cols)]) + r" \\",
    ]
    for g in groups:
        lines.append("\t\t" + r"\midrule")
        if g is not None:
            lines.append("\t\t" + rf"\multicolumn{{{len(cols) + 1}}}{{l}}{{\emph{{{_latex_escape(g)}}}}} \\")
        rows = table.filter(pl.col(group) == g) if g is not None else table
        for r in rows[row].unique(maintain_order=True).to_list():
            vals = [cells.get((g, r, c) if g is not None else (r, c)) for c in cols]
            finite = [v for v in vals if v is not None and np.isfinite(v)]
            row_best = best.get(r) if isinstance(best, Mapping) else best
            target = (min if row_best == "min" else max)(finite) if row_best and finite else None
            rounded = None if target is None else round(target, decimals)
            marks = [v is not None and rounded is not None and np.isfinite(v) and round(v, decimals) == rounded for v in vals]
            lines.append("\t\t" + " & ".join([row_format(r), *(fmt(v, m) for v, m in zip(vals, marks))]) + r" \\")
    lines += ["\t\t" + r"\bottomrule", "\t" + r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- saving / loading


@dataclass
class ExperimentResult:
    per_sample: pl.DataFrame   # one row per (run, dataset, model, sample row)
    summary: pl.DataFrame | None  # saved summaries of the runs (with a `run` column), None if none saved
    settings: dict[str, dict]     # run -> settings from run.json


def save_run(
    experiment: str,
    run: str,
    per_sample: pl.DataFrame,
    summary: pl.DataFrame | None = None,
    settings: Mapping | None = None,
    results_dir: str | Path = RESULTS_DIR,
    overwrite: bool = False,
) -> Path:
    """Write one run to results_dir/<experiment>/<run>/ and return that folder.

    settings: anything JSON-able that describes the run (context length, seed, model configs, ...).
    overwrite: replace an existing run; otherwise a run that exists raises FileExistsError.
    """
    run_dir = Path(results_dir) / _check_name(experiment, "experiment") / _check_name(run, "run")
    if (run_dir / "run.json").exists() and not overwrite:
        raise FileExistsError(f"run {run_dir} exists, pass overwrite=True to replace it")
    if "run" in per_sample.columns:
        raise ValueError("per_sample must not have a `run` column, it is added when loading")
    run_dir.mkdir(parents=True, exist_ok=True)
    per_sample.write_parquet(run_dir / "per_sample.parquet")
    if summary is not None:
        summary.write_parquet(run_dir / "summary.parquet")
    elif (run_dir / "summary.parquet").exists():
        (run_dir / "summary.parquet").unlink()  # stale summary of the replaced run
    _write_json(run_dir / "run.json", {"settings": dict(settings or {}), "created": datetime.now(timezone.utc).isoformat()})  # last: marks the run as complete
    return run_dir


def list_runs(experiment: str, results_dir: str | Path = RESULTS_DIR) -> list[str]:
    """Names of the complete runs (with run.json) of an experiment, sorted."""
    exp_dir = Path(results_dir) / _check_name(experiment, "experiment")
    return sorted(p.parent.name for p in exp_dir.glob("*/run.json"))


def load_runs(
    experiment: str,
    runs: str | Sequence[str] | None = None,
    results_dir: str | Path = RESULTS_DIR,
) -> ExperimentResult:
    """Read saved runs of an experiment back, with a `run` column in front.

    runs: one run, several, or None for all complete runs.
    """
    available = list_runs(experiment, results_dir)
    if runs is None:
        runs = available
    elif isinstance(runs, str):
        runs = [runs]
    missing = [r for r in runs if r not in available]
    if missing:
        raise FileNotFoundError(f"runs {missing} not found for experiment {experiment!r}, available: {available}")
    if not runs:
        raise FileNotFoundError(f"no saved runs for experiment {experiment!r} in {results_dir}")

    exp_dir = Path(results_dir) / experiment
    per_sample, summaries, settings = [], [], {}
    for r in runs:
        run_dir = exp_dir / r
        settings[r] = json.loads((run_dir / "run.json").read_text())["settings"]
        per_sample.append(pl.read_parquet(run_dir / "per_sample.parquet").select(pl.lit(r).alias("run"), pl.all()))
        if (run_dir / "summary.parquet").exists():
            summaries.append(pl.read_parquet(run_dir / "summary.parquet").select(pl.lit(r).alias("run"), pl.all()))
    return ExperimentResult(
        per_sample=pl.concat(per_sample, how="diagonal_relaxed"),
        summary=pl.concat(summaries, how="diagonal_relaxed") if summaries else None,
        settings=settings,
    )
