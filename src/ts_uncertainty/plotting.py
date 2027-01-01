"""Plotting utilities (Altair)."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import altair as alt
import numpy as np
import polars as pl

from ts_uncertainty.sample import Sample

if TYPE_CHECKING:
    from ts_uncertainty.forecasting import QuantileForecast

# categorical slots in fixed order, colour follows the entity
SERIES_COLORS = {"context": "#2a78d6", "target": "#eb6834", "forecast": "#8a4fd1", "spike": "#1baf7a"}
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRIDLINE = "#e1e0d9"
MUTED = "#8a8984"
# categorical slots for models, assigned in the order the models are given
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a4fd1", "#d6a32a", "#d1497a", "#3fb6c4", "#52514e"]


def plot_sample(
    sample: Sample,
    title: str | None = None,
    width: int = 640,
    height: int = 260,
    show_covariate: bool = True,
    prediction=None,
    quantiles: Sequence[float] | None = None,
    coverages: Sequence[float] | None = None,
    variate: int = 0,
    y_domain: tuple[float, float] | None = None,
    x_range: tuple[int | None, int | None] | None = None,
    zoom: bool | alt.Parameter = False,
) -> alt.VConcatChart | alt.LayerChart:
    """Plot context, forecast target, spikes, forecast start and shift point of one sample.

    If the sample has a covariate and show_covariate is True, each covariate feature is
    drawn in its own small panel below the series, sharing the time axis.

    Optionally overlays a forecast: a point forecast as a line, or a quantile forecast as
    its median line plus central prediction intervals (q, 1 - q) as nested bands.

    Args:
        prediction: numpy array or torch tensor. With quantiles, a quantile forecast of
            shape (V, Q, H) or (Q, H); without, a point forecast of shape (V, H) or (H,).
            H may differ from the sample's horizon: a longer forecast extends the x-axis
            past the known target values.
        quantiles: the Q quantile levels of prediction (must contain 0.5), or None for a
            point forecast.
        coverages: central-interval coverages to shade, e.g. (0.5, 0.8); 0.8 = band q0.1–q0.9. Each c needs
            (1 - c) / 2 and (1 + c) / 2 in quantiles. None draws every symmetric pair.
        variate: which variate of a (V, Q, H) or (V, H) prediction to plot.
        y_domain: fixed (min, max) of the main panel's value axis, e.g. to give several
            charts the same scale; None fits it to the data. Covariate panels keep their own.
        x_range: (start, end) time steps to show, both inclusive; None for an end means the
            start / end of the series. E.g. (len(sample.context), None) shows only the horizon,
            (len(sample.context) - 100, None) also the last 100 context steps. Without
            y_domain the value axis fits the visible window. None shows everything.
        zoom: True makes the chart pannable (drag) and zoomable (scroll wheel), double-click
            resets. An alt.selection_interval(bind="scales") passed here is used instead, so
            charts given the same one zoom together (see plot_forecasts).
    """
    context_length = len(sample.context)
    y = np.concatenate([sample.context, sample.target])
    df = pl.DataFrame({"t": np.arange(len(y)), "value": y}).with_columns(
        segment=pl.when(pl.col("t") < context_length).then(pl.lit("context")).otherwise(pl.lit("target")),
        spike=pl.col("t").is_in(sample.spike_idx.tolist()),
    )

    bands = []
    if prediction is not None:
        forecast, bands = _forecast_frame(prediction, quantiles, coverages, variate, context_length)
        # full join: a forecast longer than the sample's horizon extends past the known values
        df = (
            df.join(forecast, on="t", how="full", coalesce=True)
            .with_columns(pl.col("segment").fill_null("target"), pl.col("spike").fill_null(False))
            .sort("t")
        )
    # NaN -> null: Vega-Lite leaves nulls out (gaps in lines, ignored by the axis), NaN breaks the scale
    df = df.with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))

    x_min, x_max = _resolve_x_range(x_range, df["t"].max())  # max past len(y) - 1 if the forecast is longer
    df = df.filter(pl.col("t").is_between(x_min, x_max))
    x = alt.X("t:Q", title="time step", scale=alt.Scale(domain=[x_min, x_max], nice=False, zero=False))
    series = ["context", "target"] + (["forecast"] if prediction is not None else [])
    series += ["spike"] if len(sample.spike_idx) else []
    color = alt.Color(
        "segment:N",
        title=None,
        scale=alt.Scale(domain=series, range=[SERIES_COLORS[s] for s in series]),
        legend=alt.Legend(orient="top", direction="horizontal", symbolType="stroke"),
    )
    base = alt.Chart(df).encode(x=x)
    # one y scale for every layer of the main panel: with a fixed y_domain, layers without it
    # (e.g. wide forecast bands) would otherwise widen the shared axis again
    # zero=False keeps a zoomed / windowed axis from being stretched to include 0
    fit_window = x_range is not None or zoom is not False
    y_scale = (
        alt.Scale(domain=list(y_domain), nice=False, zero=False)
        if y_domain
        else (alt.Scale(zero=False) if fit_window else alt.Undefined)
    )

    def y_enc(field: str, **kwargs) -> alt.Y:
        return alt.Y(f"{field}:Q", scale=y_scale, **kwargs)

    # clip: marks outside a fixed y_domain (or zoomed out of view) are cut at the panel edge instead of spilling out
    clip = y_domain is not None or zoom is not False
    lines = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round", clip=clip).encode(
        y=y_enc("value", title="value"), color=color
    )
    spikes = (
        base.transform_filter(alt.datum.spike)
        .transform_calculate(segment="'spike'")
        .mark_point(filled=True, size=80, stroke=SURFACE, strokeWidth=2, opacity=1, clip=clip)
        .encode(y=y_enc("value"), color=color)
    )

    # crosshair: nearest time step under the pointer
    hover = alt.selection_point(fields=["t"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    tooltip = [
        alt.Tooltip("t:Q", title="t"),
        alt.Tooltip("segment:N", title="segment"),
        alt.Tooltip("value:Q", title="value", format=".3f"),
        alt.Tooltip("spike:N", title="spike"),
    ]
    if prediction is not None:
        tooltip.append(alt.Tooltip("median:Q", title="forecast" if quantiles is None else "median", format=".3f"))
        if bands:
            # only the widest band, all of them would flood the tooltip
            c = bands[0]
            tooltip += [
                alt.Tooltip(f"lo{c}:Q", title=f"q{(100 - c) / 200:g}", format=".3f"),
                alt.Tooltip(f"hi{c}:Q", title=f"q{(100 + c) / 200:g}", format=".3f"),
            ]
    hit_targets = base.mark_point(size=400, opacity=0, clip=clip).encode(y=y_enc("value"), tooltip=tooltip).add_params(hover)
    if zoom is True:
        zoom = alt.selection_interval(bind="scales")
    if zoom is not False:
        hit_targets = hit_targets.add_params(zoom)
    crosshair = base.mark_rule(color=MUTED, strokeWidth=1).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    hover_dot = (
        base.mark_point(filled=True, size=80, stroke=SURFACE, strokeWidth=2, opacity=1, clip=clip)
        .encode(y=y_enc("value"), color=color)
        .transform_filter(hover)
    )

    events = [{"t": context_length - 0.5, "label": "forecast start", "color": TEXT_SECONDARY}]
    for start, end in sample.shift_episodes:
        events.append({"t": start - 0.5, "label": f"shift: {sample.shift_type}", "color": TEXT_PRIMARY})
        if end < len(y):
            events.append({"t": end - 0.5, "label": "shift end", "color": TEXT_PRIMARY})
    # only events inside the shown window; stack labels so neighbouring events don't collide
    events_df = (
        pl.DataFrame(events)
        .filter(pl.col("t").is_between(x_min, x_max))
        .with_columns(y=4 + 14 * pl.int_range(pl.len()))
    )
    event_rules, event_labels = [], []
    if len(events_df):
        # clip: with zoom, events panned out of view are cut at the panel edge
        event_rules = [
            alt.Chart(events_df)
            .mark_rule(strokeWidth=1.5, clip=True)
            .encode(x="t:Q", color=alt.Color("color:N", scale=None), tooltip=[alt.Tooltip("label:N", title="event")])
        ]
        event_labels = [
            alt.Chart(events_df)
            .mark_text(align="left", baseline="top", dx=4, fontSize=11, clip=True)
            .encode(x="t:Q", y=alt.Y("y:Q", scale=None), text="label:N", color=alt.Color("color:N", scale=None))
        ]

    subtitle = []
    if sample.info.get("system"):
        subtitle.append(f"system: {sample.info['system']}")
    if sample.info.get("series_name"):
        subtitle.append(f"series: {sample.info['series_name']}")
    if sample.info.get("periods"):
        subtitle.append("periods: " + ", ".join(str(p) for p in sample.info["periods"]))
    if sample.season_length > 1:
        subtitle.append(f"season: {sample.season_length}")
    if sample.shift_episodes:
        spans = ", ".join(f"{start}" if end == len(y) else f"{start}–{end - 1}" for start, end in sample.shift_episodes)
        subtitle.append(f"{sample.shift_type} shift at t = {spans}")
    if len(sample.spike_idx):
        subtitle.append(f"{len(sample.spike_idx)} spikes")

    band_layers, median_line = [], []
    if prediction is not None:
        forecast_base = base.transform_filter("isValid(datum.median)")
        # nested bands, widest first; per-band opacity so the innermost stacks to 0.5
        band_opacity = 1 - 0.5 ** (1 / len(bands)) if bands else 0
        band_layers = [
            forecast_base.mark_area(color=SERIES_COLORS["forecast"], opacity=band_opacity, clip=clip).encode(
                y=y_enc(f"lo{c}"), y2=f"hi{c}:Q"
            )
            for c in bands
        ]
        median_line = [
            forecast_base.transform_calculate(segment="'forecast'")
            .mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round", clip=clip)
            .encode(y=y_enc("median"), color=color)
        ]

    # spikes below the line so the line runs into the dot instead of stopping at its ring;
    # bands below the series, median above the target so it stays visible where they overlap
    main = alt.layer(
        *event_rules, *band_layers, spikes, lines, *median_line, crosshair, hover_dot, hit_targets, *event_labels
    ).properties(width=width, height=height)

    chart = main
    if show_covariate and sample.covariate is not None:
        # shared x: covariate panels follow the main panel when it is zoomed
        chart = alt.vconcat(main, _covariate_panels(sample, x, width, x_min, x_max), spacing=12).resolve_scale(
            x="shared"
        )

    return _style(
        chart.properties(
            title=alt.Title(
                title or "Sample",
                subtitle=" · ".join(subtitle) if subtitle else alt.Undefined,
                anchor="start",
            )
        )
    )


def plot_forecasts(
    sample: Sample,
    forecasts: Mapping[str, "QuantileForecast"],
    index: int,
    exclude_from_y: Sequence[str] = (),
    width: int = 1000,
    height: int = 200,
    pad: float = 0.05,
    x_range: tuple[int | None, int | None] | None = None,
    zoom: bool = False,
    title: str | None = None,
) -> alt.TopLevelMixin:
    """Stack one panel per model, each showing sample with that model's forecast of it.

    All panels share one y-range, taken from the sample and every forecast except those
    named in exclude_from_y (e.g. a model whose wide bands would squash the others),
    restricted to the time steps in x_range.

    Args:
        sample: the series that was forecast, i.e. samples[index].
        forecasts: model name -> QuantileForecast over the batch that contains sample.
        index: position of sample in that batch.
        pad: margin added above and below the y-range, as a fraction of its span.
        x_range: (start, end) time steps to show, inclusive, None ends open; e.g.
            (len(sample.context), None) shows only the horizon. See plot_sample.
        zoom: pan (drag) and zoom (scroll) all panels together, double-click resets. The
            y-range stays the one fitted to x_range, so prefer x_range to look at a part.
        title: overall title above the panels (left-aligned); each panel keeps its model name.
    """
    context_length = len(sample.context)
    series = np.concatenate([sample.context, sample.target])  # (T + H,)
    quantiles = {name: np.asarray(fc.quantiles[index]) for name, fc in forecasts.items()}  # (Q, H_fc)
    last = max([len(series) - 1] + [context_length + q.shape[-1] - 1 for q in quantiles.values()])
    x_min, x_max = _resolve_x_range(x_range, last)

    def window(values: np.ndarray, start: int) -> np.ndarray:
        """values (..., N) at time steps start..start + N - 1, cut to [x_min, x_max]."""
        return values[..., max(x_min - start, 0) : max(x_max - start + 1, 0)].ravel()

    vals = [window(series, 0)] + [window(q, context_length) for name, q in quantiles.items() if name not in exclude_from_y]
    finite = np.concatenate([v[np.isfinite(v)] for v in vals])  # missing values don't count
    if finite.size:
        lo, hi = float(finite.min()), float(finite.max())
        margin = pad * (hi - lo)
        y_domain = (lo - margin, hi + margin) if hi > lo else (lo - 1.0, hi + 1.0)
    else:
        y_domain = None  # nothing finite to plot: let Altair choose the axis

    # one shared param: zooming one panel zooms all of them
    zoom_param = alt.selection_interval(bind="scales", name="zoom") if zoom else False
    charts = []
    for name, fc in forecasts.items():
        c = plot_sample(
            sample,
            prediction=fc.quantiles[index],  # (Q, H)
            quantiles=fc.quantile_levels,
            title=name,
            width=width,
            height=height,
            y_domain=y_domain,
            x_range=(x_min, x_max),
            zoom=zoom_param,
        )
        c.config = alt.Undefined  # styling is applied once to the concatenation
        charts.append(c)
    chart = alt.concat(*charts, columns=1, spacing=24)
    if title is not None:
        chart = chart.properties(title=alt.Title(title, anchor="start"))
    return _style(chart)


def plot_scores_per_sample(
    scores: Sequence[np.ndarray],
    model_names: Sequence[str],
    x: Sequence[float] | None = None,
    x_title: str = "sample",
    y_title: str = "MASE",
    x_format: str | None = None,
    forecast_start: float | None = None,
    log_y: bool = False,
    y_domain: tuple[float, float] | None = None,
    title: str | None = None,
    width: int = 800,
    height: int = 300,
) -> alt.TopLevelMixin:
    """One line per model of its per-sample score, coloured by model.

    Samples with the same x value (e.g. several series injected at the same shift point) are
    averaged, so each line shows the mean score per x over all samples.

    Args:
        scores: one array of per-sample scores (B,) per model, in the order of model_names
            (e.g. scores_mase_per_sample from evaluate_models_on_samples).
        model_names: model names, e.g. list(models.keys()).
        x: x value per sample (B,) (e.g. the shift time step of each sample), may repeat;
            defaults to the sample index.
        x_format: d3 format of the x axis labels and tooltip, e.g. ".0%" for fractions in [0, 1]
            shown as percentages; None keeps Altair's default.
        forecast_start: x value of the beginning of the horizon (in the units of x), marked
            with a vertical line like in plot_sample; None draws no line.
        log_y: logarithmic y axis (scores must be > 0).
        y_domain: fixed (min, max) of the y axis; lines outside it are cut at the panel edge.
            None fits the axis to the data. With log_y, min must be > 0.
    """
    if y_domain is not None and (y_domain[0] >= y_domain[1] or (log_y and y_domain[0] <= 0)):
        raise ValueError(f"invalid y_domain {y_domain}: need min < max (and min > 0 with log_y)")
    if len(scores) != len(model_names):
        raise ValueError(f"got {len(scores)} score arrays but {len(model_names)} model names")
    names = list(model_names)
    frames = []
    for name, s in zip(names, scores):
        s = np.asarray(s, dtype=np.float64).ravel()  # (B,)
        xs = np.arange(len(s)) if x is None else np.asarray(x, dtype=np.float64)
        if len(xs) != len(s):
            raise ValueError(f"x has {len(xs)} values but model {name!r} has {len(s)} scores")
        frames.append(pl.DataFrame({"x": xs, "score": s, "model": name}))
    df = (
        pl.concat(frames)
        .group_by("model", "x", maintain_order=True)
        .agg(pl.col("score").mean(), pl.len().alias("n"))  # mean over samples sharing an x
        .sort("model", "x")
    )

    color = alt.Color(
        "model:N",
        sort=names,
        scale=alt.Scale(domain=names, range=[MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(names))]),
        legend=alt.Legend(title=None, orient="top"),
    )
    hover = alt.selection_point(fields=["x"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    base = alt.Chart(df).encode(
        x=alt.X(
            "x:Q",
            title=x_title,
            scale=alt.Scale(nice=False),
            axis=alt.Axis(format=x_format) if x_format is not None else alt.Undefined,
        ),
        y=alt.Y(
            "score:Q",
            title=y_title,
            scale=alt.Scale(
                type="log" if log_y else alt.Undefined,
                domain=list(y_domain) if y_domain is not None else alt.Undefined,
                nice=False if y_domain is not None else alt.Undefined,
            ),
        ),
        color=color,
    )
    clip = y_domain is not None  # cut lines outside a fixed y_domain at the panel edge
    lines = base.mark_line(strokeWidth=2, clip=clip)
    points = base.mark_point(filled=True, size=40, clip=clip).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[
            alt.Tooltip("model:N"),
            alt.Tooltip("x:Q", title=x_title, format=x_format if x_format is not None else alt.Undefined),
            alt.Tooltip("score:Q", title=f"mean {y_title}", format=".3f"),
            alt.Tooltip("n:Q", title="samples"),
        ],
    ).add_params(hover)
    rule = alt.Chart(df).mark_rule(color=MUTED).encode(x="x:Q").transform_filter(hover)
    layers = [lines, points, rule]
    if forecast_start is not None:
        start_df = pl.DataFrame({"x": [float(forecast_start)], "label": ["forecast start"]})
        layers.append(
            alt.Chart(start_df)
            .mark_rule(strokeWidth=1.5, color=TEXT_SECONDARY)
            .encode(x="x:Q", tooltip=[alt.Tooltip("label:N", title="event")])
        )
        layers.append(
            alt.Chart(start_df)
            .mark_text(align="left", baseline="top", dx=4, fontSize=11, color=TEXT_SECONDARY)
            .encode(x="x:Q", y=alt.value(4), text="label:N")
        )
    chart = alt.layer(*layers).properties(width=width, height=height)
    if title is not None:
        chart = chart.properties(title=title)
    return _style(chart)


def plot_run_comparison(
    df: pl.DataFrame,
    value: str,
    groups: Mapping[str, Mapping[str, str | tuple[str, str]]],
    models: Sequence[str] | None = None,
    baseline: float | None = None,
    x_max: float | Mapping[str, float] | None = None,
    x_title: str | None = None,
    column_titles: tuple[str, str] = ("without covariate", "with covariate"),
    title: str | None = None,
    width: int = 235,
    bar_height: int = 7,
) -> alt.TopLevelMixin:
    """Horizontal bars per run and model, e.g. of compare_to_run: one row per run, one bar per model.

    Each group is a block with its own x axis. Runs with a covariate version are drawn as a
    second column on the same axis, so the effect of the covariate is read across the row.
    Every bar is labelled with its value, so the chart can replace a table.

    Args:
        df: one row per (run, model) with the columns run, model and value.
        value: column to plot, e.g. "SQL_ratio" or "SQL_mean_diff".
        groups: group title -> {row label: run, or (run, run with covariate)}, in plot order.
        models: models to show, in bar order; None shows all in the order of df. Colours are assigned
            in this order as in plot_scores_per_sample, so put models that are sometimes left out last.
        baseline: value where the bars start; None is 1 for "*_ratio" columns and 0 otherwise.
        x_max: end of the x axis, one number or one per group title. Longer bars are cut there
            and their label, which keeps the true value, is marked with an arrow. None fits the data.
        width: width of one column in pixels.
    """
    if missing := {"run", "model", value} - set(df.columns):
        raise ValueError(f"df has no columns {sorted(missing)}")
    all_models = df["model"].unique(maintain_order=True).to_list()
    names = all_models if models is None else list(models)
    if unknown := set(names) - set(all_models):
        raise ValueError(f"unknown models {sorted(unknown)}, choose from {all_models}")
    if baseline is None:
        baseline = 1.0 if value.endswith("_ratio") else 0.0
    colors = {m: MODEL_COLORS[i % len(MODEL_COLORS)] for i, m in enumerate(names)}
    color = alt.Color(
        "model:N",
        sort=names,
        scale=alt.Scale(domain=names, range=[colors[m] for m in names]),
        legend=alt.Legend(title=None, orient="top", columns=len(names), symbolType="square"),
    )
    label_space = 36  # pixels right of the longest bar, for its label

    blocks = []
    for group, rows in groups.items():
        pairs = {label: (runs,) if isinstance(runs, str) else tuple(runs) for label, runs in rows.items()}
        frame = pl.DataFrame(
            [{"label": label, "column": i, "run": run} for label, runs in pairs.items() for i, run in enumerate(runs)]
        )
        data = frame.join(df.select("run", "model", value), on="run", how="left").filter(
            pl.col("model").is_in(names) | pl.col("model").is_null()
        )
        if absent := data.filter(pl.col("model").is_null())["run"].to_list():
            raise ValueError(f"runs {absent} not in df")
        if data.select("run", "model", "column", "label").is_duplicated().any():
            raise ValueError("df needs one row per (run, model), filter it to one variant first")

        limit = x_max.get(group) if isinstance(x_max, Mapping) else x_max
        lo = min(baseline, data[value].min())
        hi = max(baseline, data[value].max()) if limit is None else limit
        if hi <= lo:
            raise ValueError(f"x_max of {group!r} must be larger than {lo}")
        text = pl.col(value).map_elements(lambda v: f"{v:.2f}", return_dtype=pl.String)
        data = data.with_columns(
            start=pl.lit(baseline),
            end=pl.col(value).clip(upper_bound=hi),
            text_x=pl.max_horizontal(pl.col(value).clip(upper_bound=hi), pl.lit(baseline)),
            text=pl.when(pl.col(value) > hi).then(text + " \u2192").otherwise(text),
        )
        domain = [lo, lo + (hi - lo) * width / (width - label_space)]

        panels = []
        for i in range(data["column"].max() + 1):
            y_axis = alt.Axis(ticks=False, domain=False, labelPadding=6, minExtent=95, maxExtent=95)
            base = alt.Chart(data.filter(pl.col("column") == i)).encode(
                y=alt.Y(
                    "label:N",
                    title=None,
                    sort=None,
                    scale=alt.Scale(domain=list(pairs), paddingInner=0.16, paddingOuter=0.08),
                    axis=y_axis if i == 0 else None,
                ),
                yOffset=alt.YOffset("model:N", sort=names, scale=alt.Scale(domain=names)),
                tooltip=[
                    alt.Tooltip("run:N"),
                    alt.Tooltip("model:N"),
                    alt.Tooltip(f"{value}:Q", format=".3f"),
                ],
            )
            bars = base.mark_bar().encode(
                x=alt.X(
                    "start:Q",
                    title=x_title or value,
                    scale=alt.Scale(domain=domain, nice=False, zero=False),
                    axis=alt.Axis(tickCount=5),
                ),
                x2="end:Q",
                color=color,
            )
            labels = base.mark_text(align="left", baseline="middle", dx=3, fontSize=7.5, color=TEXT_SECONDARY).encode(
                x="text_x:Q", text="text:N"
            )
            rule = (
                alt.Chart(pl.DataFrame({"x": [baseline]})).mark_rule(color=TEXT_SECONDARY, strokeWidth=1).encode(x="x:Q")
            )
            heading = f"{group}: {column_titles[i]}" if data["column"].max() else group
            panels.append(
                alt.layer(bars, rule, labels).properties(
                    width=width,
                    height=round(len(pairs) * (len(names) * bar_height + 8)),
                    title=alt.Title(heading, anchor="start", fontSize=11),
                )
            )
        blocks.append(alt.hconcat(*panels, spacing=16))
    chart = alt.vconcat(*blocks, spacing=14)
    if title is not None:
        chart = chart.properties(title=alt.Title(title, anchor="start"))
    return _style(chart)


def _model_color(names: Sequence[str]) -> alt.Scale:
    """Model colour scale in the fixed MODEL_COLORS order, as in plot_scores_per_sample."""
    return alt.Scale(domain=list(names), range=[MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(names))])


def _relative_to_reference(
    summary: pl.DataFrame, metrics: Sequence[str], x: str, group: Sequence[str], reference: float | None
) -> pl.DataFrame:
    """Long table (…group, x, metric, score, ratio): score / score at x == reference within each group."""
    missing = [c for c in [*group, x, *metrics] if c not in summary.columns]
    if missing:
        raise ValueError(f"unknown columns {missing}, columns are {summary.columns}")
    ref = summary[x].max() if reference is None else reference
    if not (summary[x] == ref).any():
        raise ValueError(f"reference {x} = {ref} not in the data")
    long = summary.unpivot(on=list(metrics), index=[*group, x], variable_name="metric", value_name="score")
    base = long.filter(pl.col(x) == ref).select(*group, "metric", pl.col("score").alias("reference"))
    return long.join(base, on=[*group, "metric"], how="left").with_columns(
        (pl.col("score") / pl.col("reference")).alias("ratio")
    )


def plot_relative_curves(
    summary: pl.DataFrame,
    model_names: Sequence[str],
    metrics: Mapping[str, str] = {"sql": "SQL", "mase": "MASE"},
    x: str = "context_length",
    facet: str = "horizon",
    reference: float | None = None,
    x_title: str = "context length T",
    facet_label: str = "H = ",
    log_x: bool = True,
    log_y: bool = False,
    y_domain: tuple[float, float] | None = None,
    title: str | None = None,
    width: int = 150,
    height: int = 150,
) -> alt.TopLevelMixin:
    """Score of each model relative to its own score at x = reference, one panel per metric × facet value.

    E.g. per horizon (columns) the error at context length T divided by the model's error at the
    full context, so 1 (dashed line) = as good as with the full context and the curves of
    models with different absolute errors become comparable.

    Args:
        summary: mean scores, one row per (model, facet, x), e.g. from results.summarize with
            by=["model", "horizon", "context_length"].
        model_names: models in colour order (as in plot_scores_per_sample).
        metrics: metric column -> row title, in row order.
        reference: x value of the denominator, None = the largest x (the full context).
        facet_label: prefix of the column headers, e.g. "H = " gives "H = 32".
        log_y: logarithmic ratio axis, so a ratio of 2 and of 1/2 are the same distance from 1.
        y_domain: fixed (min, max) of the shared ratio axis (lines outside are cut); None fits the data.
            With log_y, min must be > 0.
    """
    if y_domain is not None and (y_domain[0] >= y_domain[1] or (log_y and y_domain[0] <= 0)):
        raise ValueError(f"invalid y_domain {y_domain}: need min < max (and min > 0 with log_y)")
    names = list(model_names)
    df = _relative_to_reference(summary.filter(pl.col("model").is_in(names)), list(metrics), x, ["model", facet], reference)
    df = df.with_columns(pl.col("metric").replace_strict(dict(metrics)))
    clip = y_domain is not None
    y = alt.Y(
        "ratio:Q",
        title="ratio to full context",
        scale=alt.Scale(
            type="log" if log_y else alt.Undefined,
            zero=False,
            domain=list(y_domain) if clip else alt.Undefined,
            nice=not (clip or log_y),   # a nice log axis jumps to whole powers of 10
        ),
    )
    xs = alt.X(
        f"{x}:Q", title=x_title,
        scale=alt.Scale(type="log", base=2, nice=False) if log_x else alt.Scale(nice=False),
        axis=alt.Axis(format="d", values=[2**k for k in range(4, 15)] if log_x else alt.Undefined),
    )
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False, clear="pointerout")
    base = alt.Chart().encode(x=xs, y=y, color=alt.Color("model:N", sort=names, scale=_model_color(names),
                                                           legend=alt.Legend(title=None, orient="top")))
    lines = base.mark_line(strokeWidth=1.5, clip=clip)
    points = base.mark_point(filled=True, size=25, clip=clip).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[
            alt.Tooltip("model:N"), alt.Tooltip(f"{x}:Q", title=x_title), alt.Tooltip(f"{facet}:Q"),
            alt.Tooltip("ratio:Q", format=".3f"), alt.Tooltip("score:Q", title="mean score", format=".3f"),
        ],
    ).add_params(hover)
    one = alt.Chart().mark_rule(strokeDash=[4, 4], color=MUTED).encode(y=alt.datum(1.0))
    chart = (
        alt.layer(one, lines, points, data=df)
        .properties(width=width, height=height)
        .facet(
            row=alt.Row("metric:N", sort=list(metrics.values()), title=None,
                        header=alt.Header(labelAngle=-90, labelOrient="left")),
            column=alt.Column(f"{facet}:O", title=None,
                              header=alt.Header(labelExpr=f"'{facet_label}' + datum.value")),
            spacing=10,
        )
    )
    if title is not None:
        chart = chart.properties(title=alt.Title(title, anchor="start"))
    return _style(chart)


def _text_color(hex_color: str) -> str:
    """TEXT_PRIMARY or white, whichever reads better on a fill of hex_color (relative luminance)."""
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return TEXT_PRIMARY if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] > 0.3 else "#ffffff"


def _mix(c1: str, c2: str, f: float) -> str:
    """sRGB mix of two hex colours, f = 0 gives c1 (as Vega's interpolate="rgb")."""
    a = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))


def _log_piecewise_color(value: float, stops: Sequence[float], colors: Sequence[str]) -> str:
    """Fill of a log colour scale with domain `stops` and range `colors` (interpolate="rgb")."""
    v = np.log(np.clip(value, stops[0], stops[-1]))
    for (s0, s1), (c0, c1) in zip(zip(stops[:-1], stops[1:]), zip(colors[:-1], colors[1:])):
        if v <= np.log(s1):
            return _mix(c0, c1, (v - np.log(s0)) / max(np.log(s1) - np.log(s0), 1e-12))
    return colors[-1]


def _log_ticks(lo: float, hi: float, max_ticks: int = 6) -> list[float]:
    """Round legend values inside [lo, hi] for a log scale: 1-1.5-2-2.5-3-4-5-7 x 10^k, thinned
    to 1-1.5-2-3-5-7, 1-2-5 or 1-3 x 10^k if there are more than max_ticks; in a narrow range evenly spaced round values."""
    for mantissas in ((1, 1.5, 2, 2.5, 3, 4, 5, 7), (1, 1.5, 2, 3, 5, 7), (1, 2, 5), (1, 3), (1,)):
        ticks = [
            float(f"{m * 10.0**k:.6g}")
            for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
            for m in mantissas
            if lo <= m * 10.0**k <= hi
        ]
        if len(ticks) <= max_ticks:
            break
    if len(ticks) < 3:  # narrow range, where log is almost linear: round steps of 1, 2 or 5 x 10^k
        raw = (hi - lo) / 4
        step = min(m * 10.0 ** np.floor(np.log10(raw)) for m in (1, 2, 5, 10) if m * 10.0 ** np.floor(np.log10(raw)) >= raw)
        digits = max(0, -int(np.floor(np.log10(step))) + 1)
        ticks = [float(round(t * step, digits)) for t in range(int(np.ceil(lo / step)), int(np.floor(hi / step)) + 1)]
    return ticks


# heatmap colours: teal (good) / yellow / red-violet (bad); no white or grey middle (that vanishes
# on the background) and no blue / orange (read as Chronos-2 / TiRex-2)
HEAT_GOOD, HEAT_MID, HEAT_BAD = "#1f8f9c", "#f2d36b", "#a8326a"


def plot_score_heatmaps(
    summary: pl.DataFrame,
    model_names: Sequence[str],
    metric: str = "mase",
    metric_title: str = "MASE",
    relative: bool = True,
    context: str = "context_length",
    horizon: str = "horizon",
    context_lengths: Sequence[int] | None = (32, 64, 128, 256, 512, 1024, 2048),
    reference: float | None = None,
    context_title: str = "context length T",
    horizon_title: str = "horizon H",
    winner: bool = True,
    columns: int = 3,
    title: str | None = None,
    cell_width: int = 38,
    cell_height: int = 22,
) -> alt.TopLevelMixin:
    """One heatmap per model of its mean score, plus a winner map: the model with the lowest mean
    score per cell.

    relative=True: the score relative to the model's own score at the full context (as in
    plot_relative_curves); colour diverging around 1 on a log scale, teal = better than at the
    full context, yellow = as good, red-violet = worse, with the same colour per log unit on both
    sides and the scale cut to the data (no teal half when no cell is below 1).
    relative=False: the absolute mean score; colour on a log scale from the lowest (teal) over
    yellow to the highest score (red-violet).

    Context lengths are the rows (top = shortest), horizons the columns; every cell is labelled
    with its value (winner map: the lead over the second-best model). The colour domain is the
    same in every model panel. Panels in a grid of `columns` columns, e.g. 5 models + winner
    map = 2 x 3.

    Args:
        summary: mean scores, one row per (model, horizon, context length), e.g. from results.summarize.
        context_lengths: rows to show, None = all context lengths in summary. Must contain the
            reference.
        reference: context length of the denominator, None = the largest shown.
    """
    names = list(model_names)
    data = summary.filter(pl.col("model").is_in(names))
    if context_lengths is not None:
        missing = sorted(set(context_lengths) - set(data[context].unique().to_list()))
        if missing:
            raise ValueError(f"context lengths {missing} not in the data")
        data = data.filter(pl.col(context).is_in(list(context_lengths)))
    if relative:
        df = _relative_to_reference(data, [metric], context, ["model", horizon], reference)
        df = df.with_columns(pl.col("ratio").alias("value"))
        lo, hi = min(df["value"].min(), 1.0), max(df["value"].max(), 1.0)
        reach = max(np.log(hi), np.log(1 / lo), np.log(1.05))  # log distance from 1 of the full colour
        # cut at the data, but the colour per log unit stays the same on both sides of 1
        stops = [lo, 1.0, hi]
        colors = [_mix(HEAT_MID, HEAT_GOOD, np.log(1 / lo) / reach), HEAT_MID, _mix(HEAT_MID, HEAT_BAD, np.log(hi) / reach)]
        value_title, value_format = f"{metric_title} / {metric_title} at full context", ".2f"
        ticks = [t for t in (0.25, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4) if lo <= t <= hi]
    else:
        df = data.with_columns(pl.col(metric).alias("value"), pl.col(metric).alias("score"))
        lo, hi = df["value"].min(), df["value"].max()
        if not lo > 0:
            raise ValueError(f"relative=False needs scores > 0 for the log colour scale, min is {lo}")
        stops, colors = [lo, float(np.sqrt(lo * hi)), hi], [HEAT_GOOD, HEAT_MID, HEAT_BAD]
        value_title, value_format = f"mean {metric_title}", ".2f"
        ticks = _log_ticks(lo, hi)
    df = df.with_columns(
        pl.col("value").map_elements(lambda v: _text_color(_log_piecewise_color(v, stops, colors)), return_dtype=pl.String)
        .alias("text_color")
    )
    n_rows, n_cols = data[context].n_unique(), data[horizon].n_unique()
    size = {"width": n_cols * cell_width, "height": n_rows * cell_height}
    xe = alt.X(f"{horizon}:O", title=horizon_title, axis=alt.Axis(labelAngle=0, orient="top", ticks=False, domain=False))
    ye = alt.Y(f"{context}:O", title=context_title, sort="ascending", axis=alt.Axis(ticks=False, domain=False))
    cell = {"x": xe, "y": ye}
    value_color = alt.Color(
        "value:Q",
        title=value_title,
        scale=alt.Scale(type="log", domain=stops, range=colors, interpolate="rgb"),
        legend=alt.Legend(orient="bottom", gradientLength=180, values=ticks, format=".3~g"),
    )
    tooltip = [alt.Tooltip(f"{context}:O", title=context_title), alt.Tooltip(f"{horizon}:O", title=horizon_title)]
    label = {"baseline": "middle", "fontSize": 9}
    panels = []
    for i, name in enumerate(names):
        part = alt.Chart(df.filter(pl.col("model") == name)).encode(**cell)
        rects = part.mark_rect(stroke=SURFACE, strokeWidth=1).encode(
            color=value_color if i == len(names) - 1 else value_color.legend(None),  # legend in the bottom row
            tooltip=[*tooltip, alt.Tooltip("value:Q", title=value_title, format=".3f"), alt.Tooltip("score:Q", title=f"mean {metric_title}", format=".3f")],
        )
        text = part.mark_text(**label).encode(text=alt.Text("value:Q", format=value_format), color=alt.Color("text_color:N", scale=None))
        panels.append(
            alt.layer(rects, text).resolve_scale(color="independent")  # label colours are literal
            .properties(**size, title=alt.Title(name, anchor="start", fontSize=11))
        )
    if winner:
        colors = dict(zip(names, _model_color(names).range))
        ranked = (
            data.sort(metric)
            .group_by(context, horizon, maintain_order=True)
            .agg(pl.col("model").first(), pl.col(metric).first().alias("best"), pl.col(metric).slice(1, 1).first().alias("second"))
            .with_columns(
                (pl.col("second") / pl.col("best") - 1).alias("margin"),
                pl.col("model").replace_strict({n: _text_color(c) for n, c in colors.items()}).alias("text_color"),
            )
        )
        part = alt.Chart(ranked).encode(**cell)
        rects = part.mark_rect(stroke=SURFACE, strokeWidth=1).encode(
            color=alt.Color("model:N", sort=names, scale=_model_color(names), legend=alt.Legend(title="best model", orient="bottom", columns=3)),
            tooltip=[*tooltip, alt.Tooltip("model:N", title="best"), alt.Tooltip("best:Q", title=f"mean {metric_title}", format=".3f"),
                     alt.Tooltip("margin:Q", title="lead over 2nd", format=".1%")],
        )
        text = part.mark_text(**label).encode(text=alt.Text("margin:Q", format="+.1%"), color=alt.Color("text_color:N", scale=None))
        panels.append(
            alt.layer(rects, text).resolve_scale(color="independent").properties(
                **size, title=alt.Title(f"best model (lowest {metric_title})", anchor="start", fontSize=11,
                                        subtitle="label: lead over the 2nd best")
            )
        )
    chart = alt.concat(*panels, columns=columns, spacing=18).resolve_scale(color="independent")
    if title is not None:
        chart = chart.properties(title=alt.Title(title, anchor="start"))
    return _style(chart)


def _forecast_frame(
    prediction,
    quantiles: Sequence[float] | None,
    coverages: Sequence[float] | None,
    variate: int,
    context_length: int,
) -> tuple[pl.DataFrame, list[int]]:
    """Wide frame with t, median, lo{c}, hi{c} per band coverage c (in %), and the coverages widest first."""
    if hasattr(prediction, "detach"):  # torch tensor, without importing torch here
        prediction = prediction.detach().cpu().numpy()
    prediction = np.asarray(prediction, dtype=np.float32)
    if quantiles is None:
        # point forecast: treat it as a single median quantile, so no bands are drawn
        if prediction.ndim == 2:
            prediction = prediction[variate]  # (H,)
        if prediction.ndim != 1:
            raise ValueError(f"point forecast must have shape (V, H) or (H,), got {prediction.shape}")
        prediction, quantiles = prediction[None], [0.5]  # (1, H)
    if prediction.ndim == 3:
        prediction = prediction[variate]  # (Q, H)
    if prediction.ndim != 2:
        raise ValueError(f"prediction must have shape (V, Q, H) or (Q, H), got {prediction.shape}")
    if hasattr(quantiles, "detach"):
        quantiles = quantiles.detach().cpu().numpy()
    q = np.asarray(quantiles, dtype=np.float64)  # (Q,)
    if len(q) != prediction.shape[0]:
        raise ValueError(f"got {len(q)} quantile levels but prediction has {prediction.shape[0]} quantiles")

    def index(level: float) -> int | None:
        hits = np.flatnonzero(np.isclose(q, level))
        return int(hits[0]) if len(hits) else None

    median = index(0.5)
    if median is None:
        raise ValueError("quantiles must contain the median 0.5")

    if coverages is None:
        coverages = sorted({round(1 - 2 * level, 6) for level in q if level < 0.5 and index(1 - level) is not None})
    columns = {"t": context_length + np.arange(prediction.shape[1]), "median": prediction[median]}
    bands = []
    for coverage in sorted(coverages, reverse=True):
        lo, hi = index((1 - coverage) / 2), index((1 + coverage) / 2)
        if lo is None or hi is None:
            raise ValueError(f"coverage {coverage} needs quantiles {(1 - coverage) / 2:g} and {(1 + coverage) / 2:g}")
        c = round(100 * coverage)
        columns[f"lo{c}"], columns[f"hi{c}"] = prediction[lo], prediction[hi]
        bands.append(c)
    return pl.DataFrame(columns), bands


def _resolve_x_range(x_range: tuple[int | None, int | None] | None, last: int) -> tuple[int, int]:
    """(start, end) of the shown time steps, with None ends filled in by 0 / last."""
    start, end = x_range if x_range is not None else (None, None)
    start = 0 if start is None else int(start)
    end = last if end is None else int(end)
    if not 0 <= start < end:
        raise ValueError(f"invalid x_range {x_range}: need 0 <= start < end (end defaults to {last})")
    return start, end


def _covariate_panels(sample: Sample, x: alt.X, width: int, x_min: int, x_max: int) -> alt.FacetChart:
    """One small panel per covariate feature (sin/cos per period, shift/spike indicators), single neutral hue."""
    t = np.arange(sample.covariate.shape[0])
    names = list(sample.covariate_names)
    df = pl.concat(
        [pl.DataFrame({"t": t, "value": sample.covariate[:, i], "feature": name}) for i, name in enumerate(names)]
    ).filter(pl.col("t").is_between(x_min, x_max))
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=2, color=TEXT_SECONDARY, clip=True)
        .encode(
            x=x,
            y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[-1, 1]), axis=alt.Axis(values=[-1, 0, 1])),
            tooltip=[
                alt.Tooltip("feature:N"),
                alt.Tooltip("t:Q"),
                alt.Tooltip("value:Q", format=".3f"),
            ],
        )
        .properties(width=width, height=40)
        .facet(row=alt.Row("feature:N", title="covariate", sort=names, header=alt.Header(labelAngle=0, labelAlign="left")))
        .resolve_scale(x="shared")
    )


def _style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """Recessive axes and grid, text in text colours."""
    return (
        chart.configure(background=SURFACE, font="system-ui, sans-serif")
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=GRIDLINE,
            gridWidth=1,
            domainColor=GRIDLINE,
            tickColor=GRIDLINE,
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_SECONDARY,
            titleFontWeight="normal",
        )
        .configure_legend(labelColor=TEXT_PRIMARY)
        .configure_header(labelColor=TEXT_SECONDARY, titleColor=TEXT_SECONDARY, titleFontWeight="normal")
        .configure_title(color=TEXT_PRIMARY, subtitleColor=TEXT_SECONDARY, fontSize=14)
    )
