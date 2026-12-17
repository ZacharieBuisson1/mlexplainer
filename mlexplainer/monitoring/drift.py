"""Drift of the SHAP values of a model between a reference and a current dataset.

The question answered here is: does the model still rely on the same features, in
the same way, on new data (an out-of-time sample, production)? Comparing SHAP
values rather than raw features weighs the drift by the use the model makes of
each feature, and every SHAP value of a model shares the same unit (log-odds for
boosting, probability for a scikit-learn forest), so the distances are comparable
from one feature to the next. SHAP values only depend on ``x``: no target is
needed.

Both functions are pure: they never modify their inputs, never call
``plt.show()`` and never change the global state of matplotlib.
"""

from collections.abc import Hashable
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas import DataFrame, MultiIndex, concat

from mlexplainer.core.shap import ShapResult
from mlexplainer.visualization._figures import root_figure
from mlexplainer.visualization.style import PlotStyle

__all__ = ["PSI_EPSILON", "DriftMetric", "plot_shap_drift", "shap_drift"]

#: Columns of :func:`shap_drift` that :func:`plot_shap_drift` can plot.
DriftMetric = Literal["wasserstein", "delta_mean_abs", "delta_share", "psi"]

#: Proportion given to an empty PSI bin, so that the logarithm stays finite.
PSI_EPSILON = 1e-4

_METRIC_LABELS: dict[str, str] = {
    "wasserstein": "Wasserstein-1 distance (SHAP units)",
    "delta_mean_abs": "Change in mean |SHAP| (current - reference)",
    "delta_share": "Change in share of importance (current - reference)",
    "psi": "PSI of the SHAP values",
}
# Metrics that can be negative: bars colored by sign, with a zero line.
_SIGNED_METRICS = frozenset({"delta_mean_abs", "delta_share"})

COLUMNS = [
    "mean_abs_ref",
    "mean_abs_cur",
    "delta_mean_abs",
    "share_ref",
    "share_cur",
    "delta_share",
    "rank_ref",
    "rank_cur",
    "delta_rank",
    "wasserstein",
    "psi",
    "n_ref",
    "n_cur",
]


def _wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Wasserstein-1 distance between two 1D empirical distributions.

    Integral of ``|F_u - F_v|`` over the real line, where ``F_u`` and ``F_v`` are
    the empirical CDFs. Both CDFs are step functions that only change at the
    observed values, so the integral is a finite sum over the sorted union of
    the samples. The samples may have different sizes.

    Args:
        u (np.ndarray): First sample, 1D, non-empty.
        v (np.ndarray): Second sample, 1D, non-empty.

    Returns:
        float: The distance, in the unit of the samples.
    """
    u_sorted = np.sort(np.asarray(u, dtype=float))
    v_sorted = np.sort(np.asarray(v, dtype=float))
    all_values = np.sort(np.concatenate([u_sorted, v_sorted]))
    widths = np.diff(all_values)
    # CDF of each sample on each interval [all_values[i], all_values[i + 1]).
    u_cdf = np.searchsorted(u_sorted, all_values[:-1], side="right") / u_sorted.size
    v_cdf = np.searchsorted(v_sorted, all_values[:-1], side="right") / v_sorted.size
    return float(np.sum(np.abs(u_cdf - v_cdf) * widths))


def _psi(reference: np.ndarray, current: np.ndarray, n_bins: int) -> float:
    """Population Stability Index of ``current`` against ``reference``.

    The bin edges are the quantiles of the reference at ``1/n_bins``,
    ``2/n_bins``... The outer bins are open, so that current values outside the
    range of the reference are counted. Duplicate edges (frequent with tree SHAP
    values, which have many ties) are merged, so there may be fewer than
    ``n_bins`` bins. Bins are closed on the right: ``(e[i-1], e[i]]``.

    An empty bin gets the proportion ``PSI_EPSILON`` (1e-4) instead of 0, so that
    the logarithm stays finite. Other bins are left as they are.

    Args:
        reference (np.ndarray): Reference sample, 1D, non-empty.
        current (np.ndarray): Current sample, 1D, non-empty.
        n_bins (int): Number of quantile bins before merging duplicate edges.

    Returns:
        float: ``sum((cur - ref) * ln(cur / ref))`` over the bins.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    levels = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(reference, levels, method="linear"))
    n_edges = edges.size
    ref_counts = np.bincount(
        np.searchsorted(edges, reference, side="left"), minlength=n_edges + 1
    )
    cur_counts = np.bincount(
        np.searchsorted(edges, current, side="left"), minlength=n_edges + 1
    )
    ref_share = np.where(ref_counts == 0, PSI_EPSILON, ref_counts / reference.size)
    cur_share = np.where(cur_counts == 0, PSI_EPSILON, cur_counts / current.size)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def _importance_rank(mean_abs: np.ndarray) -> np.ndarray:
    """Rank of each feature by decreasing mean |SHAP|: 1 is the most important.

    Ties share the best rank (``method="min"``): ``[3, 1, 3]`` gives ``[1, 3, 1]``.
    """
    return (mean_abs[None, :] > mean_abs[:, None]).sum(axis=1) + 1


def _importance_share(mean_abs: np.ndarray) -> np.ndarray:
    """Share of each feature in the total mean |SHAP| (0 if the total is 0)."""
    total = mean_abs.sum()
    if total == 0:
        return np.zeros_like(mean_abs)
    return mean_abs / total


def _check_compatible(reference: ShapResult, current: ShapResult) -> None:
    """Raise a ValueError listing every difference between the two layouts."""
    problems: list[str] = []
    ref_features, cur_features = reference.feature_names, current.feature_names
    if ref_features != cur_features:
        missing = [f for f in ref_features if f not in cur_features]
        extra = [f for f in cur_features if f not in ref_features]
        if missing:
            problems.append(f"features missing from current: {missing}")
        if extra:
            problems.append(f"features absent from reference: {extra}")
        if not missing and not extra:
            moved = [
                f"{f!r} (position {i} in reference, {cur_features.index(f)} in current)"
                for i, f in enumerate(ref_features)
                if cur_features.index(f) != i
            ]
            problems.append("features in a different order: " + ", ".join(moved))
    if list(reference.output_names) != list(current.output_names):
        problems.append(
            f"different outputs: {list(reference.output_names)} in reference, "
            f"{list(current.output_names)} in current"
        )
    if reference.n_outputs == 0:
        problems.append("no output to compare")
    if reference.shap_values.shape[0] == 0:
        problems.append("reference has no sample")
    if current.shap_values.shape[0] == 0:
        problems.append("current has no sample")
    if problems:
        raise ValueError(
            "Cannot compare these SHAP results: "
            + "; ".join(problems)
            + ". Compute both with the same model on the same columns, in the "
            "same order."
        )


def shap_drift(
    reference: ShapResult,
    *,
    current: ShapResult,
    n_bins: int = 10,
) -> DataFrame:
    """Drift of the SHAP values of each feature between two datasets.

    ``reference`` is typically ``explainer.shap_result`` (SHAP values on the
    training set) and ``current`` the SHAP values of the same model on new data,
    from :func:`mlexplainer.compute_shap`. Both must have the same features, in
    the same order, and the same outputs. Computing SHAP values on a large
    production set is costly: sample it first if needed.

    The main metric is the Wasserstein-1 distance between the distributions of
    the SHAP values of a feature, in SHAP units: "the contribution of ``age``
    moved by 0.12 log-odds". It is sensitive to a shift as well as to a change of
    shape, and needs no binning. Two i.i.d. samples of the same population still
    give a strictly positive distance (sampling noise), hence the ``n_ref`` and
    ``n_cur`` columns. No alert threshold is applied: the function measures, the
    user decides. The usual PSI thresholds are 0.1 (moderate shift) and 0.25
    (significant shift).

    Columns of the result:

    - ``mean_abs_ref``, ``mean_abs_cur``: mean absolute SHAP value (global
      importance).
    - ``delta_mean_abs``: ``mean_abs_cur - mean_abs_ref``.
    - ``share_ref``, ``share_cur``: mean absolute SHAP value divided by its sum
      over the features of the same output.
    - ``delta_share``: ``share_cur - share_ref``.
    - ``rank_ref``, ``rank_cur``: importance rank, 1 for the most important
      feature; ties share the best rank.
    - ``delta_rank``: ``rank_cur - rank_ref``, positive when the feature lost
      places.
    - ``wasserstein``: Wasserstein-1 distance, in SHAP units.
    - ``psi``: Population Stability Index of the SHAP values, with the
      quantiles of the reference as bin edges (duplicate edges merged, empty
      bins smoothed to a proportion of 1e-4).
    - ``n_ref``, ``n_cur``: number of samples on each side.

    Args:
        reference (ShapResult): SHAP values on the reference dataset.
        current (ShapResult): SHAP values of the same model on the current
            dataset.
        n_bins (int): Number of quantile bins of the PSI, before merging
            duplicate edges. Defaults to 10 (deciles).

    Returns:
        DataFrame: One row per ``(output, feature)``, with a MultiIndex of
        levels ``output`` and ``feature``, always both (a binary model has a
        single output, ``model.classes_[1]``). Sorted by output, in the order
        of ``output_names``, then by decreasing ``wasserstein``.

    Raises:
        ValueError: If the two results do not have the same features in the
            same order or the same outputs (the message lists the differences),
            if one of them has no sample, or if ``n_bins`` is below 2.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}.")
    _check_compatible(reference, current)

    features = list(reference.feature_names)
    n_ref, n_cur = reference.shap_values.shape[0], current.shap_values.shape[0]
    output_level: list[Hashable] = []
    feature_level: list[str] = []
    blocks: list[DataFrame] = []
    for k, output in enumerate(reference.output_names):
        ref_values = np.asarray(reference.output(k), dtype=float)
        cur_values = np.asarray(current.output(k), dtype=float)
        mean_abs_ref = np.abs(ref_values).mean(axis=0)
        mean_abs_cur = np.abs(cur_values).mean(axis=0)
        share_ref = _importance_share(mean_abs_ref)
        share_cur = _importance_share(mean_abs_cur)
        rank_ref = _importance_rank(mean_abs_ref)
        rank_cur = _importance_rank(mean_abs_cur)
        block = DataFrame(
            {
                "mean_abs_ref": mean_abs_ref,
                "mean_abs_cur": mean_abs_cur,
                "delta_mean_abs": mean_abs_cur - mean_abs_ref,
                "share_ref": share_ref,
                "share_cur": share_cur,
                "delta_share": share_cur - share_ref,
                "rank_ref": rank_ref.astype(np.int64),
                "rank_cur": rank_cur.astype(np.int64),
                "delta_rank": (rank_cur - rank_ref).astype(np.int64),
                "wasserstein": [
                    _wasserstein_1d(ref_values[:, j], cur_values[:, j])
                    for j in range(len(features))
                ],
                "psi": [
                    _psi(ref_values[:, j], cur_values[:, j], n_bins)
                    for j in range(len(features))
                ],
                "n_ref": np.full(len(features), n_ref, dtype=np.int64),
                "n_cur": np.full(len(features), n_cur, dtype=np.int64),
            },
            columns=COLUMNS,
        )
        order = np.argsort(-block["wasserstein"].to_numpy(), kind="stable")
        blocks.append(block.iloc[order])
        output_level.extend([output] * len(features))
        feature_level.extend(features[j] for j in order)

    result = concat(blocks, ignore_index=True)
    result.index = MultiIndex.from_arrays(
        [output_level, feature_level], names=["output", "feature"]
    )
    return result


def plot_shap_drift(
    drift: DataFrame,
    *,
    metric: DriftMetric = "wasserstein",
    output: Hashable | None = None,
    top_n: int | None = 20,
    ax: Axes | None = None,
    style: PlotStyle | None = None,
) -> Figure:
    """Horizontal bar chart of a drift metric, one bar per feature.

    Features are sorted by decreasing absolute value of ``metric``, the largest
    at the top. Signed metrics (``delta_mean_abs``, ``delta_share``) are colored
    by sign, with a zero line.

    Never calls ``plt.show()`` and never changes the global state of matplotlib.
    Without ``ax``, the figure is created outside pyplot (``Figure()``), so it is
    not shown by ``plt.show()`` nor kept open by pyplot: save it with
    ``fig.savefig(...)``, or display it as the last expression of a notebook
    cell.

    Args:
        drift (DataFrame): Output of :func:`shap_drift`.
        metric (DriftMetric): Column to plot: ``"wasserstein"`` (default),
            ``"delta_mean_abs"``, ``"delta_share"`` or ``"psi"``.
        output (Hashable | None): Output (class) to plot. Required when
            ``drift`` holds several outputs (multiclass model); defaults to the
            single output otherwise.
        top_n (int | None): Number of features to show, the ones with the
            largest absolute ``metric``. None shows them all. Defaults to 20.
        ax (Axes | None): Axes to draw on. Defaults to a new figure, whose
            height grows with the number of bars.
        style (PlotStyle | None): Look of the chart, as for the other figures
            of mlexplainer: ``positive_color`` and ``negative_color`` color the
            bars, ``dpi`` sets the resolution of a new figure. The size of a
            new figure adapts to the number of bars: pass ``ax`` to choose it.
            Defaults to ``PlotStyle()``.

    Returns:
        Figure: The figure holding the chart (the top-level figure of ``ax``
        when it is given).

    Raises:
        ValueError: If ``metric`` is unknown, ``drift`` is not the output of
            :func:`shap_drift`, ``output`` is missing or unknown, or ``top_n``
            is below 1.
    """
    if metric not in _METRIC_LABELS:
        raise ValueError(
            f"Unknown metric {metric!r}: choose among {list(_METRIC_LABELS)}."
        )
    if top_n is not None and (
        isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1
    ):
        raise ValueError(f"top_n must be None or an integer >= 1, got {top_n!r}.")
    if not isinstance(drift.index, MultiIndex) or drift.index.nlevels != 2:
        raise ValueError(
            "drift must be the output of shap_drift(), indexed by (output, feature)."
        )
    if metric not in drift.columns:
        raise ValueError(f"drift has no {metric!r} column.")

    outputs = list(drift.index.unique(level=0))
    if output is None:
        if len(outputs) != 1:
            raise ValueError(
                f"drift holds {len(outputs)} outputs {outputs}: choose one with "
                "output=..."
            )
        output = outputs[0]
    elif output not in outputs:
        raise ValueError(f"Unknown output {output!r}: choose among {outputs}.")

    selected = drift[drift.index.get_level_values(0) == output]
    names = [str(f) for f in selected.index.get_level_values(1)]
    values = selected[metric].to_numpy(dtype=float)
    order = np.argsort(-np.abs(values), kind="stable")
    if top_n is not None:
        order = order[:top_n]
    order = order[::-1]  # barh draws from the bottom: largest value on top
    values = values[order]
    names = [names[i] for i in order]

    style = style or PlotStyle()
    if ax is None:
        figure = Figure(
            figsize=(7.0, 1.5 + 0.35 * max(len(values), 1)),
            dpi=style.dpi,
            layout="constrained",
        )
        ax = figure.add_subplot()
    else:
        figure = root_figure(ax)

    signed = metric in _SIGNED_METRICS
    if signed:
        colors = [
            style.positive_color if v >= 0 else style.negative_color for v in values
        ]
    else:
        colors = [style.negative_color] * len(values)
    positions = np.arange(len(values))
    ax.barh(positions, values, height=0.6, color=colors)
    ax.set_yticks(positions, labels=names)
    ax.set_xlabel(_METRIC_LABELS[metric])
    ax.set_title(f"SHAP drift, output {output}")
    if signed:
        ax.axvline(0.0, color="0.3", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    return figure
