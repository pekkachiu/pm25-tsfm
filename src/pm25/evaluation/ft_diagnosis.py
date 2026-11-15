"""Why fine-tuning hurts high-pollution episodes: errors by observed PM2.5 level.

Fine-tuning shifts Chronos-2's median down. That removes the zero-shot over-forecast in the
many clean hours but deepens the under-forecast at peaks. Two tables make this explicit:
mean error (bias) per observed level, and how much each level contributes to the change in
MAE between the fine-tuned and the zero-shot model (contributions sum to the MAE change).

    uv run python -m pm25.evaluation.ft_diagnosis   # writes tables and a figure
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pm25.config import (
    FIGURES_DIR,
    FT_DIAG_EDGES,
    FT_DIAG_MODELS,
    FT_DIAG_PAIR,
    HORIZONS,
    PREDICTIONS_DIR,
    TABLES_DIR,
    TEST_YEARS,
)
from pm25.evaluation.figures import GRID, INK, INK_MUTED, SURFACE, _save, _style
from pm25.evaluation.key_figures import ALL_STATIONS, _load_pair, _year_offsets
from pm25.evaluation.ladder import YEAR_COLORS

LEVEL_COLUMNS = ["year", "model", "label", "level", "share", "bias", "mae", "above_q90"]
CONTRIB_COLUMNS = ["year", "level", "share", "mae_change", "contribution"]
KEY = ["station", "target_time"]


def _fmt(edge: float) -> str:
    return f"{edge:g}"


def level_labels(edges=FT_DIAG_EDGES) -> list[str]:
    inner = [f"{_fmt(a)}-{_fmt(b)}" for a, b in zip(edges[:-1], edges[1:])]
    return [f"<{_fmt(edges[0])}", *inner, f">={_fmt(edges[-1])}"]


def level_bins(y: pd.Series, edges=FT_DIAG_EDGES) -> pd.Series:
    """Observed level class, left-closed: [a, b)."""
    return pd.cut(y, [-np.inf, *edges, np.inf], right=False, labels=level_labels(edges))


def level_table(preds_by_year: dict[int, pd.DataFrame], models: dict[str, str] = FT_DIAG_MODELS,
                lead: int = max(HORIZONS), edges=FT_DIAG_EDGES) -> pd.DataFrame:
    """Per year, model and observed level: share of hours, mean error (q50 - y), MAE, and
    share of observations above the 90th percentile."""
    rows = []
    for year, preds in preds_by_year.items():
        at_lead = preds[preds["lead"] == lead]
        for model, label in models.items():
            sub = at_lead[at_lead["model"] == model]
            if sub.empty:
                raise ValueError(f"{year} H={lead}: no predictions for {model}")
            error = sub["q50"] - sub["y"]
            grouped = pd.DataFrame({"level": level_bins(sub["y"], edges), "error": error,
                                    "above": sub["y"] > sub["q90"]}).groupby(
                "level", observed=False)
            for level, group in grouped:
                rows.append({"year": int(year), "model": model, "label": label,
                             "level": str(level), "share": len(group) / len(sub),
                             "bias": group["error"].mean(),
                             "mae": group["error"].abs().mean(),
                             "above_q90": group["above"].mean()})
    return pd.DataFrame(rows, columns=LEVEL_COLUMNS)


def contribution_table(preds_by_year: dict[int, pd.DataFrame], model: str = FT_DIAG_PAIR[0],
                       baseline: str = FT_DIAG_PAIR[1], lead: int = max(HORIZONS),
                       edges=FT_DIAG_EDGES) -> pd.DataFrame:
    """Per year and observed level: share of hours, mean change in |error| (model minus
    baseline) and its contribution share * change; contributions sum to the MAE change
    over the hours both models forecast."""
    rows = []
    for year, preds in preds_by_year.items():
        at_lead = preds[preds["lead"] == lead]
        abs_err = (at_lead.assign(abs_err=(at_lead["q50"] - at_lead["y"]).abs())
                   .pivot_table(index=KEY, columns="model", values=["abs_err", "y"]))
        both = abs_err.dropna(subset=[("abs_err", model), ("abs_err", baseline)])
        diff = both[("abs_err", model)] - both[("abs_err", baseline)]
        levels = level_bins(both[("y", baseline)], edges)
        for level, d in diff.groupby(levels, observed=False):
            share = len(d) / len(diff)
            change = d.mean() if len(d) else 0.0
            rows.append({"year": int(year), "level": str(level), "share": share,
                         "mae_change": change, "contribution": share * change})
    return pd.DataFrame(rows, columns=CONTRIB_COLUMNS)


def _bias_panel(ax, levels: pd.DataFrame, years, zero_shot: str, tuned: str) -> None:
    order = list(dict.fromkeys(levels["level"]))
    ax.axhline(0, color=INK, linewidth=1.2, zorder=1)
    for year, color, offset in zip(years, YEAR_COLORS, _year_offsets(len(years), 0.3)):
        data = levels[levels["year"] == year].set_index(["model", "level"])["bias"]
        for i, level in enumerate(order):
            start, end = data[(zero_shot, level)], data[(tuned, level)]
            ax.annotate("", xy=(i + offset, end), xytext=(i + offset, start),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6,
                                    "shrinkA": 3, "shrinkB": 3}, zorder=2)
            ax.scatter(i + offset, start, s=40, zorder=3, linewidths=1.8, edgecolors=color,
                       facecolors=SURFACE)
            ax.scatter(i + offset, end, s=40, zorder=3, linewidths=1.8, edgecolors=color,
                       facecolors=color)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.text(0.03, 0.30, "above 0 = over-forecast: a downward shift helps\n"
            "below 0 = under-forecast: a downward shift hurts", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8, color=INK_MUTED, linespacing=1.5)
    ax.set_xlabel("Observed PM2.5 (μg/m³)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("Mean error, forecast − observed (μg/m³)", color=INK_MUTED, fontsize=9)
    ax.set_title("Fine-tuning shifts forecasts down at every level", color=INK, fontsize=10,
                 loc="left")


def _contribution_panel(ax, contrib: pd.DataFrame, years) -> None:
    order = list(dict.fromkeys(contrib["level"]))
    width = 0.36 if len(years) > 1 else 0.6
    ax.axhline(0, color=INK, linewidth=1.2, zorder=1)
    for year, color, offset in zip(years, YEAR_COLORS, _year_offsets(len(years), width)):
        data = contrib[contrib["year"] == year].set_index("level").loc[order]
        x = np.arange(len(order)) + offset
        ax.bar(x, data["contribution"], width=width - 0.04, color=color, zorder=2)
        total = data["contribution"].sum()
        ax.text(0.98, 0.04 + 0.07 * list(years).index(year), f"{year} total {total:+.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlabel("Observed PM2.5 (μg/m³)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("Contribution to MAE change (μg/m³)\nnegative = fine-tuning better",
                  color=INK_MUTED, fontsize=9)
    ax.set_title("Where the MAE gain comes from", color=INK, fontsize=10, loc="left")


def plot_ft_diagnosis(levels: pd.DataFrame, contrib: pd.DataFrame, path: Path,
                      lead: int = max(HORIZONS), pair=FT_DIAG_PAIR) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    tuned, zero_shot = pair
    years = sorted(contrib["year"].unique(), reverse=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE,
                                      gridspec_kw={"wspace": 0.32})
    for ax in (left, right):
        _style(ax)
    _bias_panel(left, levels, years, zero_shot, tuned)
    _contribution_panel(right, contrib, years)
    handles = [Line2D([], [], color=c, marker="s", linestyle="", markersize=8,
                      label=f"Test year {y}") for y, c in zip(years, YEAR_COLORS)]
    handles += [Line2D([], [], color=INK_MUTED, marker="o", linestyle="",
                       markerfacecolor=SURFACE, label="zero-shot + NWP"),
                Line2D([], [], color=INK_MUTED, marker="o", linestyle="",
                       markerfacecolor=INK_MUTED, label="fine-tuned + NWP")]
    fig.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Fine-tuned vs zero-shot Chronos-2 + NWP by observed level, H = {lead} h, "
                 "12 stations", color=INK, fontsize=11, x=0.06, ha="left", y=1.0)
    return _save(fig, path)


def main() -> None:  # pragma: no cover - file IO entry point
    import matplotlib

    matplotlib.use("Agg")
    from pm25.paths import for_year

    lead = max(HORIZONS)
    preds = {y: _load_pair(Path(for_year(PREDICTIONS_DIR, y)), tuple(FT_DIAG_MODELS),
                           ALL_STATIONS) for y in TEST_YEARS}
    levels = level_table(preds, lead=lead)
    contrib = contribution_table(preds, lead=lead)
    levels.to_csv(Path(TABLES_DIR) / "ft_levels.csv", index=False)
    contrib.to_csv(Path(TABLES_DIR) / "ft_contribution.csv", index=False)
    print(levels.round(3).to_string(index=False))
    print(contrib.round(3).to_string(index=False))
    print(plot_ft_diagnosis(levels, contrib, Path(FIGURES_DIR) / f"ft_diagnosis_h{lead}.png",
                            lead))


if __name__ == "__main__":  # pragma: no cover
    main()
