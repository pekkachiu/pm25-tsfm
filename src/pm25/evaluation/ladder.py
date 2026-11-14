""""Closing the gap" figure: Chronos-2 vs XGBoost with the same inputs, step by step.

Each step of GAP_LADDER adds information (covariates, NWP wind) or fine-tuning to Chronos-2
and compares it with XGBoost given the same inputs. Gaps and p-values come straight from the
Diebold-Mariano tables of every test year, so the figure matches the report tables.

    uv run python -m pm25.evaluation.ladder
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pm25.config import FIGURES_DIR, GAP_LADDER, HORIZONS, TABLES_DIR, TEST_YEARS
from pm25.evaluation.analysis import SIGNIFICANCE_LEVEL
from pm25.evaluation.figures import GRID, INK, INK_MUTED, SURFACE, _save, _style

# Categorical slots 1-2 of the validated palette, one per test year (newest first).
YEAR_COLORS = ("#2a78d6", "#eb6834")
COLUMNS = ["year", "step", "label", "model", "baseline", "pct_change", "p_value", "significant"]


def ladder_table(dm_by_year: dict[int, pd.DataFrame], steps=GAP_LADDER,
                 lead: int = max(HORIZONS)) -> pd.DataFrame:
    """One row per (test year, step): % MAE change of the step's model vs its baseline."""
    rows = []
    for year, dm in dm_by_year.items():
        at_lead = dm[dm["lead"] == lead]
        for step, (label, model, baseline) in enumerate(steps):
            match = at_lead[(at_lead["model"] == model) & (at_lead["baseline"] == baseline)]
            if len(match) != 1:
                raise ValueError(f"{year} H={lead}: expected one DM test for {model} vs "
                                 f"{baseline}, found {len(match)}")
            test = match.iloc[0]
            rows.append({
                "year": int(year), "step": step, "label": label, "model": model,
                "baseline": baseline, "pct_change": float(test["pct_change"]),
                "p_value": float(test["p_value"]),
                "significant": bool(test["p_value"] < SIGNIFICANCE_LEVEL),
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def label_above(y: np.ndarray, others: np.ndarray | None = None) -> np.ndarray:
    """Put a point's label above it when it is a peak (at least the mean of its neighbours)
    or above every other series at that step; below otherwise. Labels then sit away from
    both its own connecting segments and the other series."""
    above = []
    for i, yi in enumerate(y):
        neighbours = [y[j] for j in (i - 1, i + 1) if 0 <= j < len(y)]
        peak = not neighbours or yi >= np.mean(neighbours)
        upper = others is not None and yi >= others[i]
        above.append(bool(peak or upper))
    return np.array(above, dtype=bool)


def _draw_year(ax, data: pd.DataFrame, color: str, offset: float, side: int,
               others: np.ndarray | None) -> None:
    """One test year's line; labels go diagonally out on `side` (-1 left, +1 right)."""
    x = data["step"].to_numpy() + offset
    ha = "right" if side < 0 else "left"
    y = data["pct_change"].to_numpy()
    ax.plot(x, y, color=color, linewidth=2, zorder=2)
    for xi, yi, up, sig, p in zip(x, y, label_above(y, others), data["significant"], data["p_value"]):
        ax.scatter(xi, yi, s=64, zorder=3, linewidths=2, edgecolors=color,
                   facecolors=color if sig else SURFACE)
        ax.annotate(f"{yi:+.1f}%", (xi, yi), textcoords="offset points", fontsize=9,
                    xytext=(6 * side, 9 if up else -9), ha=ha,
                    va="bottom" if up else "top", color=INK)
        if not sig:
            ax.annotate(f"n.s. ({_p_text(p)})", (xi, yi), textcoords="offset points",
                        xytext=(6 * side, -9 if up else -23), ha=ha, va="top",
                        fontsize=8, color=INK_MUTED)  # always below: clear of the zero line


def plot_gap_ladder(table: pd.DataFrame, path: Path, lead: int = max(HORIZONS)) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    years = sorted(table["year"].unique(), reverse=True)
    steps = table.drop_duplicates("step").sort_values("step")
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=SURFACE)
    _style(ax)
    ax.axhline(0, color=INK, linewidth=1.2, zorder=1)
    ax.text(-0.45, 0.25, "XGBoost with the same inputs", va="bottom", ha="left",
            fontsize=8, color=INK_MUTED)
    lo = min(table["pct_change"].min() - 2.5, -4)
    ax.axhspan(lo, 0, color=GRID, alpha=0.35, zorder=0, linewidth=0)
    ax.text(-0.45, lo + 0.4, "Chronos-2 better", fontsize=8, color=INK_MUTED, va="bottom")
    offsets = np.linspace(-0.15, 0.15, len(years)) if len(years) > 1 else [0.0]
    sides = (-1, 1) if len(years) > 1 else (1,)
    wide = table.pivot(index="step", columns="year", values="pct_change").sort_index()
    for year, color, offset, side in zip(years, YEAR_COLORS, offsets, sides):
        rest = wide.drop(columns=year)
        others = rest.max(axis=1).to_numpy() if not rest.empty else None
        _draw_year(ax, table[table["year"] == year].sort_values("step"), color, offset, side,
                   others)
    ax.set_xticks(steps["step"], steps["label"])
    ax.set_xlim(-0.5, len(steps) - 0.5)
    ax.set_ylim(lo, table["pct_change"].max() + 2.5)
    ax.set_ylabel("MAE gap vs XGBoost (%)\npositive = Chronos-2 worse", color=INK_MUTED,
                  fontsize=9)
    ax.set_title(f"Closing the gap: Chronos-2 vs XGBoost, H = {lead} h, 12 stations",
                 color=INK, fontsize=11, loc="left")
    handles = [Line2D([], [], color=c, marker="o", linewidth=2, label=f"Test year {y}")
               for y, c in zip(years, YEAR_COLORS)]
    handles += [Line2D([], [], color=INK_MUTED, marker="o", linestyle="", markerfacecolor=INK_MUTED,
                       label=f"significant (DM, p < {SIGNIFICANCE_LEVEL})"),
                Line2D([], [], color=INK_MUTED, marker="o", linestyle="",
                       markerfacecolor=SURFACE, label="not significant")]
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    return _save(fig, path)


def main() -> None:  # pragma: no cover - file IO entry point
    import matplotlib

    matplotlib.use("Agg")
    from pm25.paths import for_year

    dm_by_year = {}
    for year in TEST_YEARS:
        path = Path(for_year(TABLES_DIR, year)) / "dm_tests.csv"
        if path.exists():
            dm_by_year[year] = pd.read_csv(path)
    table = ladder_table(dm_by_year)
    out = Path(FIGURES_DIR)
    table.to_csv(Path(TABLES_DIR) / "gap_ladder.csv", index=False)
    print(table[["year", "model", "baseline", "pct_change", "p_value"]].round(4).to_string())
    print(plot_gap_ladder(table, out / "gap_ladder_h24.png"))


if __name__ == "__main__":  # pragma: no cover
    main()
