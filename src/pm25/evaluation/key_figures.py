"""Key report figures: per-station gap of fine-tuned Chronos-2 vs XGBoost + NWP, and 80%
interval coverage before / after ACI calibration. Both test years side by side.

    uv run python -m pm25.evaluation.key_figures   # after pm25.evaluation.analysis
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pm25.config import (
    ACI_FIGURE_MODELS,
    DM_HAC_LAG,
    FIGURES_DIR,
    HORIZONS,
    NOMINAL_COVERAGE,
    PREDICTIONS_DIR,
    REGION_ZH,
    STATION_EN,
    STATION_GAP_PAIR,
    STATIONS,
    TABLES_DIR,
    TEST_YEARS,
)
from pm25.evaluation.analysis import SIGNIFICANCE_LEVEL, diebold_mariano, loss_differential
from pm25.evaluation.figures import GRID, INK, INK_MUTED, SURFACE, _save, _style
from pm25.evaluation.ladder import YEAR_COLORS

REGION_OF = {s: region for region, stations in STATIONS.items() for s in stations}
ALL_STATIONS = tuple(s for stations in STATIONS.values() for s in stations)  # north -> south
REGION_EN = {"northern": "North", "central": "Central", "yunchianan": "Yun-Chia-Nan",
             "kaoping": "Kao-Ping"}
assert set(REGION_EN) == set(REGION_ZH)
STATION_COLUMNS = ["year", "station", "station_en", "region", "pct_change", "p_value",
                   "significant"]
ACI_COLUMNS = ["year", "model", "label", "coverage_raw", "coverage_aci", "width_change_pct"]


def station_gap_table(preds_by_year: dict[int, pd.DataFrame], model: str, baseline: str,
                      lead: int = max(HORIZONS), stations=ALL_STATIONS,
                      lag: int = DM_HAC_LAG) -> pd.DataFrame:
    """Per year and station: % MAE change of `model` vs `baseline` and its DM p-value."""
    rows = []
    for year, preds in preds_by_year.items():
        at_lead = preds[preds["lead"] == lead]
        for station in stations:
            sub = at_lead[at_lead["station"] == station]
            if not {model, baseline} <= set(sub["model"]):
                raise ValueError(f"{year} {station}: need predictions of {model} and {baseline}")
            d = loss_differential(sub, model, baseline, lead)
            base = sub[sub["model"] == baseline]
            base_mae = (base["q50"] - base["y"]).abs().mean()
            test = diebold_mariano(d, lag)
            rows.append({"year": int(year), "station": station, "station_en": STATION_EN[station],
                         "region": REGION_OF[station],
                         "pct_change": 100 * test["mean_diff"] / base_mae,
                         "p_value": test["p_value"],
                         "significant": bool(test["p_value"] < SIGNIFICANCE_LEVEL)})
    return pd.DataFrame(rows, columns=STATION_COLUMNS)


def aci_table(calib_by_year: dict[int, pd.DataFrame], models: dict[str, str] = ACI_FIGURE_MODELS,
              lead: int = max(HORIZONS)) -> pd.DataFrame:
    """Per year and model: coverage before / after ACI and the % change in mean width."""
    rows = []
    for year, calib in calib_by_year.items():
        at_lead = calib[calib["lead"] == lead].set_index("model")
        missing = set(models) - set(at_lead.index)
        if missing:
            raise ValueError(f"{year} H={lead}: missing calibration rows for {sorted(missing)}")
        for model, label in models.items():
            row = at_lead.loc[model]
            rows.append({"year": int(year), "model": model, "label": label,
                         "coverage_raw": float(row["coverage_raw"]),
                         "coverage_aci": float(row["coverage_aci"]),
                         "width_change_pct": 100 * (row["width_aci"] / row["width_raw"] - 1)})
    return pd.DataFrame(rows, columns=ACI_COLUMNS)


def _year_offsets(n: int, spread: float = 0.36) -> np.ndarray:
    return np.linspace(-spread / 2, spread / 2, n) if n > 1 else np.zeros(1)


def _year_legend(ax, years, extra) -> None:
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=c, marker="o", linestyle="", markersize=7,
                      label=f"Test year {y}") for y, c in zip(years, YEAR_COLORS)]
    ax.legend(handles=handles + extra, frameon=False, fontsize=8, labelcolor=INK,
              loc="upper left", bbox_to_anchor=(1.01, 1.0))


def _significance_handles():
    from matplotlib.lines import Line2D

    return [Line2D([], [], color=INK_MUTED, marker="o", linestyle="", markerfacecolor=INK_MUTED,
                   label=f"significant (DM, p < {SIGNIFICANCE_LEVEL})"),
            Line2D([], [], color=INK_MUTED, marker="o", linestyle="", markerfacecolor=SURFACE,
                   label="not significant")]


def plot_station_gap(table: pd.DataFrame, path: Path, lead: int = max(HORIZONS)) -> Path:
    """Dot plot, stations north (top) to south; one dot per test year."""
    import matplotlib.pyplot as plt

    years = sorted(table["year"].unique(), reverse=True)
    stations = list(dict.fromkeys(table["station"]))
    rows = {s: i for i, s in enumerate(stations)}
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(stations) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    lo = min(table["pct_change"].min() - 2, -2)
    hi = max(table["pct_change"].max() + 2, 2)
    ax.axvspan(lo, 0, color=GRID, alpha=0.35, zorder=0, linewidth=0)
    ax.axvline(0, color=INK, linewidth=1.2, zorder=1)
    for year, color, offset in zip(years, YEAR_COLORS, _year_offsets(len(years))):
        data = table[table["year"] == year]
        y = data["station"].map(rows).to_numpy() + offset
        faces = [color if sig else SURFACE for sig in data["significant"]]
        ax.scatter(data["pct_change"], y, s=56, zorder=3, linewidths=2, edgecolors=color,
                   facecolors=faces)
    regions = table.drop_duplicates("station").set_index("station")["region"]
    for k, (region, group) in enumerate(regions.groupby(regions, sort=False)):
        idx = [rows[s] for s in group.index]
        if k:
            ax.axhline(min(idx) - 0.5, color=GRID, linewidth=0.8, zorder=0)
        ax.text(hi, np.mean(idx), REGION_EN[region], ha="right", va="center", fontsize=8,
                color=INK_MUTED)
    names = table.drop_duplicates("station").set_index("station")["station_en"]
    ax.set_yticks(range(len(stations)), [names[s] for s in stations])
    ax.set_ylim(len(stations) - 0.5, -0.5)
    ax.set_xlim(lo, hi)
    ax.text(lo + 0.2, len(stations) - 0.6, "fine-tuned Chronos-2 better", fontsize=8,
            color=INK_MUTED, va="bottom")
    ax.set_xlabel("MAE change vs XGBoost + NWP (%), negative = fine-tuned Chronos-2 better",
                  color=INK_MUTED, fontsize=9)
    ax.set_title(f"Fine-tuned Chronos-2 + NWP vs XGBoost + NWP by station, H = {lead} h",
                 color=INK, fontsize=11, loc="left")
    _year_legend(ax, years, _significance_handles())
    return _save(fig, path)


def plot_aci_coverage(table: pd.DataFrame, path: Path, lead: int = max(HORIZONS),
                      nominal: float = NOMINAL_COVERAGE) -> Path:
    """Arrow from raw to ACI-calibrated coverage per model and test year."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    years = sorted(table["year"].unique(), reverse=True)
    labels = list(dict.fromkeys(table["label"]))
    rows = {lbl: i for i, lbl in enumerate(labels)}
    fig, ax = plt.subplots(figsize=(7.5, 0.62 * len(labels) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(nominal, color=INK, linewidth=1.2, zorder=1)
    ax.text(nominal - 0.001, -0.62, f"target {nominal:.0%}", ha="right", va="bottom",
            fontsize=8, color=INK)
    width_x = max(table["coverage_aci"].max(), nominal) + 0.03  # right-aligned column
    ax.text(width_x, -0.62, "interval\nwidth", ha="right", va="bottom", fontsize=8,
            color=INK_MUTED)
    for year, color, offset in zip(years, YEAR_COLORS, _year_offsets(len(years))):
        data = table[table["year"] == year]
        for _, r in data.iterrows():
            y = rows[r["label"]] + offset
            ax.annotate("", xy=(r["coverage_aci"], y), xytext=(r["coverage_raw"], y),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6,
                                    "shrinkA": 4, "shrinkB": 4}, zorder=2)
            ax.scatter(r["coverage_raw"], y, s=48, zorder=3, linewidths=1.8, edgecolors=color,
                       facecolors=SURFACE)
            ax.scatter(r["coverage_aci"], y, s=48, zorder=3, linewidths=1.8, edgecolors=color,
                       facecolors=color)
            ax.text(width_x, y, f"{r['width_change_pct']:+.0f}%", va="center", ha="right",
                    fontsize=8, color=INK_MUTED)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.75)
    lo = min(table["coverage_raw"].min(), nominal) - 0.01
    ax.set_xlim(lo, width_x + 0.004)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of observations inside the 80% interval (q10-q90)", color=INK_MUTED,
                  fontsize=9)
    ax.set_title(f"80% interval coverage before and after ACI calibration, H = {lead} h",
                 color=INK, fontsize=11, loc="left")
    extra = [Line2D([], [], color=INK_MUTED, marker="o", linestyle="", markerfacecolor=SURFACE,
                    label="raw model interval"),
             Line2D([], [], color=INK_MUTED, marker="o", linestyle="", markerfacecolor=INK_MUTED,
                    label="after ACI")]
    _year_legend(ax, years, extra)
    return _save(fig, path)


def _load_pair(pred_dir: Path, models, stations=ALL_STATIONS) -> pd.DataFrame:
    from pm25.data.io import read_predictions

    frames = [read_predictions(pred_dir / f"{s}__{m}.csv.gz") for s in stations for m in models]
    return pd.concat(frames, ignore_index=True)


def main() -> None:  # pragma: no cover - file IO entry point
    import matplotlib

    matplotlib.use("Agg")
    from pm25.paths import for_year

    lead = max(HORIZONS)
    preds = {y: _load_pair(Path(for_year(PREDICTIONS_DIR, y)), STATION_GAP_PAIR)
             for y in TEST_YEARS}
    stations = station_gap_table(preds, *STATION_GAP_PAIR, lead=lead)
    calib = {y: pd.read_csv(Path(for_year(TABLES_DIR, y)) / "calibration.csv")
             for y in TEST_YEARS}
    aci = aci_table(calib, lead=lead)
    tables, figures = Path(TABLES_DIR), Path(FIGURES_DIR)
    stations.to_csv(tables / "station_gap.csv", index=False)
    aci.to_csv(tables / "aci_coverage.csv", index=False)
    print(stations.round(4).to_string(index=False))
    print(aci.round(4).to_string(index=False))
    print(plot_station_gap(stations, figures / f"station_gap_h{lead}.png", lead))
    print(plot_aci_coverage(aci, figures / f"aci_coverage_h{lead}.png", lead))


if __name__ == "__main__":  # pragma: no cover
    main()
