"""Turn small pandas tables into charts embedded in the HTML report.

Charts are returned as base64 PNG strings so the report is one file that
can be e-mailed or opened anywhere without a folder of images next to it.
"""

import base64
import io

import matplotlib

matplotlib.use("Agg")  # draw to memory; no display needed on a server
import matplotlib.pyplot as plt
import pandas as pd

BLUE = "#2f6db5"
GREY = "#8a8f98"


def _to_base64(figure: plt.Figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode()


def _new_axes(title: str, width: float = 7, height: float = 3.6) -> tuple[plt.Figure, plt.Axes]:
    figure, axes = plt.subplots(figsize=(width, height))
    axes.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axes.spines[["top", "right"]].set_visible(False)
    return figure, axes


def bar(table: pd.DataFrame, x: str, y: str, title: str, y_label: str) -> str:
    """Vertical bars: one value per category."""
    figure, axes = _new_axes(title)
    axes.bar(table[x].astype(str), table[y], color=BLUE)
    axes.set_ylabel(y_label)
    axes.set_xlabel(x)
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    return _to_base64(figure)


def horizontal_bar(
    table: pd.DataFrame, label: str, value: str, title: str, x_label: str, decimals: int = 0
) -> str:
    """Horizontal bars, largest on top; readable with long category names."""
    figure, axes = _new_axes(title, height=0.3 * len(table) + 1.2)
    ordered = table.sort_values(value)
    axes.barh(ordered[label], ordered[value], color=BLUE)
    axes.set_xlabel(x_label)
    axes.xaxis.set_major_formatter(lambda number, _: f"{number:,.{decimals}f}")
    return _to_base64(figure)


def line_with_second_axis(table: pd.DataFrame, x: str, bars: str, line: str, title: str) -> str:
    """Bars for volume and a line for an average, on two y-axes."""
    figure, axes = _new_axes(title)
    axes.bar(table[x], table[bars], color=GREY, alpha=0.5)
    axes.set_ylabel("reviews")
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    second = axes.twinx()
    second.plot(table[x], table[line], color=BLUE, marker="o", markersize=3)
    second.set_ylabel("average stars", color=BLUE)
    second.set_ylim(1, 5)
    second.spines[["top"]].set_visible(False)
    return _to_base64(figure)


def range_by_group(table: pd.DataFrame, group: str, title: str, y_label: str) -> str:
    """Median as a dot with a bar from the 25th to the 75th percentile."""
    figure, axes = _new_axes(title)
    lower = table["median"] - table["p25"]
    upper = table["p75"] - table["median"]
    axes.errorbar(
        table[group].astype(str),
        table["median"],
        yerr=[lower, upper],
        fmt="o",
        color=BLUE,
        ecolor=GREY,
        elinewidth=6,
        capsize=0,
    )
    axes.set_ylabel(y_label)
    axes.set_xlabel(group)
    axes.set_ylim(bottom=0)
    return _to_base64(figure)
