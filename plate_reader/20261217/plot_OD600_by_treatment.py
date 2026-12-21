#!/usr/bin/env python3
"""Plot plate-reader OD600 by gentamicin dose and E. coli inoculum."""

import csv
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


DIRECTORY = Path(__file__).resolve().parent
PLATES = (
    ("TRno429", DIRECTORY / "TRno429.CSV", DIRECTORY / "TRno429_well_conditions.txt"),
    ("TRno430", DIRECTORY / "TRno430.CSV", DIRECTORY / "TRno430_well_conditions.txt"),
)
GENTAMICIN_DOSES = (0, 0.1, 1, 10)
ECOLI_AMOUNTS = (0, 1e3, 1e4, 1e5, 5e5)
PLATE_MARKERS = {"TRno429": "o", "TRno430": "s"}


@dataclass(frozen=True)
class Observation:
    plate: str
    well: str
    gentamicin_ul: float
    ecoli_count: float
    od600: float


def normalize_well(well: str) -> str:
    match = re.fullmatch(r"([A-Z]+)0*(\d+)", well.strip().upper())
    if not match:
        raise ValueError(f"Unexpected well name: {well!r}")
    return f"{match.group(1)}{int(match.group(2)):02d}"


def read_conditions(path: Path) -> dict[str, tuple[float, float]]:
    conditions = {}
    with path.open(encoding="utf-8-sig") as conditions_file:
        for line in conditions_file:
            fields = line.split(maxsplit=2)
            if len(fields) != 3:
                continue
            well, _, description = fields
            if not description.casefold().startswith("hek293"):
                continue
            ecoli = re.search(r"E\.\s*coli\s+([\d.eE+-]+)", description, re.IGNORECASE)
            if not ecoli:
                if not re.search(r"no\s+E\.\s*coli", description, re.IGNORECASE):
                    raise ValueError(
                        f"Could not parse E. coli amount for {well}: {description}"
                    )
                ecoli_count = 0.0
            else:
                ecoli_count = float(ecoli.group(1))
            gentamicin = re.search(
                r"gentamicin\s+([\d.]+)\s*uL", description, re.IGNORECASE
            )
            gentamicin_ul = float(gentamicin.group(1)) if gentamicin else 0.0
            conditions[normalize_well(well)] = (gentamicin_ul, ecoli_count)
    return conditions


def read_od600(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8-sig")
    header_line = next(
        (line for line in text.splitlines() if line.strip().startswith("Well,")),
        None,
    )
    delimiter = "," if header_line is None or header_line.count(",") >= header_line.count(";") else ";"
    rows = list(csv.reader(text.splitlines(), delimiter=delimiter))
    header_index = next(
        (index for index, row in enumerate(rows) if row and row[0].strip() == "Well"),
        None,
    )
    if header_index is None:
        raise ValueError(f"Could not find a Well header in {path}")

    readings = {}
    for row in rows[header_index + 1 :]:
        if len(row) < 3 or not row[0].strip() or not row[2].strip():
            continue
        well = normalize_well(row[0])
        readings[well] = float(row[2].strip().replace(",", "."))
    if not readings:
        raise ValueError(f"No OD600 readings found in {path}")
    return readings


def load_observations() -> list[Observation]:
    observations = []
    for plate, csv_path, conditions_path in PLATES:
        conditions = read_conditions(conditions_path)
        readings = read_od600(csv_path)
        for well, (gentamicin_ul, ecoli_count) in conditions.items():
            if well not in readings:
                raise ValueError(f"No OD600 reading for {plate} well {well}")
            observations.append(
                Observation(
                    plate, well, gentamicin_ul, ecoli_count, readings[well]
                )
            )
    if not observations:
        raise ValueError("No HEK293 + E. coli observations found")
    return observations


def plot_treatment(
    observations: list[Observation],
    output_path: Path,
    *,
    x_values: tuple[float, ...],
    x_labels: list[str],
    x_attribute: str,
    series_values: tuple[float, ...],
    series_attribute: str,
    series_labels: list[str],
    x_label: str,
    series_label: str,
) -> None:
    figure, axis = plt.subplots(figsize=(13, 8), layout="constrained")
    x_positions = {value: index for index, value in enumerate(x_values)}
    series_offsets = {
        value: (index - (len(series_values) - 1) / 2) * 0.16
        for index, value in enumerate(series_values)
    }
    series_colors = plt.get_cmap("tab10")
    grouped_observations: dict[float, dict[float, list[Observation]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for observation in observations:
        x_value = getattr(observation, x_attribute)
        series_value = getattr(observation, series_attribute)
        grouped_observations[series_value][x_value].append(observation)

    for series_index, series_value in enumerate(series_values):
        color = series_colors(series_index)
        for x_value in x_values:
            points = grouped_observations[series_value].get(x_value, [])
            if not points:
                continue
            center = x_positions[x_value] + series_offsets[series_value]
            jitter = 0.025
            point_offsets = [
                (index - (len(points) - 1) / 2) * jitter
                for index in range(len(points))
            ]
            for observation, offset in zip(points, point_offsets):
                point_x = center + offset
                axis.scatter(
                    point_x,
                    observation.od600,
                    s=300,
                    color=color,
                    marker=PLATE_MARKERS[observation.plate],
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=3,
                )
                axis.annotate(
                    observation.well,
                    (point_x, observation.od600),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                    fontweight="bold",
                    zorder=4,
                )
            mean_y = statistics.mean(point.od600 for point in points)
            axis.plot(
                center,
                mean_y,
                linestyle="none",
                marker="_",
                color=color,
                markersize=14,
                markeredgewidth=2,
                zorder=5,
            )

    axis.set_xticks(range(len(x_values)), x_labels)
    axis.set_xlim(-0.5, len(x_values) - 0.5)
    axis.set_xlabel(x_label, fontsize=14)
    axis.set_ylabel("OD600", fontsize=14)
    axis.set_title(f"OD600 by {x_label.lower()}", fontsize=19, pad=14)
    axis.tick_params(axis="both", labelsize=11)
    axis.grid(axis="y", color="#d9d9d9", linewidth=0.8, alpha=0.75)
    axis.spines[["top", "right"]].set_visible(False)

    series_handles = [
        Line2D(
            [],
            [],
            color=series_colors(index),
            marker="_",
            markeredgewidth=2,
            markersize=14,
            linestyle="none",
            label=label,
        )
        for index, label in enumerate(series_labels)
    ]
    plate_handles = [
        Line2D(
            [],
            [],
            marker=PLATE_MARKERS[plate],
            linestyle="none",
            markersize=9,
            markerfacecolor="#666666",
            markeredgecolor="white",
            label=f"{plate} wells",
        )
        for plate in sorted(PLATE_MARKERS)
    ]
    mean_handle = Line2D(
        [],
        [],
        color="#444444",
        marker="_",
        markersize=12,
        markeredgewidth=2,
        linestyle="none",
        label="Mean (bar)",
    )
    axis.legend(
        handles=series_handles + [mean_handle] + plate_handles,
        frameon=False,
        loc="best",
        fontsize=10,
        title=series_label,
        title_fontsize=11,
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    observations = load_observations()
    plot_treatment(
        observations,
        DIRECTORY / "TRno429_TRno430_OD600_vs_gentamicin.png",
        x_values=GENTAMICIN_DOSES,
        x_labels=["0", "0.1", "1", "10"],
        x_attribute="gentamicin_ul",
        series_values=ECOLI_AMOUNTS,
        series_attribute="ecoli_count",
        series_labels=["1e3 E. coli", "1e4 E. coli", "1e5 E. coli", "5e5 E. coli"],
        x_label="Gentamicin stock added (µL of 1 mg/mL)",
        series_label="E. coli added (cells)",
    )
    plot_treatment(
        observations,
        DIRECTORY / "TRno429_TRno430_OD600_vs_ecoli.png",
        x_values=ECOLI_AMOUNTS,
        x_labels=["0", "1e3", "1e4", "1e5", "5e5"],
        x_attribute="ecoli_count",
        series_values=GENTAMICIN_DOSES,
        series_attribute="gentamicin_ul",
        series_labels=["0 µL", "0.1 µL", "1 µL", "10 µL"],
        x_label="E. coli added (cells)",
        series_label="Gentamicin stock added (µL of 1 mg/mL)",
    )
    print(f"Saved two plots from {len(observations)} well readings in {DIRECTORY}")


if __name__ == "__main__":
    main()
