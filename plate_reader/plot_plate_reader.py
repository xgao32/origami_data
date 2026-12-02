#!/usr/bin/env python3
"""Plot plate-reader growth curves from raw or corrected CSV exports."""

import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_INPUT = Path(__file__).with_name("clariostar_ecoli_growth_curve_corrected.csv")
EXCLUDED_SAMPLES = re.compile(r"\b[XS]4\b", re.IGNORECASE)


def _is_excluded(label: str) -> bool:
    return EXCLUDED_SAMPLES.search(label) is not None


def _legend_label(condition: str) -> str:
    normalized = condition.casefold()
    if "positive control" in normalized:
        return "LB"
    if "negative control" in normalized:
        return "1x PBS"
    if re.search(r"\bsample\s+(?:x1|s1)\b", normalized):
        return "DMEM"
    if re.search(r"\bsample\s+(?:x2|s2)\b", normalized):
        return "DMEM with HEPES"
    return condition


def _read_tidy_csv(path: Path, value_column: str):
    observations = []
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"time_hours", "condition", "well", value_column}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Expected columns in tidy CSV: {', '.join(sorted(required))}")
        for row in reader:
            condition = row["condition"].strip()
            if not condition or _is_excluded(condition):
                continue
            value = float(row[value_column])
            time_hours = float(row["time_hours"])
            if math.isfinite(value) and math.isfinite(time_hours):
                observations.append((condition, row["well"].strip(), time_hours, value))
    return observations


def _read_instrument_csv(path: Path):
    observations = []
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.reader(csv_file, delimiter=";"))

    header_index = next(
        (index for index, row in enumerate(rows) if row and row[0].strip() == "Well"),
        None,
    )
    if header_index is None or header_index + 1 >= len(rows):
        raise ValueError("Could not find the raw instrument CSV's Well/Time header")

    time_row = rows[header_index + 1]
    time_seconds = [float(value) for value in time_row[2:] if value.strip()]
    for row in rows[header_index + 2 :]:
        if len(row) < 3 or not row[0].strip() or not row[1].strip():
            continue
        well, condition = row[0].strip(), row[1].strip()
        if _is_excluded(condition):
            continue
        for time_s, raw_value in zip(time_seconds, row[2:]):
            if not raw_value.strip():
                continue
            value = float(raw_value.replace(",", "."))
            if math.isfinite(value):
                observations.append((condition, well, time_s / 3600, value))
    return observations


def load_observations(path: Path, value_column: str):
    with path.open(encoding="utf-8-sig") as csv_file:
        first_line = csv_file.readline()
    if "time_hours" in first_line and "condition" in first_line:
        observations = _read_tidy_csv(path, value_column)
        if value_column == "corrected_od600" and any(
            "positive control" in condition.casefold()
            for condition, _, _, _ in observations
        ):
            raw_stem = path.stem.removesuffix("_corrected")
            raw_path = path.with_name(f"{raw_stem}.CSV")
            if not raw_path.is_file():
                raise ValueError(
                    "Could not find the raw instrument CSV needed to correct "
                    f"the positive control: {raw_path}"
                )
            observations = _correct_positive_control_with_blanks(
                observations, _read_instrument_csv(raw_path)
            )
        return observations
    return _read_instrument_csv(path)


def _correct_positive_control_with_blanks(observations, raw_observations):
    blank_values = defaultdict(list)
    positive_values = {}
    for condition, well, time_hours, value in raw_observations:
        time_seconds = round(time_hours * 3600)
        if "blank" in condition.casefold():
            blank_values[time_seconds].append(value)
        elif "positive control" in condition.casefold():
            positive_values[(well, time_seconds)] = value

    blank_means = {
        time_seconds: statistics.mean(values)
        for time_seconds, values in blank_values.items()
    }
    if not blank_means:
        raise ValueError("No blank samples found in the raw instrument CSV")

    corrected = []
    for condition, well, time_hours, value in observations:
        if "positive control" not in condition.casefold():
            corrected.append((condition, well, time_hours, value))
            continue

        time_seconds = round(time_hours * 3600)
        key = (well, time_seconds)
        if key not in positive_values or time_seconds not in blank_means:
            raise ValueError(
                "Could not match positive-control and blank readings at "
                f"{time_seconds} seconds for well {well}"
            )
        condition = re.sub(
            r"\s*\(corrected by[^)]*\)",
            " (corrected by Blank mean)",
            condition,
            flags=re.IGNORECASE,
        )
        corrected.append(
            (
                condition,
                well,
                time_hours,
                positive_values[key] - blank_means[time_seconds],
            )
        )
    return corrected


def plot_growth_curves(observations, output_path: Path, source_name: str):
    grouped = defaultdict(lambda: defaultdict(list))
    well_names = defaultdict(set)
    for condition, well, time_hours, value in observations:
        grouped[condition][time_hours].append(value)
        well_names[condition].add(well)

    if not grouped:
        raise ValueError("No plot data found after excluding S4 and X4")

    figure, axis = plt.subplots(figsize=(13, 8), layout="constrained")
    colors = plt.get_cmap("tab10")
    for color_index, condition in enumerate(sorted(grouped)):
        color = colors(color_index % 10)
        time_points = sorted(grouped[condition])
        mean_values = [statistics.mean(grouped[condition][time]) for time in time_points]
        std_values = [
            statistics.stdev(grouped[condition][time])
            if len(grouped[condition][time]) > 1
            else 0.0
            for time in time_points
        ]

        wells = sorted(well_names[condition])
        well_offsets = {
            well: (index - (len(wells) - 1) / 2) * 0.012
            for index, well in enumerate(wells)
        }
        for well in wells:
            well_points = [
                (time, value)
                for condition_name, well_name, time, value in observations
                if condition_name == condition and well_name == well
            ]
            axis.scatter(
                [time + well_offsets[well] for time, _ in well_points],
                [value for _, value in well_points],
                s=30,
                color=color,
                alpha=0.58,
                edgecolors="white",
                linewidths=0.45,
                zorder=2,
            )

        axis.plot(
            time_points,
            mean_values,
            color=color,
            linewidth=2.8,
            marker="o",
            markersize=4,
            label=f"{_legend_label(condition)} (mean, n={len(wells)})",
            zorder=3,
        )
        axis.fill_between(
            time_points,
            [mean - std for mean, std in zip(mean_values, std_values)],
            [mean + std for mean, std in zip(mean_values, std_values)],
            color=color,
            alpha=0.14,
            linewidth=0,
            zorder=1,
        )

    figure.suptitle("E. coli growth curves", fontsize=20)
    axis.set_title(source_name.replace("_", " "), fontsize=12, pad=10)
    axis.set_xlabel("Time (hours)", fontsize=16)
    axis.set_ylabel("OD600", fontsize=16)
    axis.tick_params(axis="both", labelsize=13)
    axis.grid(True, color="#d9d9d9", linewidth=0.8, alpha=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=11, frameon=False, loc="best")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help="raw instrument CSV or tidy corrected CSV",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="PNG output path (defaults beside the input CSV)",
    )
    parser.add_argument(
        "--value-column",
        default="corrected_od600",
        choices=("corrected_od600", "raw_od600", "background_mean_od600"),
        help="measurement column for tidy corrected CSV input",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input CSV does not exist: {args.input}")

    output_path = args.output or args.input.with_name(f"{args.input.stem}_plot.png")
    observations = load_observations(args.input, args.value_column)
    plot_growth_curves(observations, output_path, args.input.stem)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()