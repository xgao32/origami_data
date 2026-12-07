#!/usr/bin/env python3
"""Plot plate-reader growth curves from CSV exports or folders containing one export."""

import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


EXCLUDED_SAMPLES = re.compile(r"\b[XS][56]\b", re.IGNORECASE)
EXCLUDED_WELLS = {"E11"}
PLOTTED_CONDITIONS = {
    "1x PBS",
    "LB",
    "DMEM",
    "DMEM with HEPES",
    "DMEM with antibiotics",
}


def _is_excluded(label: str) -> bool:
    return EXCLUDED_SAMPLES.search(label) is not None


def _is_excluded_well(well: str) -> bool:
    return well.strip().upper() in EXCLUDED_WELLS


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
    if re.search(r"\bsample\s+(?:x3|s3)\b", normalized):
        return "DMEM with antibiotics"
    return condition


def _is_plotted_condition(condition: str) -> bool:
    return _legend_label(condition) in PLOTTED_CONDITIONS


def _read_tidy_csv(path: Path, value_column: str):
    observations = []
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"time_hours", "condition", "well", value_column}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Expected columns in tidy CSV: {', '.join(sorted(required))}")
        for row in reader:
            condition = row["condition"].strip()
            well = row["well"].strip()
            if not condition or _is_excluded(condition) or _is_excluded_well(well):
                continue
            value = float(row[value_column])
            time_hours = float(row["time_hours"])
            if math.isfinite(value) and math.isfinite(time_hours):
                observations.append((condition, well, time_hours, value))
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

    measurement_header = (
        rows[header_index][2].strip() if len(rows[header_index]) > 2 else ""
    )
    measurement_count = 0
    for column_header in rows[header_index][2:]:
        if column_header.strip() != measurement_header:
            break
        measurement_count += 1

    time_row = rows[header_index + 1]
    time_seconds = [
        float(value)
        for value in time_row[2 : 2 + measurement_count]
        if value.strip()
    ]
    for row in rows[header_index + 2 :]:
        if len(row) < 3 or not row[0].strip() or not row[1].strip():
            continue
        well, condition = row[0].strip(), row[1].strip()
        if _is_excluded(condition) or _is_excluded_well(well):
            continue
        for time_s, raw_value in zip(
            time_seconds, row[2 : 2 + measurement_count]
        ):
            if not raw_value.strip():
                continue
            value = float(raw_value.replace(",", "."))
            if math.isfinite(value):
                observations.append((condition, well, time_s / 3600, value))
    return observations


def _read_instrument_metadata(path: Path):
    metadata = {}
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        rows = csv.reader(csv_file, delimiter=";")
        for _ in range(2):
            for field in next(rows, []):
                if ":" not in field:
                    continue
                label, value = field.split(":", 1)
                normalized_label = label.strip().casefold()
                if normalized_label in {"test name", "date"}:
                    metadata[normalized_label] = value.strip()
    return metadata


def load_observations(path: Path, value_column: str):
    with path.open(encoding="utf-8-sig") as csv_file:
        first_line = csv_file.readline()
    if "time_hours" in first_line and "condition" in first_line:
        observations = _read_tidy_csv(path, value_column)
    else:
        observations = _read_instrument_csv(path)
    return _correct_by_baseline_means(observations)


def _correction_baseline(condition: str):
    normalized = condition.casefold()
    if re.search(r"\bstandard\s+s[1-4]\b", normalized):
        return None
    if "positive control" in normalized:
        return "S1"
    if normalized.strip() == "dmem" or re.search(
        r"\bsample\s+(?:x1|s1)\b", normalized
    ):
        return "S2"
    if normalized.strip() == "dmem with hepes" or re.search(
        r"\bsample\s+(?:x2|s2)\b", normalized
    ):
        return "S3"
    if re.search(r"\bsample\s+(?:x3|s3)\b", normalized):
        return "S4"
    return None


def _correct_by_baseline_means(observations):
    baseline_values = defaultdict(lambda: defaultdict(list))
    for condition, _, time_hours, value in observations:
        standard = re.search(r"\bstandard\s+s([1-4])\b", condition, re.IGNORECASE)
        if not standard:
            continue
        baseline = f"S{standard.group(1)}"
        time_seconds = round(time_hours * 3600)
        baseline_values[baseline][time_seconds].append(value)

    baseline_means = {
        baseline: {
            time_seconds: statistics.mean(values)
            for time_seconds, values in time_values.items()
        }
        for baseline, time_values in baseline_values.items()
    }

    corrected = []
    for condition, well, time_hours, value in observations:
        baseline = _correction_baseline(condition)
        if baseline is None:
            corrected.append((condition, well, time_hours, value))
            continue

        time_seconds = round(time_hours * 3600)
        if time_seconds not in baseline_means.get(baseline, {}):
            raise ValueError(
                f"Missing Standard {baseline} reading at {time_seconds} seconds "
                f"for {condition!r}, well {well}"
            )
        condition = re.sub(
            r"\s*\(corrected by[^)]*\)",
            "",
            condition,
            flags=re.IGNORECASE,
        ).strip()
        corrected.append(
            (
                f"{condition} (corrected by Standard {baseline})",
                well,
                time_hours,
                value - baseline_means[baseline][time_seconds],
            )
        )
    return corrected


def plot_growth_curves(
    observations, output_path: Path, source_name: str, title_details: str = ""
):
    plot_observations = [
        observation
        for observation in observations
        if _is_plotted_condition(observation[0])
    ]
    grouped = defaultdict(lambda: defaultdict(list))
    well_names = defaultdict(set)
    for condition, well, time_hours, value in plot_observations:
        grouped[condition][time_hours].append(value)
        well_names[condition].add(well)

    if not grouped:
        raise ValueError("No plot data found for PBS, LB, DMEM, or DMEM with HEPES")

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
                for condition_name, well_name, time, value in plot_observations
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

    title = "E. coli growth curves"
    if title_details:
        title = f"{title} - {title_details}"
    figure.suptitle(title, fontsize=20)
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
        type=Path,
        help="folder with one CSV, raw instrument CSV, or tidy corrected CSV",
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
    input_path = args.input
    if input_path.is_dir():
        csv_files = sorted(
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.casefold() == ".csv"
        )
        if len(csv_files) != 1:
            parser.error(
                f"expected exactly one CSV in input folder {input_path}, "
                f"found {len(csv_files)}"
            )
        input_path = csv_files[0]
    elif not input_path.is_file():
        parser.error(f"input CSV or folder does not exist: {input_path}")

    output_path = args.output or input_path.with_name(f"{input_path.stem}_plot.png")
    observations = load_observations(input_path, args.value_column)
    metadata = _read_instrument_metadata(input_path)
    title_details = " - ".join(
        metadata[key] for key in ("test name", "date") if metadata.get(key)
    )
    plot_growth_curves(
        observations, output_path, input_path.stem, title_details
    )
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()