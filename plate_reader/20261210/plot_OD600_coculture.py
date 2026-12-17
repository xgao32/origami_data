#!/usr/bin/env python3
"""Plot raw OD600 readings by sample from one or more plate-reader exports."""

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


TITLE = (
    "OD600 coculture of HEK293 and E.coli in DMEM with Gentamicin after 17hrs"
)


def normalize_well(well: str) -> str:
    match = re.fullmatch(r"([A-Z]+)0*(\d+)", well.strip().upper())
    if not match:
        raise ValueError(f"Unexpected well name: {well!r}")
    return f"{match.group(1)}{int(match.group(2))}"


def read_sample_names(path: Path) -> dict[str, str]:
    well_names = {}
    with path.open(encoding="utf-8-sig") as sample_file:
        for line in sample_file:
            fields = line.split(maxsplit=2)
            if len(fields) == 3:
                well_names[normalize_well(fields[0])] = fields[2].strip()
    return well_names


def display_label(name: str) -> str:
    match = re.fullmatch(r"HEK293_(.+)_gentamicin", name)
    if not match:
        return name.replace("_", " ")

    treatment = match.group(1)
    ecoli_match = re.fullmatch(r"(.+?)ecoli_(.+)", treatment)
    if ecoli_match:
        ecoli, gentamicin = ecoli_match.groups()
        return f"{ecoli} E.coli {gentamicin} microg/microL Gentamicin"
    return f"{treatment} microg/microL Gentamicin"


def read_observations(
    csv_path: Path, sample_names_path: Path
) -> dict[str, list[tuple[str, float]]]:
    well_names = read_sample_names(sample_names_path)
    csv_text = csv_path.read_text(encoding="utf-8-sig")
    header_line = next(
        (line for line in csv_text.splitlines() if line.strip().startswith("Well")),
        None,
    )
    if header_line is None:
        raise ValueError(f"Could not find a Well header in {csv_path}")
    delimiter = ";" if header_line.count(";") > header_line.count(",") else ","
    rows = list(csv.reader(csv_text.splitlines(), delimiter=delimiter))

    header_index = next(
        (i for i, row in enumerate(rows) if row and row[0].strip() == "Well"),
        None,
    )
    if header_index is None:
        raise ValueError(f"Could not find a Well header in {csv_path}")

    samples = defaultdict(list)
    for row in rows[header_index + 1 :]:
        if len(row) < 3 or not row[0].strip() or not row[2].strip():
            continue
        well = normalize_well(row[0])
        if well not in well_names:
            raise ValueError(f"No sample name found for well {well}")
        label = display_label(well_names[well])
        if label.casefold() == "old media":
            continue
        samples[label].append(
            (row[0].strip().upper(), float(row[2].replace(",", ".")))
        )

    if not samples:
        raise ValueError(f"No OD600 readings found in {csv_path}")
    return samples


def plot_samples(
    samples: dict[str, list[tuple[str, float]]],
    output_path: Path,
    title: str = TITLE,
) -> None:
    labels = sorted(
        samples,
        key=lambda label: (
            (label.partition(": ")[2] if ": " in label else label)
            .casefold()
            == "medium control",
            (label.partition(": ")[2] if ": " in label else label).casefold(),
            label.casefold(),
        ),
    )
    figure_height = max(7, len(labels) * 0.66)
    figure, axis = plt.subplots(figsize=(13, figure_height), layout="constrained")
    plate_names = sorted(
        {label.split(":", maxsplit=1)[0] for label in labels if ":" in label}
    )
    plate_colors = {
        plate: plt.get_cmap("tab10")(index)
        for index, plate in enumerate(plate_names)
    }

    for y, label in enumerate(labels):
        observations = samples[label]
        values = [value for _, value in observations]
        plate = label.split(":", maxsplit=1)[0] if ":" in label else None
        color = plate_colors.get(plate, "#3976a8")
        spacing = (
            min(0.21, 0.42 / (len(observations) - 1))
            if len(observations) > 1
            else 0
        )
        offsets = [
            0.15 + index * spacing for index in range(len(observations))
        ]
        axis.scatter(
            values,
            [y + offset for offset in offsets],
            s=300,
            color=color,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        for (well, value), offset in zip(observations, offsets):
            axis.annotate(
                well,
                (value, y + offset),
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                fontweight="bold",
                zorder=5,
            )
        mean_value = statistics.mean(values)
        axis.plot(
            [mean_value, mean_value],
            [y - 0.12, y + 0.12],
            color="#bd3d32",
            linewidth=4.5,
            solid_capstyle="butt",
            zorder=4,
        )

    axis.set_yticks(
        range(len(labels)),
        [
            label.partition(": ")[2] if ": " in label else label
            for label in labels
        ],
    )
    axis.invert_yaxis()
    axis.set_xlabel("OD600", fontsize=13)
    axis.set_ylabel("Sample", fontsize=15)
    axis.set_title(title, fontsize=22, pad=14)
    axis.grid(axis="x", color="#d9d9d9", linewidth=0.8, alpha=0.75)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, labelsize=12)
    axis.tick_params(axis="x", labelsize=10)
    axis.margins(x=0.06, y=0.04)

    legend_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=13,
            markerfacecolor=plate_colors[plate],
            markeredgecolor="white",
            label=f"{plate} wells" if plate_names else "Data points",
        )
        for plate in plate_names
    ] or [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=13,
            markerfacecolor="#3976a8",
            markeredgecolor="white",
            label="Data points",
        )
    ]
    legend_handles.append(
        Line2D(
            [],
            [],
            marker="|",
            linestyle="none",
            markersize=20,
            markeredgewidth=4.5,
            color="#bd3d32",
            label="Mean",
        )
    )
    axis.legend(handles=legend_handles, frameon=False, loc="best", fontsize=12)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=script_directory / "TRno659.CSV",
        help="raw plate-reader CSV input",
    )
    parser.add_argument(
        "--sample-names",
        type=Path,
        default=script_directory / "20261210_HEK293_ecoli_OD600_sample_names.txt",
        help="well-to-sample-name mapping file",
    )
    parser.add_argument(
        "--plate",
        action="append",
        nargs=2,
        metavar=("CSV", "SAMPLE_NAMES"),
        help="CSV and well-to-sample mapping pair; repeat to combine plates",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=script_directory / "TRno659_OD600_dot_plot.png",
        help="output PNG path",
    )
    parser.add_argument(
        "--title",
        default=TITLE,
        help="plot title",
    )
    args = parser.parse_args()

    plates = args.plate or [(args.csv, args.sample_names)]
    samples = {}
    for csv_path, sample_names_path in plates:
        plate_samples = read_observations(
            Path(csv_path), Path(sample_names_path)
        )
        for label, values in plate_samples.items():
            if len(plates) > 1:
                label = f"{Path(csv_path).stem}: {label}"
            samples[label] = values

    plot_samples(samples, args.output, args.title)
    print(f"Saved plot to {args.output} ({sum(map(len, samples.values()))} readings)")


if __name__ == "__main__":
    main()
