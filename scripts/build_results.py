"""Rebuild the comparison, per-class IoUs, and rare-class errors from saved predictions and timings."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

MODELS = ("segformer_b0", "pidnet_s")
RESOLUTIONS = ("640x360", "1024x576", "1280x720")
RARE_CLASSES = ("rider", "motorcycle", "train")


def load_matrix(path):
    with path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.reader(stream))
    classes = records[0][1:]
    if len(classes) != 19 or len(set(classes)) != 19 or [r[0] for r in records[1:]] != classes:
        raise ValueError(f"Expected matching 19-class rows and columns in {path}")
    counts = [[int(n) for n in r[1:]] for r in records[1:]]
    if any(len(row) != len(classes) or min(row) < 0 for row in counts):
        raise ValueError(f"Invalid pixel counts in {path}")
    return classes, counts


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(raw, output):
    comparison, per_class, errors = [], [], []
    for model in MODELS:
        for resolution in RESOLUTIONS:
            folder = raw / model / resolution
            classes, counts = load_matrix(folder / "confusion.csv")
            true = [sum(row) for row in counts]
            predicted = [sum(column) for column in zip(*counts)]
            total = sum(true)
            intersections = [counts[i][i] for i in range(len(classes))]
            unions = [a + b - c for a, b, c in zip(true, predicted, intersections)]
            overlaps = [intersection / union if union else None
                        for intersection, union in zip(intersections, unions)]
            for label, overlap in sorted(zip(classes, overlaps)):
                per_class.append(dict(model=model, resolution=resolution, label=label, iou=overlap))
            timing = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
            samples = timing["samples_ms"]
            if len(samples) != 100 or any(not math.isfinite(s) or s <= 0 for s in samples):
                raise ValueError(f"Expected 100 positive prediction times in {folder}")
            mean_ms = statistics.mean(samples)
            comparison.append(dict(model=model, resolution=resolution,
                                   miou=statistics.mean(x for x in overlaps if x is not None),
                                   pixel_accuracy=sum(intersections) / total, mean_ms=mean_ms,
                                   median_ms=statistics.median(samples),
                                   p95_ms=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                                   fps=1000 / mean_ms, parameters=timing["parameters"],
                                   peak_allocated_mib=timing["peak_allocated_mib"]))
            if resolution == "1024x576":
                for label in RARE_CLASSES:
                    i = classes.index(label)
                    wrong = max((j for j in range(len(classes)) if j != i), key=counts[i].__getitem__)
                    errors.append(dict(model=model, resolution=resolution, true_class=label,
                                       true_pixels=true[i], correct_pixels=intersections[i],
                                       share_of_labeled_pixels_pct=100 * true[i] / total,
                                       most_common_wrong_label=classes[wrong],
                                       predicted_as_that_label_pixels=counts[i][wrong],
                                       share_of_true_class_pct=100 * counts[i][wrong] / true[i]))
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("comparison", comparison), ("per_class_iou", per_class), ("rare_class_errors", errors)):
        write_table(output / f"{name}.csv", records)
    qualified = [r for r in comparison if r["mean_ms"] <= 50]
    winner = max(qualified, key=lambda r: r["miou"])
    print(f"{len(qualified)} of {len(comparison)} settings averaged 50 ms or less.")
    print(f"Highest qualifying mean IoU: {winner['model']} at {winner['resolution']}, "
          f"{100 * winner['miou']:.2f}% at {winner['mean_ms']:.2f} ms.")


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=results / "raw")
    parser.add_argument("--output-dir", type=Path, default=results)
    args = parser.parse_args()
    build(args.raw_dir, args.output_dir)
