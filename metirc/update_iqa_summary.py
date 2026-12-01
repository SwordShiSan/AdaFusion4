"""Append image-level IQA means to the project comparison workbook."""

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parent.parent
WORKBOOK = ROOT / "metirc" / "summary" / "IQA_Results_Summary.xlsx"
DEFAULT_RESULTS = (
    ROOT
    / "metirc"
    / "iqa"
    / "Ours"
    / "DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft"
)
METRICS = ["niqe", "brisque", "tres", "musiq", "clipiqa+", "piqe", "EN", "SD", "SF", "AG"]


def read_and_average(csv_path):
    """Return the image rows and metric means, ignoring an existing Average row."""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        if not fieldnames or "image_name" not in fieldnames:
            raise ValueError(f"Unexpected IQA CSV header: {csv_path}")
        rows = [row for row in reader if row.get("image_name") != "Average"]

    means = {}
    for metric in METRICS:
        values = []
        for row in rows:
            value = row.get(metric)
            if value not in (None, ""):
                try:
                    values.append(float(value))
                except ValueError:
                    continue
        means[metric] = sum(values) / len(values) if values else None
    if not rows:
        raise ValueError(f"No image rows found in {csv_path}")
    return fieldnames, rows, means


def write_average_row(csv_path, fieldnames, rows, means):
    average = {name: "" for name in fieldnames}
    average["image_name"] = "Average"
    for metric, value in means.items():
        if metric in average and value is not None:
            average[metric] = f"{value:.10g}"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(average)


def update_sheet(workbook, dataset, method_name, means):
    if dataset not in workbook.sheetnames:
        print(f"Skipping {dataset}: no matching worksheet")
        return False

    sheet = workbook[dataset]
    metric_columns = {
        str(sheet.cell(1, col).value).lower().replace("↑", "").replace("↓", "").strip(): col
        for col in range(2, sheet.max_column + 1)
    }
    method_row = next(
        (row for row in range(2, sheet.max_row + 1) if sheet.cell(row, 1).value == method_name),
        None,
    )
    if method_row is None:
        method_row = sheet.max_row + 1
        sheet.cell(method_row, 1, method_name)

    for metric, value in means.items():
        column = metric_columns.get(metric.lower())
        if column is not None:
            sheet.cell(method_row, column, value)
    for cell in sheet[method_row]:
        cell.fill = PatternFill("solid", fgColor="EAF3F8")
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="left" if cell.column == 1 else "center")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Append per-image IQA averages to the published-results workbook."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument(
        "--method-name",
        default=None,
        help="Worksheet row label; defaults to the result folder name prefixed by 'Ours / '.",
    )
    args = parser.parse_args()

    if not args.workbook.is_file():
        raise FileNotFoundError(f"Summary workbook does not exist: {args.workbook}")
    if not args.results_dir.is_dir():
        raise FileNotFoundError(f"IQA result folder does not exist: {args.results_dir}")

    method_name = args.method_name or f"Ours / {args.results_dir.name}"
    csv_files = sorted(args.results_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No IQA CSV files found in {args.results_dir}")

    workbook = load_workbook(args.workbook)
    updated = 0
    for csv_path in csv_files:
        fieldnames, rows, means = read_and_average(csv_path)
        write_average_row(csv_path, fieldnames, rows, means)
        updated += update_sheet(workbook, csv_path.stem, method_name, means)

    workbook.save(args.workbook)
    print(f"Updated {updated} dataset sheets from {len(csv_files)} CSV files.")
    print(f"Method row: {method_name}")
    print(f"Workbook: {args.workbook}")


if __name__ == "__main__":
    main()
