"""
Command-line tool: score one segmentation mask against a reference mask.

Usage:
  python validate_segmentation.py <test_mask> <reference_mask> [options]

Options:
  --name NAME        label for this comparison in the CSV (default: test file name)
  --csv FILE         CSV file to append a results row to (default: validation_results.csv)
  --diff-out FILE    also save a difference label map (.nrrd) for Slicer/ITK-SNAP
                     1 = agree, 2 = missed (in reference only), 3 = extra (in test only)
  --resample         allow masks on different voxel grids (test is resampled onto reference)
  --no-surface       skip Hausdorff / surface distances (faster)

Example:
  python validate_segmentation.py results/jay/ggo_mask.nrrd truth/ggo_truth.nrrd ^
         --name "jay_ggo_p1" --diff-out results/jay/ggo_diff.nrrd
"""

import argparse
import csv
import os
import sys

import SimpleITK as sitk

from validation_metrics import compare_masks, difference_label_map, resample_mask_to_reference, \
    check_same_geometry

CSV_COLUMNS = [
    "name", "test_file", "reference_file",
    "dice", "jaccard", "precision", "recall", "f1",
    "test_volume_ml", "ref_volume_ml", "volume_diff_ml", "volume_diff_percent",
    "hausdorff_mm", "hd95_mm", "mean_surface_dist_mm",
    "tp_voxels", "fp_voxels", "fn_voxels",
]


def append_csv_row(csv_path, row):
    """Append one row; write the header first if the file is new."""
    new_file = not os.path.exists(csv_path)
    folder = os.path.dirname(csv_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def format_report(name, m):
    def fmt(v, digits=4):
        return "n/a" if v != v else f"{v:.{digits}f}"   # v != v  -> NaN

    lines = [
        f"\nValidation: {name}",
        "-" * (12 + len(name)),
        f"Dice                : {fmt(m['dice'])}",
        f"Jaccard (IoU)       : {fmt(m['jaccard'])}",
        f"Precision           : {fmt(m['precision'])}",
        f"Recall/Sensitivity  : {fmt(m['recall'])}",
        f"F1 (F-measure)      : {fmt(m['f1'])}",
        f"Test volume         : {fmt(m['test_volume_ml'], 2)} mL",
        f"Reference volume    : {fmt(m['ref_volume_ml'], 2)} mL",
        f"Volume difference   : {fmt(m['volume_diff_ml'], 2)} mL ({fmt(m['volume_diff_percent'], 2)} %)",
    ]
    if "hausdorff_mm" in m:
        lines += [
            f"Hausdorff distance  : {fmt(m['hausdorff_mm'], 2)} mm",
            f"HD95                : {fmt(m['hd95_mm'], 2)} mm",
            f"Mean surface dist.  : {fmt(m['mean_surface_dist_mm'], 2)} mm",
        ]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Score a segmentation mask against a reference mask.")
    p.add_argument("test_mask")
    p.add_argument("reference_mask")
    p.add_argument("--name")
    p.add_argument("--csv", default="validation_results.csv")
    p.add_argument("--diff-out")
    p.add_argument("--resample", action="store_true")
    p.add_argument("--no-surface", action="store_true")
    args = p.parse_args(argv)

    for path in (args.test_mask, args.reference_mask):
        if not os.path.exists(path):
            sys.exit(f"File not found: {path}")

    test_img = sitk.ReadImage(args.test_mask)
    ref_img = sitk.ReadImage(args.reference_mask)

    try:
        metrics = compare_masks(test_img, ref_img, resample=args.resample,
                                surface=not args.no_surface)
    except ValueError as e:
        sys.exit(f"Error: {e}")

    name = args.name or os.path.basename(args.test_mask)
    print(format_report(name, metrics))

    row = {"name": name, "test_file": args.test_mask, "reference_file": args.reference_mask}
    row.update(metrics)
    append_csv_row(args.csv, row)
    print(f"\nRow appended to: {args.csv}")

    if args.diff_out:
        if check_same_geometry(test_img, ref_img):
            test_img = resample_mask_to_reference(test_img, ref_img)
        sitk.WriteImage(difference_label_map(test_img, ref_img), args.diff_out, True)
        print(f"Difference map saved: {args.diff_out}  (1=agree, 2=missed, 3=extra)")


if __name__ == "__main__":
    main()
