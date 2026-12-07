"""
Run segmentation method 1 (Jay's my_segmentation.py) on one or more CT volumes
(e.g. Milo's rigid / demons registration outputs), then:

  1. per-scan summary : lung volume, GGO volume, GGO %          -> per_scan_summary.csv
  2. pairwise scores  : Dice / Hausdorff etc. between every pair -> pairwise_agreement.csv
     that shares one voxel grid, for both the lung and GGO masks,
     plus difference maps (.nrrd)

Scans are grouped by voxel grid (size / spacing / origin / direction). Only scans
in the same group are compared voxel-by-voxel; pairs on different grids (e.g.
outputs registered to different fixed scans / patients) are skipped and listed.

Jay's code is imported, not modified. Masks are cached in <out>/<scan>/ and
re-used on later runs (delete the folder to recompute).

Usage:
  python compare_scans.py <out_dir> <scan1.mha> [scan2.mha ...]
"""

import argparse
import csv
import itertools
import os
import sys
import time

import SimpleITK as sitk

# Jay's pipeline lives one folder up; import it without touching it.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
from my_segmentation import lungs_and_ggo_masks            # noqa: E402
from my_quantification import lungs_and_ggo_quantification  # noqa: E402

from validation_metrics import check_same_geometry, compare_masks, difference_label_map  # noqa: E402


def group_by_grid(images):
    """Map each name to a grid id ("A", "B", ...): same id = same voxel grid."""
    reps, groups = [], {}
    for name, img in images.items():
        for gid, rep in reps:
            if not check_same_geometry(img, rep):
                groups[name] = gid
                break
        else:
            gid = chr(ord("A") + len(reps)) if len(reps) < 26 else f"G{len(reps)}"
            reps.append((gid, img))
            groups[name] = gid
    return groups


def scan_label(path):
    return os.path.splitext(os.path.basename(path))[0].replace(" ", "_")


def segment_or_load(ct_path, out_dir):
    """Return (lungs_img, ggo_img, seconds) — cached masks if present."""
    folder = os.path.join(out_dir, scan_label(ct_path))
    lungs_p = os.path.join(folder, "lungs_mask.nrrd")
    ggo_p = os.path.join(folder, "ggo_mask.nrrd")

    if os.path.exists(lungs_p) and os.path.exists(ggo_p):
        print(f"  using cached masks in {folder}")
        return sitk.ReadImage(lungs_p), sitk.ReadImage(ggo_p), float("nan")

    ct = sitk.ReadImage(ct_path)
    t0 = time.perf_counter()
    lungs_img, ggo_img, _ = lungs_and_ggo_masks(ct)
    secs = time.perf_counter() - t0

    os.makedirs(folder, exist_ok=True)
    sitk.WriteImage(lungs_img, lungs_p, True)
    sitk.WriteImage(ggo_img, ggo_p, True)
    print(f"  segmented in {secs:.1f} s -> {folder}")
    return lungs_img, ggo_img, secs


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("scans", nargs="+")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)

    masks, summary = {}, []
    for path in args.scans:
        name = scan_label(path)
        print(f"\n[{name}] {path}")
        lungs, ggo, secs = segment_or_load(path, args.out_dir)
        masks[name] = (lungs, ggo)
        q = lungs_and_ggo_quantification(lungs, ggo)
        summary.append({
            "scan": name,
            "grid": "",
            "lung_volume_ml": round(q["lungs_volume_in_ml"], 2),
            "ggo_volume_ml": round(q["ggo_volume_in_ml"], 2),
            "ggo_percent": round(q["ggo_percent"], 3),
            "segmentation_seconds": "" if secs != secs else round(secs, 1),  # blank if cached
        })

    grid = group_by_grid({n: m[0] for n, m in masks.items()})
    for r in summary:
        r["grid"] = grid[r["scan"]]

    pairs, skipped = [], []
    for a, b in itertools.combinations(masks, 2):
        if grid[a] != grid[b]:
            skipped.append((a, b))
            continue
        for structure, idx in (("lungs", 0), ("ggo", 1)):
            m = compare_masks(masks[a][idx], masks[b][idx])
            pairs.append({
                "scan_a": a, "scan_b": b, "structure": structure,
                "dice": round(m["dice"], 4), "jaccard": round(m["jaccard"], 4),
                "volume_a_ml": round(m["test_volume_ml"], 2),
                "volume_b_ml": round(m["ref_volume_ml"], 2),
                "hausdorff_mm": round(m["hausdorff_mm"], 2),
                "hd95_mm": round(m["hd95_mm"], 2),
                "mean_surface_dist_mm": round(m["mean_surface_dist_mm"], 2),
            })
            diff_path = os.path.join(args.out_dir, f"diff_{structure}_{a}_vs_{b}.nrrd")
            sitk.WriteImage(difference_label_map(masks[a][idx], masks[b][idx]), diff_path, True)

    write_csv(os.path.join(args.out_dir, "per_scan_summary.csv"), summary)
    pairs_csv = os.path.join(args.out_dir, "pairwise_agreement.csv")
    if pairs:
        write_csv(pairs_csv, pairs)
    elif os.path.exists(pairs_csv):
        os.remove(pairs_csv)  # don't leave a stale file from an earlier run

    print("\nPer-scan summary")
    for r in summary:
        print(f"  {r['scan']:10s} grid {r['grid']} | lungs {r['lung_volume_ml']:9.2f} mL | "
              f"GGO {r['ggo_volume_ml']:8.2f} mL | GGO {r['ggo_percent']:6.3f} %")
    if pairs:
        print("\nPairwise agreement (A vs B, same grid only)")
        for r in pairs:
            print(f"  {r['structure']:5s} {r['scan_a']:>9s} vs {r['scan_b']:9s} "
                  f"Dice {r['dice']:.4f} | HD95 {r['hd95_mm']:7.2f} mm | "
                  f"mean surf {r['mean_surface_dist_mm']:6.2f} mm")
    elif len(masks) == 1:
        print("\nOnly one scan given, so there is nothing to compare it with.")
    else:
        print("\nNo two scans share a voxel grid, so no pairwise comparison was made.")
    if skipped:
        print(f"\nSkipped {len(skipped)} pair(s) on different voxel grids "
              f"(registered to different fixed scans?):")
        for a, b in skipped:
            print(f"  {a} (grid {grid[a]}) vs {b} (grid {grid[b]})")
    print(f"\nCSV files and difference maps written to {args.out_dir}")


if __name__ == "__main__":
    main()
