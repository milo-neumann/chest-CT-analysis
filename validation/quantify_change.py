"""
Quantify the change in affected lung tissue (GGO candidates) between two CT
scans of the same patient, after registration.

Inputs
  scan 1 : the fixed / earlier CT                  (DICOM folder or .mha)
  scan 2 : the later CT registered onto scan 1     (e.g. Milo's demons.mha)
  --valid: optional validity mask from registration (e.g. demons_valid.mha);
           only voxels inside it are used for the voxel-wise maps

Both scans are segmented with Jay's lungs_and_ggo_masks (imported, not modified).
Masks are cached in <out_dir>/<scan name>/ and re-used on later runs.

Outputs (in <out_dir>)
  change_summary.csv    one row per run: volumes at both time points and the change
  change_map.nrrd       label map on scan 1's grid for 3D Slicer / ITK-SNAP:
                        1 = GGO in both scans (persistent)
                        2 = GGO only in scan 2 (new)
                        3 = GGO only in scan 1 (resolved)

Usage
  python quantify_change.py <out_dir> <scan1> <scan2> [--valid mask.mha] [--name NAME]
"""

import argparse
import csv
import os
import sys

import numpy as np
import SimpleITK as sitk

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from validation_metrics import check_same_geometry, to_bool_array, voxel_volume_ml  # noqa: E402

# label values written to change_map.nrrd
PERSISTENT, NEW, RESOLVED = 1, 2, 3


def change_metrics(lungs1, ggo1, lungs2, ggo2, valid=None):
    """Volumes at both time points and the change between them.

    All inputs are SimpleITK binary masks on ONE voxel grid (scan 2 already
    registered onto scan 1). Returns (metrics dict, change label image).

    * Per-scan volumes use each scan's own lung / GGO mask (like Jay's numbers).
    * The voxel-wise new / resolved / persistent split is only counted where
      both lung masks agree (and inside `valid` if given), so tissue that moved
      in or out of the lungs through imperfect registration is not counted
      as disease change.
    """
    imgs = [lungs1, ggo1, lungs2, ggo2] + ([valid] if valid is not None else [])
    for img in imgs[1:]:
        problems = check_same_geometry(img, lungs1)
        if problems:
            raise ValueError("Scans are not on the same voxel grid (register scan 2 onto "
                             "scan 1 first): " + "; ".join(problems))

    l1, g1, l2, g2 = (to_bool_array(i) for i in (lungs1, ggo1, lungs2, ggo2))
    g1, g2 = g1 & l1, g2 & l2                     # GGO only counts inside its lungs
    vml = voxel_volume_ml(lungs1)

    region = l1 & l2
    if valid is not None:
        region &= to_bool_array(valid)

    persistent = g1 & g2 & region
    new = ~g1 & g2 & region
    resolved = g1 & ~g2 & region

    def ml(a):
        return float(np.count_nonzero(a)) * vml

    def pct(part, whole):
        return 100.0 * part / whole if whole else float("nan")

    lung1_ml, lung2_ml, ggo1_ml, ggo2_ml = ml(l1), ml(l2), ml(g1), ml(g2)
    ggo1_pct, ggo2_pct = pct(ggo1_ml, lung1_ml), pct(ggo2_ml, lung2_ml)
    n_both = np.count_nonzero(g1 & region) + np.count_nonzero(g2 & region)

    metrics = {
        "lung1_ml": lung1_ml,
        "lung2_ml": lung2_ml,
        "ggo1_ml": ggo1_ml,
        "ggo2_ml": ggo2_ml,
        "ggo1_percent": ggo1_pct,
        "ggo2_percent": ggo2_pct,
        "ggo_change_ml": ggo2_ml - ggo1_ml,
        "ggo_change_points": ggo2_pct - ggo1_pct,           # percentage points of lung
        "ggo_change_relative_percent": pct(ggo2_ml - ggo1_ml, ggo1_ml),
        "compared_lung_ml": ml(region),
        "persistent_ml": ml(persistent),
        "new_ml": ml(new),
        "resolved_ml": ml(resolved),
        "ggo_dice_in_region": (2.0 * np.count_nonzero(persistent) / n_both) if n_both else float("nan"),
    }

    labels = np.zeros(l1.shape, dtype=np.uint8)
    labels[persistent] = PERSISTENT
    labels[new] = NEW
    labels[resolved] = RESOLVED
    label_img = sitk.GetImageFromArray(labels)
    label_img.CopyInformation(lungs1)
    return metrics, label_img


def scan_label(path):
    base = os.path.basename(os.path.normpath(path))
    return os.path.splitext(base)[0].replace(" ", "_")


def segment_or_load(ct_path, out_dir):
    """(lungs, ggo) masks for one scan, cached in <out_dir>/<scan>/."""
    folder = os.path.join(out_dir, scan_label(ct_path))
    lungs_p, ggo_p = os.path.join(folder, "lungs_mask.nrrd"), os.path.join(folder, "ggo_mask.nrrd")
    if os.path.exists(lungs_p) and os.path.exists(ggo_p):
        print(f"  using cached masks in {folder}")
        return sitk.ReadImage(lungs_p), sitk.ReadImage(ggo_p)

    from my_ct_analyzer import ct_vol_loader        # Jay's loader: DICOM folder or .mha
    from my_segmentation import lungs_and_ggo_masks
    lungs, ggo, _ = lungs_and_ggo_masks(ct_vol_loader(ct_path))
    os.makedirs(folder, exist_ok=True)
    sitk.WriteImage(lungs, lungs_p, True)
    sitk.WriteImage(ggo, ggo_p, True)
    print(f"  segmented -> {folder}")
    return lungs, ggo


def append_csv(path, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            w.writeheader()
        w.writerow(row)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("scan1", help="fixed / earlier CT")
    p.add_argument("scan2", help="later CT, registered onto scan1")
    p.add_argument("--valid", help="registration validity mask (e.g. demons_valid.mha)")
    p.add_argument("--name", help="label for this run in the CSV")
    args = p.parse_args(argv)

    for path in [args.scan1, args.scan2] + ([args.valid] if args.valid else []):
        if not os.path.exists(path):
            sys.exit(f"File not found: {path}")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[scan 1] {args.scan1}")
    lungs1, ggo1 = segment_or_load(args.scan1, args.out_dir)
    print(f"[scan 2] {args.scan2}")
    lungs2, ggo2 = segment_or_load(args.scan2, args.out_dir)
    valid = sitk.ReadImage(args.valid) if args.valid else None

    try:
        m, label_img = change_metrics(lungs1, ggo1, lungs2, ggo2, valid)
    except ValueError as e:
        sys.exit(f"Error: {e}")

    name = args.name or f"{scan_label(args.scan1)}_to_{scan_label(args.scan2)}"
    safe = "".join(c if c.isalnum() or c in "-_.+" else "_" for c in name)  # valid on every OS
    map_path = os.path.join(args.out_dir, f"change_map_{safe}.nrrd")
    sitk.WriteImage(label_img, map_path, True)
    row = {"name": name, "scan1": args.scan1, "scan2": args.scan2}
    row.update({k: round(v, 4) for k, v in m.items()})
    append_csv(os.path.join(args.out_dir, "change_summary.csv"), row)

    sign = "+" if m["ggo_change_ml"] >= 0 else ""
    print(f"\n{name}")
    print(f"  Scan 1: lungs {m['lung1_ml']:8.1f} mL | GGO {m['ggo1_ml']:7.1f} mL ({m['ggo1_percent']:.2f} %)")
    print(f"  Scan 2: lungs {m['lung2_ml']:8.1f} mL | GGO {m['ggo2_ml']:7.1f} mL ({m['ggo2_percent']:.2f} %)")
    print(f"  Change: GGO {sign}{m['ggo_change_ml']:.1f} mL "
          f"({sign}{m['ggo_change_points']:.2f} percentage points of lung)")
    print(f"  Within {m['compared_lung_ml']:.0f} mL of lung covered by both scans: "
          f"new {m['new_ml']:.1f} mL | resolved {m['resolved_ml']:.1f} mL | "
          f"persistent {m['persistent_ml']:.1f} mL")
    print(f"\nChange map: {map_path}  (1=persistent, 2=new, 3=resolved)")


if __name__ == "__main__":
    main()
