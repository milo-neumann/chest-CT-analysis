"""
Parameter sweep for segmentation method 1 (Jay's lungs_and_ggo_masks).

Runs the segmentation over a grid of GGO HU ranges and smoothing sigmas and
records lung volume, GGO volume, GGO % and — for every setting — the Dice of the
GGO mask against a reference:

  * --ref <ggo_truth.nrrd>  expert annotation mask   -> accuracy (pick best setting)
  * no --ref                the default-setting mask -> stability / sensitivity

Jay's code is imported, not modified.

Usage:
  python parameter_sweep.py <ct.mha | dicom_folder> <out.csv> [--ref truth.nrrd]
         [--ggo-min -750 -700 -650] [--ggo-max -300 -250 -200] [--sigma 0 1]
"""

import argparse
import csv
import itertools
import os
import sys
import time

import SimpleITK as sitk

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
from my_ct_analyzer import ct_vol_loader                     # noqa: E402
from my_segmentation import lungs_and_ggo_masks              # noqa: E402
from my_quantification import lungs_and_ggo_quantification   # noqa: E402

from validation_metrics import compare_masks                 # noqa: E402

DEFAULT = {"ggo_min": -700, "ggo_max": -250, "sigma": 1.0}   # Jay's defaults


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ct")
    p.add_argument("out_csv")
    p.add_argument("--ref", help="reference GGO mask (expert truth)")
    p.add_argument("--ggo-min", type=float, nargs="+", default=[-800, -750, -700, -650, -600])
    p.add_argument("--ggo-max", type=float, nargs="+", default=[-300, -250, -200])
    p.add_argument("--sigma", type=float, nargs="+", default=[0.0, 1.0])
    args = p.parse_args(argv)

    ct = ct_vol_loader(args.ct)

    if args.ref:
        ref_img, ref_kind = sitk.ReadImage(args.ref), "expert_truth"
    else:
        print("No --ref given: scoring against Jay's default setting "
              f"(GGO {DEFAULT['ggo_min']}..{DEFAULT['ggo_max']} HU, sigma {DEFAULT['sigma']})")
        _, ref_img, _ = lungs_and_ggo_masks(ct, gaussian_sigma=DEFAULT["sigma"],
                                            ggo_min=DEFAULT["ggo_min"], ggo_max=DEFAULT["ggo_max"])
        ref_kind = "default_setting"

    grid = [g for g in itertools.product(args.sigma, args.ggo_min, args.ggo_max) if g[1] < g[2]]
    rows = []
    for i, (sigma, lo, hi) in enumerate(grid, 1):
        t0 = time.perf_counter()
        lungs, ggo, _ = lungs_and_ggo_masks(ct, gaussian_sigma=sigma, ggo_min=lo, ggo_max=hi)
        q = lungs_and_ggo_quantification(lungs, ggo)
        m = compare_masks(ggo, ref_img, surface=False)
        row = {
            "sigma": sigma, "ggo_min_hu": lo, "ggo_max_hu": hi,
            "lung_volume_ml": round(q["lungs_volume_in_ml"], 2),
            "ggo_volume_ml": round(q["ggo_volume_in_ml"], 2),
            "ggo_percent": round(q["ggo_percent"], 3),
            "reference": ref_kind,
            "dice": round(m["dice"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(f"[{i:2d}/{len(grid)}] sigma {sigma:3.1f} | GGO {lo:6.0f}..{hi:5.0f} HU | "
              f"GGO {row['ggo_percent']:6.2f} % | Dice vs {ref_kind} {row['dice']:.4f}")

    folder = os.path.dirname(args.out_csv)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if args.ref:
        best = max(rows, key=lambda r: r["dice"])
        print(f"\nBest setting vs expert truth: sigma {best['sigma']}, GGO "
              f"{best['ggo_min_hu']:.0f}..{best['ggo_max_hu']:.0f} HU (Dice {best['dice']})")
    print(f"\nSaved: {args.out_csv}")


if __name__ == "__main__":
    main()
