# Segmentation Validation (Vihaan Shah)

Validation and quantification tools for our CSC 621 COVID chest-CT pipeline.
This covers the **"Segmentation Validation"** step of the plan, plus parameter tuning
for segmentation method 1. Everything here is new; **teammates' files are not modified**.
Jay's `my_segmentation.py` / `my_quantification.py` / `my_ct_analyzer.py` are imported from the repo root.

| File | What it does |
|---|---|
| `validation_metrics.py` | Core library: Dice, Jaccard, precision, recall, F1, volume difference, Hausdorff, HD95, mean surface distance, voxel-grid checks, difference label map |
| `validate_segmentation.py` | CLI: score one mask against a reference mask, append a row to a CSV, optionally save a difference map |
| `compare_scans.py` | Run method 1 on several scans on the same grid (e.g. Milo's rigid / demons outputs) and compare every pair |
| `parameter_sweep.py` | Run method 1 over a grid of GGO HU ranges and smoothing sigmas; score each against expert truth (`--ref`) or the default setting |
| `test_validation_metrics.py` | 11 known-answer tests (synthetic cubes on an anisotropic 0.5 x 0.5 x 2 mm grid) |

## Setup

Python **3.12** (SimpleITK may not install on 3.15):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy SimpleITK
```

Run all commands from this `validation/` folder.

## Usage

```powershell
# tests
..\.venv\Scripts\python.exe -m unittest test_validation_metrics -v

# score one mask against a reference (expert truth, other method, or earlier scan)
..\.venv\Scripts\python.exe validate_segmentation.py test_mask.nrrd reference_mask.nrrd `
    --name jay_ggo_patient1 --csv output\validation_results.csv --diff-out output\diff.nrrd

# compare registration outputs (segments each, then pairwise Dice / HD95)
..\.venv\Scripts\python.exe compare_scans.py output\registration_compare rigid.mha demons.mha "demons 1.mha"

# parameter sweep (add --ref ggo_truth.nrrd once expert masks exist)
..\.venv\Scripts\python.exe parameter_sweep.py rigid.mha output\sweep_rigid.csv
```

Difference maps: `1` = both agree, `2` = in reference only (missed), `3` = in test only (extra).
Open them as a label map over the CT in 3D Slicer or ITK-SNAP.

Masks on different voxel grids are **rejected** by default so misaligned comparisons can't pass silently;
`--resample` puts the test mask onto the reference grid (nearest neighbour).

Generated outputs (`output/`, `*.nrrd`, `*.csv`, `*.mha`) are git-ignored because they're derived from patient scans.

## Metric notes

- **Dice = F1** for binary masks; both are reported because the assignment asks for an F-measure.
- **HD95** (95th-percentile Hausdorff) is the main boundary metric. Plain Hausdorff is the single worst voxel and is very sensitive to one stray blob.
- Surface distances use SimpleITK's Maurer distance map, cropped to the masks' bounding box. A test checks it matches SciPy's exact EDT. (SciPy's EDT on a full 512x512x121 volume took more than 10 minutes on a laptop.)

## Still to do

- Convert the RICORD-1A expert JSON annotations into 3D truth masks (waiting on the annotation file).
- Score method 2 (Aaron) and compare it with method 1 once its masks exist.
- Change analysis (step 6): earlier scan as the reference, once Milo shares the fixed/reference scan.
