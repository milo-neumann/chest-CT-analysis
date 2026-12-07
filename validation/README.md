# Segmentation Validation (Vihaan Shah)

Validation and quantification tools for our CSC 621 COVID chest-CT pipeline.
This covers the **"Segmentation Validation"** step of the plan, plus parameter tuning
for segmentation method 1. Everything here is new; **teammates' files are not modified**.
Jay's `my_segmentation.py` / `my_quantification.py` / `my_ct_analyzer.py` are imported from the repo root.

| File | What it does |
|---|---|
| `validation_metrics.py` | Core library: Dice, Jaccard, precision, recall, F1, volume difference, Hausdorff, HD95, mean surface distance, voxel-grid checks, difference label map |
| `validate_segmentation.py` | CLI: score one mask against a reference mask, append a row to a CSV, optionally save a difference map |
| `compare_scans.py` | Run method 1 on one or more scans (e.g. Milo's rigid / demons outputs), summarize each, and compare every pair that shares a voxel grid (pairs on different grids are skipped and listed) |
| `parameter_sweep.py` | Run method 1 over a grid of GGO HU ranges and smoothing sigmas; score each against expert truth (`--ref`) or the default setting |
| `quantify_change.py` | Change between two scans of one patient: segments scan 1 and the registered scan 2, reports lung / GGO volume at both time points, the change (mL and percentage points of lung), and new / resolved / persistent GGO; writes a change label map |
| `test_validation_metrics.py` | 12 known-answer tests (synthetic cubes on an anisotropic 0.5 x 0.5 x 2 mm grid) |
| `test_quantify_change.py` | 7 known-answer tests for the change measurements |

## What this means for each team member

**Jay (Segmentation method 1)**
- Your code is **not modified**; these scripts import `lungs_and_ggo_masks`, `lungs_and_ggo_quantification` and `ct_vol_loader`.
- `parameter_sweep.py` replaces manual tuning: it runs your segmentation over 30 settings and records GGO % and Dice for each.
- First finding on `rigid.mha`: **the GGO lower threshold drives the result.** Moving it 50 HU changes GGO % by 8–17 points (-800 HU → 75 %, -600 HU → 33 %). The upper threshold changes it by about 2 points, and smoothing adds about 7 points. The median lung HU in this scan is -711, right at your -700 cutoff.
- Once we have the expert truth masks, `--ref` picks the most accurate setting.

**Aaron (Segmentation method 2)**
- Save your masks as `.nrrd` or `.mha` **on the same voxel grid as the input CT**, as binary masks (0 = background, 1 = object), one file for lungs and one for GGO.
- Then `validate_segmentation.py your_ggo.nrrd <reference>` gives you Dice, precision, recall, HD95 and a difference map, the same numbers as method 1, so the two methods can be compared directly.

**Milo (Registration and registration validation)**
- `compare_scans.py` already runs on your `rigid.mha`, `demons.mha` and `demons 1.mha`. Lung masks agree at Dice 0.94–0.97, GGO masks at Dice 0.73–0.86, and GGO % ranges from 48.6 % to 53.1 % depending on the registration method.
- To validate the registration and run step 6 (change over time), we need the **fixed/reference scan** you registered to, in the same `.mha` format. Please also say what the difference is between `demons` and `demons 1`.
- Registration check: segment the fixed scan and each registered scan, then use `validate_segmentation.py` to compare their lung masks. Higher lung Dice and lower HD95 mean better alignment.

**Everyone (Segmentation validation and report)**
- All results append to one CSV, so they can go straight into tables for the slides and reports.
- Difference maps (`1` agree / `2` missed / `3` extra) can be opened over the CT in 3D Slicer to make slide figures.
- Use **Python 3.12**. SimpleITK may not install on 3.15.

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
..\.venv\Scripts\python.exe -m unittest test_validation_metrics test_quantify_change -v

# score one mask against a reference (expert truth, other method, or earlier scan)
..\.venv\Scripts\python.exe validate_segmentation.py test_mask.nrrd reference_mask.nrrd `
    --name jay_ggo_patient1 --csv output\validation_results.csv --diff-out output\diff.nrrd

# compare registration outputs (segments each, then pairwise Dice / HD95)
..\.venv\Scripts\python.exe compare_scans.py output\registration_compare rigid.mha demons.mha "demons 1.mha"

# parameter sweep (add --ref ggo_truth.nrrd once expert masks exist)
..\.venv\Scripts\python.exe parameter_sweep.py rigid.mha output\sweep_rigid.csv

# change between two scans (scan 2 registered onto scan 1; --valid is optional)
..\.venv\Scripts\python.exe quantify_change.py output\change scan1_folder_or.mha demons.mha --valid demons_valid.mha
```

Change maps: `1` = GGO in both scans (persistent), `2` = only in scan 2 (new), `3` = only in scan 1 (resolved).
New / resolved / persistent are only counted where both lung masks (and the validity mask, if given) overlap,
so tissue shifted in or out of the lungs by imperfect registration is not counted as disease change.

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
- Run `quantify_change.py` on real scan pairs once Milo shares each patient's fixed (earlier) scan.
  Noise level so far: three registrations of the same scan already differ by -73 to +163 mL of GGO
  (-1.6 to +4.5 percentage points), so smaller changes can't be trusted yet.
