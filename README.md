# CSC 621 - CT Lung and GGO Segmentation

This is my part of our CSC 621 final project. The program reads a chest CT scan, creates lung and possible ground-glass opacity (GGO) masks, and calculates measurements from those masks.

# Registered MHA files
https://sfsu.box.com/s/6svxhwdl6t68lli0zz1i333v8kq0pbnk 

## Files

- `my_ct_analyzer.py` - Main file. Loads the CT, runs the other functions, and saves the masks.
- `my_segmentation.py` - Creates lung and GGO masks using thresholds, connected components, and morphology.
- `my_quantification.py` - Calculates voxel counts, volumes, GGO percentage, and includes a Dice overlap function.

Keep these three Python files together in the `my_pipeline` folder.

## Requirements

- Python 3
- NumPy
- SciPy
- SimpleITK

Install the libraries using:

```bash
python -m pip install numpy scipy SimpleITK
```

## How to run

Open a terminal in the `my_pipeline` folder.

**Option 1: DICOM CT folder**

```bash
python my_ct_analyzer.py "/path/to/dicom_series_folder" "results/patient1"
```

Use the folder containing the DICOM image slices, not just the parent patient folder.

**Option 2: Registered CT in .mha format**

```bash
python my_ct_analyzer.py "/path/to/registered_ct.mha" "results/patient2"
```

The `.mha` file should contain a 3D CT image with HU intensity values, not just a registration transform or mask.

The second path in each command is the output folder. Change it for each run to keep your results separate. If you leave it out, the program uses `results/test_run`.

## Results

For example, if you use `results/patient1`, the program saves:

```text
results/patient1/lungs_mask.nrrd
results/patient1/ggo_mask.nrrd
```

The terminal also prints lung and GGO voxel counts, volumes in mL, and GGO percentage.

The program will stop if either mask file already exists in the selected output folder, so it does not overwrite previous masks. Choose a new folder name for another run.

You can open the CT scan and the `.nrrd` masks in 3D Slicer to inspect the results.

## Note

These are preliminary segmentation results for a class project. The GGO mask shows possible candidate regions and is not a medical diagnosis. We tested the program using chest CT data from the MIDRC-RICORD-1A dataset.
