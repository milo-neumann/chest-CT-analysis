"""
Segmentation validation metrics (author: Vihaan Shah, CSC 621).

Compares a "test" binary mask against a "reference" binary mask.
The reference can be:
  * an expert annotation (RICORD-1A JSON converted to a mask)  -> accuracy
  * another method's mask (Jay vs Aaron)                       -> agreement
  * the same patient's earlier scan (after registration)       -> change over time

All functions take SimpleITK images so physical spacing (mm) is respected.
"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def check_same_geometry(test_img, ref_img, tol=1e-3):
    """Return a list of problems (empty list = the two images share one voxel grid)."""
    problems = []
    if test_img.GetSize() != ref_img.GetSize():
        problems.append(f"size {test_img.GetSize()} vs {ref_img.GetSize()}")
    if not np.allclose(test_img.GetSpacing(), ref_img.GetSpacing(), atol=tol):
        problems.append(f"spacing {test_img.GetSpacing()} vs {ref_img.GetSpacing()}")
    if not np.allclose(test_img.GetOrigin(), ref_img.GetOrigin(), atol=tol):
        problems.append(f"origin {test_img.GetOrigin()} vs {ref_img.GetOrigin()}")
    if not np.allclose(test_img.GetDirection(), ref_img.GetDirection(), atol=tol):
        problems.append("direction matrices differ")
    return problems


def resample_mask_to_reference(mask_img, ref_img):
    """Put a mask on the reference voxel grid (nearest neighbour keeps it binary)."""
    return sitk.Resample(mask_img, ref_img, sitk.Transform(),
                         sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def to_bool_array(img):
    """SimpleITK image -> boolean NumPy array in (z, y, x) order."""
    return sitk.GetArrayFromImage(img) > 0


def voxel_volume_ml(img):
    sx, sy, sz = img.GetSpacing()
    return sx * sy * sz / 1000.0


# ---------------------------------------------------------------------------
# Overlap metrics
# ---------------------------------------------------------------------------

def confusion_counts(test, ref):
    """Voxel-wise TP / FP / FN for two boolean arrays."""
    tp = int(np.count_nonzero(test & ref))
    fp = int(np.count_nonzero(test & ~ref))
    fn = int(np.count_nonzero(~test & ref))
    return tp, fp, fn


def overlap_metrics(test, ref):
    """Dice, Jaccard, precision, recall (= sensitivity) and F1 from boolean arrays.

    Convention: if both masks are empty they agree perfectly (1.0).
    If only one is empty the overlap is 0.0. Precision/recall are NaN
    when their denominator is 0.
    """
    tp, fp, fn = confusion_counts(test, ref)
    n_test, n_ref = tp + fp, tp + fn

    if n_test == 0 and n_ref == 0:
        dice = jaccard = 1.0
    else:
        dice = 2 * tp / (n_test + n_ref)
        jaccard = tp / (tp + fp + fn)

    precision = tp / n_test if n_test else float("nan")
    recall = tp / n_ref if n_ref else float("nan")
    # With binary masks, F1 equals Dice; reported separately because the
    # assignment names "F-measure" explicitly.
    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        f1 = dice if (n_test == 0 and n_ref == 0) else 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "tp_voxels": tp, "fp_voxels": fp, "fn_voxels": fn,
        "dice": dice, "jaccard": jaccard,
        "precision": precision, "recall": recall, "f1": f1,
    }


# ---------------------------------------------------------------------------
# Boundary (surface) distance metrics
# ---------------------------------------------------------------------------

def _surface(mask):
    """Boundary voxels of a 3D boolean mask (6-connected)."""
    if not mask.any():
        return mask
    eroded = ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1),
                                border_value=0)
    return mask & ~eroded


def _distance_to(surface_mask, spacing_xyz):
    """Euclidean distance (mm) from each voxel to the nearest voxel of surface_mask.

    Uses SimpleITK's Maurer distance map (linear time, float32). SciPy's
    distance_transform_edt gives the same values but needs several GB of RAM
    on full CT volumes.
    """
    img = sitk.GetImageFromArray(surface_mask.astype(np.uint8))
    img.SetSpacing(tuple(float(s) for s in spacing_xyz))
    dist = sitk.SignedMaurerDistanceMap(img, insideIsPositive=False,
                                        squaredDistance=False, useImageSpacing=True)
    # the "surface" object is one voxel thick, so voxels on it are exactly 0;
    # abs() removes the sign convention.
    return np.abs(sitk.GetArrayFromImage(dist))


def surface_distance_metrics(test, ref, spacing_xyz):
    """Hausdorff distance, 95th-percentile Hausdorff and mean surface distance (mm).

    spacing_xyz comes from SimpleITK (x, y, z); arrays are (z, y, x) so it is reversed.
    Returns NaN for all three if either mask is empty.
    """
    nan = float("nan")
    if not test.any() or not ref.any():
        return {"hausdorff_mm": nan, "hd95_mm": nan, "mean_surface_dist_mm": nan}

    s_test, s_ref = _surface(test), _surface(ref)

    # Crop to the bounding box of both surfaces: distances between surface
    # voxels are unchanged, but a full 512x512xN volume is far slower.
    z, y, x = np.nonzero(s_test | s_ref)
    box = (slice(z.min(), z.max() + 1), slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
    s_test, s_ref = s_test[box], s_ref[box]

    # distance (mm) from every voxel to the nearest surface voxel of the other mask
    dist_to_ref = _distance_to(s_ref, spacing_xyz)
    dist_to_test = _distance_to(s_test, spacing_xyz)

    d_test_to_ref = dist_to_ref[s_test]
    d_ref_to_test = dist_to_test[s_ref]
    all_d = np.concatenate([d_test_to_ref, d_ref_to_test])

    return {
        "hausdorff_mm": float(max(d_test_to_ref.max(), d_ref_to_test.max())),
        "hd95_mm": float(np.percentile(all_d, 95)),
        "mean_surface_dist_mm": float(all_d.mean()),
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compare_masks(test_img, ref_img, resample=False, surface=True):
    """Compare two binary SimpleITK masks. Returns a flat dict of metrics.

    resample=False -> raise if the grids differ (safest: avoids silent misalignment)
    resample=True  -> nearest-neighbour resample the test mask onto the reference grid
    """
    problems = check_same_geometry(test_img, ref_img)
    if problems:
        if not resample:
            raise ValueError("Masks are on different voxel grids: " + "; ".join(problems)
                             + " (use resample=True / --resample if this is expected)")
        test_img = resample_mask_to_reference(test_img, ref_img)

    test, ref = to_bool_array(test_img), to_bool_array(ref_img)
    vml = voxel_volume_ml(ref_img)

    test_ml = np.count_nonzero(test) * vml
    ref_ml = np.count_nonzero(ref) * vml

    results = {
        "test_volume_ml": test_ml,
        "ref_volume_ml": ref_ml,
        "volume_diff_ml": test_ml - ref_ml,
        "volume_diff_percent": (100.0 * (test_ml - ref_ml) / ref_ml) if ref_ml else float("nan"),
    }
    results.update(overlap_metrics(test, ref))
    if surface:
        results.update(surface_distance_metrics(test, ref, ref_img.GetSpacing()))
    return results


def difference_label_map(test_img, ref_img):
    """Label image for viewing in 3D Slicer / ITK-SNAP.

    0 = background, 1 = agree (TP), 2 = missed by test (FN), 3 = extra in test (FP)
    """
    test, ref = to_bool_array(test_img), to_bool_array(ref_img)
    labels = np.zeros(test.shape, dtype=np.uint8)
    labels[test & ref] = 1
    labels[~test & ref] = 2
    labels[test & ~ref] = 3
    out = sitk.GetImageFromArray(labels)
    out.CopyInformation(ref_img)
    return out
