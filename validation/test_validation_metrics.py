"""
Known-answer tests for validation_metrics.py.

Run:  python -m unittest test_validation_metrics -v      (from the validation/ folder)

Uses small synthetic cubes where the correct Dice / Hausdorff / volume can be
worked out by hand, on an anisotropic grid (0.5 x 0.5 x 2 mm) like real CT,
so spacing / axis-order mistakes would be caught.
"""

import math
import unittest

import numpy as np
import SimpleITK as sitk

from validation_metrics import compare_masks, difference_label_map, overlap_metrics

SPACING = (0.5, 0.5, 2.0)   # x, y, z in mm  -> voxel = 0.5 mm^3
SHAPE = (30, 40, 40)        # z, y, x


def cube_image(z0=10, y0=10, x0=10, n=10, spacing=SPACING, origin=(0.0, 0.0, 0.0)):
    a = np.zeros(SHAPE, dtype=np.uint8)
    a[z0:z0 + n, y0:y0 + n, x0:x0 + n] = 1
    img = sitk.GetImageFromArray(a)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


class TestOverlap(unittest.TestCase):

    def test_identical_masks(self):
        m = compare_masks(cube_image(), cube_image())
        self.assertAlmostEqual(m["dice"], 1.0)
        self.assertAlmostEqual(m["jaccard"], 1.0)
        self.assertAlmostEqual(m["hausdorff_mm"], 0.0)
        self.assertAlmostEqual(m["volume_diff_ml"], 0.0)

    def test_half_overlap_shift_in_x(self):
        # 10^3 cubes shifted 5 voxels in x -> 500 shared voxels
        m = compare_masks(cube_image(x0=15), cube_image())
        self.assertEqual(m["tp_voxels"], 500)
        self.assertAlmostEqual(m["dice"], 0.5)
        self.assertAlmostEqual(m["jaccard"], 1 / 3)
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], m["dice"])
        # 5 voxels * 0.5 mm in x
        self.assertAlmostEqual(m["hausdorff_mm"], 2.5)

    def test_shift_in_z_uses_z_spacing(self):
        # shifted 2 slices in z -> Hausdorff = 2 * 2.0 mm = 4 mm
        m = compare_masks(cube_image(z0=12), cube_image())
        self.assertAlmostEqual(m["dice"], 0.8)
        self.assertAlmostEqual(m["hausdorff_mm"], 4.0)

    def test_volume_in_ml(self):
        # 1000 voxels * 0.5 mm^3 = 500 mm^3 = 0.5 mL
        m = compare_masks(cube_image(), cube_image())
        self.assertAlmostEqual(m["ref_volume_ml"], 0.5)

    def test_over_segmentation(self):
        # test cube 12^3 contains the 10^3 reference -> recall 1, precision < 1
        m = compare_masks(cube_image(x0=9, y0=9, z0=9, n=12), cube_image())
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["precision"], 1000 / 1728)
        self.assertGreater(m["volume_diff_ml"], 0)


class TestEdgeCases(unittest.TestCase):

    def test_both_empty(self):
        e = np.zeros((5, 5, 5), bool)
        m = overlap_metrics(e, e)
        self.assertEqual(m["dice"], 1.0)

    def test_one_empty(self):
        empty = sitk.Image(cube_image())
        empty = sitk.Multiply(empty, 0)
        m = compare_masks(empty, cube_image())
        self.assertEqual(m["dice"], 0.0)
        self.assertTrue(math.isnan(m["hausdorff_mm"]))

    def test_grid_mismatch_raises(self):
        with self.assertRaises(ValueError):
            compare_masks(cube_image(origin=(1.0, 0, 0)), cube_image())

    def test_grid_mismatch_resample(self):
        # same physical cube described on a grid shifted by exactly 2 voxels in x
        moved = cube_image(x0=8, origin=(1.0, 0.0, 0.0))
        m = compare_masks(moved, cube_image(), resample=True)
        self.assertAlmostEqual(m["dice"], 1.0)


class TestDistanceBackend(unittest.TestCase):

    def test_matches_scipy_edt(self):
        # SimpleITK Maurer distances must equal SciPy's exact EDT (anisotropic spacing)
        from scipy import ndimage as ndi
        from validation_metrics import _distance_to
        rng = np.random.default_rng(0)
        surf = rng.random((20, 30, 25)) > 0.995
        ours = _distance_to(surf, SPACING)
        ref = ndi.distance_transform_edt(~surf, sampling=SPACING[::-1])
        self.assertLess(float(np.abs(ours - ref).max()), 1e-4)


class TestDifferenceMap(unittest.TestCase):

    def test_labels(self):
        lab = sitk.GetArrayFromImage(difference_label_map(cube_image(x0=15), cube_image()))
        self.assertEqual(int((lab == 1).sum()), 500)   # agree
        self.assertEqual(int((lab == 2).sum()), 500)   # missed
        self.assertEqual(int((lab == 3).sum()), 500)   # extra


class TestGridGrouping(unittest.TestCase):
    """compare_scans.group_by_grid: only same-grid scans may be compared."""

    def test_groups(self):
        from compare_scans import group_by_grid
        g = group_by_grid({
            "a": cube_image(),
            "b": cube_image(x0=5),                       # same grid, different content
            "c": cube_image(origin=(10.0, 0.0, 0.0)),    # shifted origin
            "d": cube_image(spacing=(0.7, 0.7, 3.0)),    # different spacing
            "e": cube_image(origin=(10.0, 0.0, 0.0)),    # same grid as c
        })
        self.assertEqual(g, {"a": "A", "b": "A", "c": "B", "d": "C", "e": "B"})


if __name__ == "__main__":
    unittest.main()
