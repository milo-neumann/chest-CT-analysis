"""
Known-answer tests for quantify_change.change_metrics.

Run:  python -m unittest test_quantify_change -v      (from the validation/ folder)

Lungs are a 20x20x20 block, GGO patches are cubes, on a 0.5 x 0.5 x 2 mm grid
(voxel = 0.5 mm^3 = 0.0005 mL), so every volume can be worked out by hand.
"""

import math
import unittest

import numpy as np
import SimpleITK as sitk

from quantify_change import change_metrics, PERSISTENT, NEW, RESOLVED

SPACING = (0.5, 0.5, 2.0)
SHAPE = (30, 30, 30)        # z, y, x
VML = 0.5 * 0.5 * 2.0 / 1000.0


def mask(boxes, spacing=SPACING, origin=(0.0, 0.0, 0.0)):
    a = np.zeros(SHAPE, dtype=np.uint8)
    for z0, z1, y0, y1, x0, x1 in boxes:
        a[z0:z1, y0:y1, x0:x1] = 1
    img = sitk.GetImageFromArray(a)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    return img


LUNGS = (5, 25, 5, 25, 5, 25)                  # 20^3 = 8000 voxels = 4.0 mL


class TestChange(unittest.TestCase):

    def test_no_change(self):
        g = mask([(10, 14, 10, 14, 10, 14)])
        m, labels = change_metrics(mask([LUNGS]), g, mask([LUNGS]), g)
        self.assertAlmostEqual(m["ggo_change_ml"], 0.0)
        self.assertAlmostEqual(m["new_ml"], 0.0)
        self.assertAlmostEqual(m["resolved_ml"], 0.0)
        self.assertAlmostEqual(m["persistent_ml"], 64 * VML)
        self.assertAlmostEqual(m["ggo_dice_in_region"], 1.0)

    def test_growth(self):
        g1 = mask([(10, 14, 10, 14, 10, 14)])                 # 64 voxels
        g2 = mask([(10, 14, 10, 14, 10, 18)])                 # 128 voxels, contains g1
        m, labels = change_metrics(mask([LUNGS]), g1, mask([LUNGS]), g2)
        self.assertAlmostEqual(m["ggo1_ml"], 64 * VML)
        self.assertAlmostEqual(m["ggo2_ml"], 128 * VML)
        self.assertAlmostEqual(m["ggo_change_ml"], 64 * VML)
        self.assertAlmostEqual(m["ggo_change_relative_percent"], 100.0)
        self.assertAlmostEqual(m["ggo1_percent"], 100 * 64 / 8000)
        self.assertAlmostEqual(m["ggo_change_points"], 100 * 64 / 8000)
        self.assertAlmostEqual(m["new_ml"], 64 * VML)
        self.assertAlmostEqual(m["resolved_ml"], 0.0)
        a = sitk.GetArrayFromImage(labels)
        self.assertEqual(int((a == PERSISTENT).sum()), 64)
        self.assertEqual(int((a == NEW).sum()), 64)

    def test_shift_is_new_plus_resolved(self):
        g1 = mask([(10, 14, 10, 14, 10, 14)])
        g2 = mask([(10, 14, 10, 14, 12, 16)])                 # moved 2 voxels in x
        m, labels = change_metrics(mask([LUNGS]), g1, mask([LUNGS]), g2)
        self.assertAlmostEqual(m["ggo_change_ml"], 0.0)       # same total amount
        self.assertAlmostEqual(m["new_ml"], 32 * VML)
        self.assertAlmostEqual(m["resolved_ml"], 32 * VML)
        self.assertAlmostEqual(m["persistent_ml"], 32 * VML)
        a = sitk.GetArrayFromImage(labels)
        self.assertEqual(int((a == RESOLVED).sum()), 32)

    def test_ggo_outside_lungs_ignored(self):
        g1 = mask([(0, 4, 0, 4, 0, 4)])                       # entirely outside the lungs
        m, _ = change_metrics(mask([LUNGS]), g1, mask([LUNGS]), mask([]))
        self.assertAlmostEqual(m["ggo1_ml"], 0.0)
        self.assertAlmostEqual(m["ggo_change_ml"], 0.0)

    def test_only_compared_where_both_lungs_and_valid(self):
        g = mask([(10, 14, 10, 14, 10, 14)])
        lungs2 = mask([(5, 25, 5, 25, 5, 12)])                # scan 2 lungs miss half of g
        m, _ = change_metrics(mask([LUNGS]), g, lungs2, mask([]))
        # all of g sits in lungs1, but only the x<12 part is inside lungs2 too
        self.assertAlmostEqual(m["resolved_ml"], 32 * VML)
        valid = mask([(5, 25, 5, 25, 5, 11)])
        m, _ = change_metrics(mask([LUNGS]), g, lungs2, mask([]), valid=valid)
        self.assertAlmostEqual(m["resolved_ml"], 16 * VML)

    def test_empty_scan1_relative_change_is_nan(self):
        g2 = mask([(10, 14, 10, 14, 10, 14)])
        m, _ = change_metrics(mask([LUNGS]), mask([]), mask([LUNGS]), g2)
        self.assertTrue(math.isnan(m["ggo_change_relative_percent"]))
        self.assertAlmostEqual(m["ggo_dice_in_region"], 0.0)   # all new, nothing persistent

    def test_different_grids_rejected(self):
        with self.assertRaises(ValueError):
            change_metrics(mask([LUNGS]), mask([]), mask([LUNGS], origin=(5.0, 0.0, 0.0)), mask([]))


if __name__ == "__main__":
    unittest.main()
