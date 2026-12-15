import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spatial-vision" / "scripts"))
from extents import compare


class Extents(unittest.TestCase):
    def setUp(self):
        self.cam = {
            "stock": {"box_ref": [[0, 0, 10, 10]], "box_pred": [[3, 4, 13, 14]]},
            "edit": {"box_pred": [[0, 2, 10, 8]]},
        }

    def test_center_can_improve_as_shape_worsens(self):
        data = compare({"a": self.cam})["a"]["variants"]["edit"]
        self.assertEqual(data["delta_px"], {"center": -5, "width": 0, "height": 4})
        self.assertEqual(data["worse"], ["height"])
        self.assertEqual(data["better"], ["center"])
        self.assertEqual(data["worse_indices"]["height"], [0])
        self.assertEqual(compare({"a": self.cam}, tolerance=4)["a"]["variants"]["edit"]["worse"], [])

    def test_views_are_not_pooled(self):
        second = {"stock": self.cam["stock"], "edit": {"box_pred": [[8, 0, 18, 10]]}}
        data = compare({"a": self.cam, "b": second})
        self.assertEqual(data["b"]["variants"]["edit"]["worse"], ["center"])
        self.assertEqual(data["a"]["variants"]["edit"]["better"], ["center"])

    def test_unmatched_and_invalid_boxes(self):
        for pred in ([], [None], [[0, 0, 2, 0]], [[0, 0, -1, 5]], [[0, 0, 4, float("nan")]]):
            self.cam["edit"]["box_pred"] = pred
            with self.assertRaises(ValueError):
                compare({"a": self.cam})

    def test_reference_and_variant_must_stay_fixed(self):
        with self.assertRaises(ValueError):
            compare({"a": self.cam, "b": {**self.cam, "c": self.cam["edit"]}})
        self.cam["edit"]["box_ref"] = [[2, 0, 12, 10]]
        with self.assertRaises(ValueError):
            compare({"a": self.cam})
        with self.assertRaises(ValueError):
            compare({"a": self.cam}, tolerance=-1)
