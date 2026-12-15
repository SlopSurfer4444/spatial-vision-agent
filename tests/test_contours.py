import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

scripts = Path(__file__).resolve().parents[1] / "spatial-vision" / "scripts"
sys.path.insert(0, str(scripts))
from contours import compare


class Contours(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, top, left, bottom, right in (
            ("ref", 4, 3, 14, 17), ("stock", 6, 2, 14, 17), ("edit", 4, 3, 13, 17)
        ):
            mask = np.zeros((18, 20), np.uint8)
            mask[top:bottom, left:right] = 255
            self.save(name, mask)
        self.spec = dict(photo="ref.png", guides={
            "upper": ["T", [[6, 4], [13, 4]]], "lower": ["B", [[6, 13], [13, 13]]],
            "left": ["L", [[8, 3], [10, 3]]], "right": ["R", [[8, 17], [10, 17]]],
        }, variants={n: dict(mask=n + ".png", camera="A", pose="fixed") for n in ("stock", "edit")})
        self.views = {"front": self.spec}

    def save(self, name, mask):
        cv.imencode(".png", mask)[1].tofile(self.root / (name + ".png"))

    def test_command(self):
        path = self.root / "trial.json"
        path.write_text(json.dumps({"views": self.views}), encoding="utf-8-sig")
        raw = subprocess.check_output([sys.executable, "-B", str(scripts / "contours.py"), str(path)])
        data = json.loads(raw)["front"]["variants"]
        self.assertEqual(data["stock"]["n"], 22)
        self.assertAlmostEqual(data["stock"]["mae_px"], 19 / 22)
        self.assertEqual(data["stock"]["edges"]["upper"]["bias_px"], 2)
        self.assertEqual(data["stock"]["edges"]["left"]["bias_px"], -1)
        self.assertEqual(data["edit"]["regressions"], ["lower"])
        self.assertLess(data["edit"]["delta_px"], 0)
        self.assertEqual(data["edit"]["p95_px"], 1)

    def test_manual_edges_and_tolerance(self):
        item = compare(self.views, self.root, tolerance=1, snap=False)["front"]["variants"]["edit"]
        self.assertEqual(item["edges"]["upper"]["bias_px"], -0.5)
        self.assertFalse(item["regressions"])

    def test_bad_controls(self):
        for key in ("camera", "pose"):
            with self.subTest(key=key):
                variant = self.spec["variants"]["edit"]
                old = variant[key]
                variant[key] = "changed"
                with self.assertRaisesRegex(ValueError, key):
                    compare(self.views, self.root)
                variant[key] = old
        with self.assertRaisesRegex(ValueError, "same variants"):
            compare(dict(self.views, rear=dict(self.spec, variants=dict(self.spec["variants"], c={}))),
                    self.root)

    def test_invalid_images(self):
        for shape, msg in [((18, 20), "Missing foreground"), ((17, 20), "grids differ"),
                           ((18, 20, 4), "without alpha")]:
            with self.subTest(shape=shape):
                self.save("edit", np.zeros(shape, np.uint8))
                with self.assertRaisesRegex(ValueError, msg):
                    compare(self.views, self.root)

    def test_bad_scanlines(self):
        for pts in ([[12, 4], [10, 4]], [[20, 4]], [[6, 18]], [[-1, 4]], [[1.5, 4]]):
            self.spec["guides"]["upper"][1] = pts
            with self.assertRaises(ValueError):
                compare(self.views, self.root)

    def test_no_contrast_keeps_guide(self):
        self.save("ref", np.zeros((18, 20), np.uint8))
        item = compare(self.views, self.root)["front"]["variants"]["edit"]["edges"]["upper"]
        self.assertEqual(item["snapped"], 0)
        self.assertEqual(item["bias_px"], -0.5)
