import sys
import unittest
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "spatial-vision" / "scripts")]
from boundary import measure
from nest import anchored
from refine import edge, error, optimize
from weights import check


class Flow(unittest.TestCase):
    def test_control_veto(self):
        def evaluate(x, _):
            return [abs(.75-x)*40, max(x-.5, 0)*10]
        best, trials = optimize(evaluate, 0, 0, 1, .5, 5, 0, .1)
        self.assertEqual(best["value"], .5)
        self.assertTrue(any(t["value"] == .75 and t["reason"] == "control" for t in trials))
        self.assertEqual(len({t["value"] for t in trials}), len(trials))

    def test_missing_and_no_gain(self):
        for scores in [[None, 0], [1, 0], [float("nan"), 0]]:
            best, _ = optimize(lambda x, i: scores if i else [1, 1], 0, 0, 1, .5, 4, .1, .01)
            self.assertEqual(best["value"], 0)

    def test_scan_direction(self):
        ref = np.ones((32, 32)) * .4
        ref[:, 8:16] = .05
        ref[:, 16:20] = 1.
        ref[:, 20:24] = 0.
        for side, arr in zip(["left","right","top","bottom"],
                              [ref,ref[:, ::-1],ref.T,ref[:, ::-1].T]):
            view = {"rect":[0,0,32,32],"from":side}
            e = edge(arr, view)
            self.assertTrue(np.all(e == 8))
            self.assertEqual(error(e, e+2, view), 2)
            self.assertIsNone(error(e, np.full_like(e, np.nan), view))

    def test_center(self):
        im = np.full((20, 50), 128, np.uint8)
        im[:, 25] = 5
        rows = measure(im, [(24, 0), (26, 19)], 4, 7)
        self.assertTrue(all(r["x"] == 25 and r["width_x"] == 1 for r in rows))

    def test_local_detail_does_not_move_global_plane(self):
        y, x = np.indices((64,64))
        base = np.full_like(x, 2., dtype=np.float32)
        valid = (x>8)&(x<55)&(y>8)&(y<55)
        bump = (.02*np.exp(-((x-30)**2+(y-32)**2)/20)).astype("f")
        layer, info = anchored(base, [base+bump, base+bump+.001*x], valid, 6, 5)
        self.assertLess(info["moment"], 1e-7)
        self.assertGreater(layer[32, 30], .005)
        self.assertTrue((layer[~valid] == 0).all())

    def test_corrupt_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"file"
            p.write_bytes(b"abc")
            with self.assertRaises(ValueError):
                check(p, dict(size=3, sha256="0"*64))


if __name__ == "__main__":
    unittest.main()
