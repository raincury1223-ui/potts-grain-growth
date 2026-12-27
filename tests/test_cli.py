import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from potts.analysis import measure


class OutputTests(unittest.TestCase):
    def test_output_file_conflict_is_reported(self):
        script = Path(__file__).resolve().parents[1] / "main.py"
        with tempfile.TemporaryDirectory() as tmp:
            conflict = Path(tmp) / "existing.txt"
            conflict.write_bytes(b"keep")
            run = subprocess.run([sys.executable, str(script), "--output", str(conflict)],
                                 capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertNotIn(b"Traceback", run.stderr)
            self.assertEqual(conflict.read_bytes(), b"keep")

    def test_zero_steps_and_reproducibility_files(self):
        script = Path(__file__).resolve().parents[1] / "main.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run([sys.executable, str(script), "--N", "8", "--q", "17",
                            "--T", "0", "--seed", "13", "--steps", "0", "--output", tmp],
                           check=True, stdout=subprocess.PIPE)
            with Image.open(root / "grain_growth.gif") as gif:
                self.assertEqual(gif.n_frames, 1)
                self.assertEqual(gif.info["duration"], 1200)
            meta = json.loads((root / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["parameters"], dict(N=8, q=17, T=0, steps=0, seed=13,
                                                      frame_interval=10, no_gif=False))
            self.assertEqual(meta["versions"]["numpy"], np.__version__)
            np.testing.assert_array_equal(np.load(root / "final_grid.npy"),
                                          np.random.default_rng(13).integers(17, size=(8, 8)))

    def test_gif_switch_and_repeat_run(self):
        script = Path(__file__).resolve().parents[1] / "main.py"
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp)
            args = [sys.executable, str(script), "--N", "32", "--q", "8", "--T", "0.4",
                    "--steps", "13", "--frame-interval", "6", "--seed", "123", "--output", tmp]
            subprocess.run(args, check=True, stdout=subprocess.PIPE)
            subprocess.run(args + ["--no-gif"], check=True, stdout=subprocess.PIPE)
            second = first / "run-002"
            self.assertFalse((second / "grain_growth.gif").exists())
            with Image.open(first / "grain_growth.gif") as gif:
                self.assertEqual(gif.n_frames, 4)
                for i, path in enumerate(sorted((first / "frames").glob("*.png"))):
                    gif.seek(i)
                    with Image.open(path) as png:
                        field = (20, 20, 532, 532)
                        np.testing.assert_array_equal(gif.convert("RGB").crop(field), png.crop(field))
            with (first / "statistics.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([int(r["mcs"]) for r in rows], [0, 6, 12, 13])
            for r in rows:
                self.assertAlmostEqual(float(r["mean_area"]) * int(r["grain_count"]), 32 ** 2)
            grid = np.load(first / "final_grid.npy")
            stats = measure(grid, 13)
            self.assertEqual(stats.energy, int(rows[-1]["energy"]))
            self.assertEqual(stats.max_area, int(rows[-1]["max_area"]))
            for name in ["statistics.csv", "grain_area.png", "frames/frame_0013.png", "final_grid.npy"]:
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
