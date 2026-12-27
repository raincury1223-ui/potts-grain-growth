"""从进程启动到所有结果落盘，限时 60 秒。"""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        command = [sys.executable, str(root / "main.py"), "--N", "100", "--q", "16",
                   "--T", "0.5", "--seed", "42", "--steps", "500",
                   "--frame-interval", "10", "--output", tmp]
        t = perf_counter()
        try:
            subprocess.run(command, check=True, timeout=60)
        except subprocess.TimeoutExpired:
            raise SystemExit("运行超过 60 秒") from None
        elapsed = perf_counter() - t
        output = Path(tmp)
        with Image.open(output / "grain_growth.gif") as gif:
            if gif.n_frames != 51 or len(list((output / "frames").glob("*.png"))) != 51:
                raise RuntimeError("帧数异常")
        with Image.open(output / "grain_area.png") as plot:
            plot.verify()
        with (output / "statistics.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        if [int(r["mcs"]) for r in rows] != list(range(0, 501, 10)):
            raise RuntimeError("CSV 采样时刻异常")
        grid = np.load(output / "final_grid.npy", allow_pickle=False)
        params = json.loads((output / "run.json").read_text(encoding="utf-8"))["parameters"]
        if grid.shape != (100, 100) or params["seed"] != 42:
            raise RuntimeError("末态点阵或运行参数异常")
        print(f"End-to-end: {elapsed:.2f} s (target < 60 s)")
        if elapsed >= 60:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
