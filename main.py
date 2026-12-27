"""二维 q-state Potts 命令行入口。"""

import argparse
import csv
import json
import platform
import sys
from dataclasses import astuple, fields
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import PIL

from potts.analysis import Statistics
from potts.model import Potts
from potts.simulation import simulate
from potts.visualization import plot_areas, render_frame, save_gif


def parse_args() -> tuple[argparse.Namespace, Potts]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--N", "--n", type=int, default=100, help="正方形点阵边长")
    parser.add_argument("--q", type=int, default=16, help="取向数量")
    parser.add_argument("--T", "--temperature", type=float, default=0.5, help="约化温度")
    parser.add_argument("--steps", type=int, default=500, help="总 MCS")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--frame-interval", type=int, default=10, help="采样间隔（MCS）")
    parser.add_argument("--no-gif", action="store_true", help="跳过 GIF 合成")
    parser.add_argument("--output", type=Path, default=Path("output"), help="结果目录")
    args = parser.parse_args()
    if args.steps < 0 or args.frame_interval < 1:
        parser.error("steps 须非负，frame-interval 须为正")
    try:
        model = Potts(args.N, args.q, args.T, args.seed)
    except ValueError as error:
        parser.error(str(error))
    return args, model


def output_folder(root: Path) -> Path:
    """重复运行保留上一轮文件，避免混用不同轮次的帧。"""
    root.mkdir(parents=True, exist_ok=True)
    if not any(root.iterdir()):
        return root
    index = 2
    while (root / f"run-{index:03d}").exists():
        index += 1
    return root / f"run-{index:03d}"


def run(args: argparse.Namespace, model: Potts) -> Path:
    folder = output_folder(args.output)
    frames = folder / "frames"
    frames.mkdir(parents=True)
    rows, paths = [], []
    params = f"N = {args.N}    q = {args.q}    T = {args.T:g}    seed = {args.seed}"
    print(params, flush=True)
    digits = max(4, len(str(args.steps)))
    for grid, stats in simulate(model, args.steps, args.frame_interval):
        path = frames / f"frame_{stats.mcs:0{digits}d}.png"
        render_frame(grid, stats, args.q, args.T, args.steps).save(path)
        rows.append(stats)
        paths.append(path)

    np.save(folder / "final_grid.npy", model.snapshot(), allow_pickle=False)
    metadata = {
        "parameters": {key: value for key, value in vars(args).items() if key != "output"},
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__, "Pillow": PIL.__version__,
        },
    }
    (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with (folder / "statistics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(f.name for f in fields(Statistics))
        writer.writerows(astuple(r) for r in rows)
    plot_areas(rows, folder / "grain_area.png", params)
    if not args.no_gif:
        save_gif(paths, folder / "grain_growth.gif")
    print(f"{args.steps} MCS | {len(rows)} frames | energy {rows[0].energy} -> {rows[-1].energy}")
    return folder


def main() -> int:
    start = perf_counter()
    args, model = parse_args()
    try:
        folder = run(args, model)
    except OSError as error:
        print(f"无法读写模拟结果：{error}", file=sys.stderr)
        return 2
    print(f"Elapsed: {perf_counter() - start:.2f} s")
    print(f"Output: {folder.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
