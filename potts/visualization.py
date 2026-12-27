"""用离散色标绘制取向图，面积图使用独立的纵轴刻度。"""

from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageColor, ImageDraw, ImageFont

from .analysis import Statistics

INK = "#192E40"
MUTED = "#526A78"
TEAL = "#007A74"
RUST = "#BD501F"
PAPER = "#F6F7F3"
COLORS = (
    "#286D86", "#F5BF64", "#C56359", "#79C6AC",
    "#7A6AA4", "#DE8F5D", "#395477", "#CFD786",
    "#B34E77", "#89B6D8", "#437E64", "#F3DBAA",
    "#985A40", "#49A7AB", "#E8A4AD", "#9395C9",
)


def orientation_rgb(grid: np.ndarray, q: int) -> np.ndarray:
    """给实际出现的取向上色，不分配与 q 成正比的色表。"""
    if q <= len(COLORS):
        palette = np.array([ImageColor.getrgb(c) for c in COLORS[:q]], dtype=np.uint8)
        return palette[grid]
    # 黄金角分散相邻编号的色相，并轮换明度。
    i, positions = np.unique(grid.ravel(), return_inverse=True)
    hsv = np.column_stack(((i * 0.618034) % 1, 0.48 + (i % 3) * 0.12,
                           0.68 + (i % 4) * 0.10))
    palette = (255 * mpl.colors.hsv_to_rgb(hsv)).astype(np.uint8)
    return palette[positions.reshape(grid.shape)]


@lru_cache(maxsize=16)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(mpl.get_data_path()) / "fonts" / "ttf" / filename), size)


def render_frame(grid: np.ndarray, stats: Statistics, q: int,
                 temperature: float, steps: int) -> Image.Image:
    n = len(grid)
    # 整数倍最近邻放大，保证每个格点的显示面积相等。
    side = n * max(1, round(500 / n))
    top = max(0, (500 - side) // 2)
    height = max(500, side)
    frame = Image.new("RGB", (side + 258, height + 40), PAPER)
    field = Image.fromarray(orientation_rgb(grid, q))
    frame.paste(field.resize((side, side), Image.Resampling.NEAREST), (20, 20 + top))
    draw = ImageDraw.Draw(frame)
    x, y = side + 44, (height - 500) // 2 + 20

    def label(offset, value, size=15, color=MUTED, bold=False):
        while size > 9 and font(size, bold).getlength(value) > 198:
            size -= 1
        draw.text((x, y + offset), value, font=font(size, bold), fill=color, anchor="lt")

    label(6, "2D  /  POTTS", 14, TEAL, True)
    label(35, "Grain growth", 26, INK, True)
    label(85, f"{n} × {n}    q = {q}", 16)
    label(112, f"T = {temperature:g}", 16)
    label(170, f"MCS   {stats.mcs} / {steps}", 18, INK, True)
    draw.rectangle((x, y + 201, x + 192, y + 205), fill="#D8E1DF")
    progress = stats.mcs / steps if steps else 1
    if progress:
        draw.rectangle((x, y + 201, x + round(192 * progress), y + 205), fill=TEAL)

    for pos, name, value, color in (
        (244, "Grains", f"{stats.grain_count:,}", INK),
        (331, "Mean area  /  sites", f"{stats.mean_area:,.2f}", TEAL),
        (418, "Max area  /  sites", f"{stats.max_area:,}", RUST),
    ):
        label(pos, name)
        label(pos + 27, value, 33, color, True)
    return frame


def save_gif(paths: list[Path], target: Path) -> None:
    def load(path):
        with Image.open(path) as image:
            return image.convert("P", palette=Image.Palette.ADAPTIVE, dither=Image.Dither.NONE)

    # 逐张交给 Pillow 编码，避免在编码器之外再持有一份完整帧列表。
    remaining = (load(path) for path in paths[1:])
    load(paths[0]).save(target, save_all=True, append_images=remaining, loop=0,
                        duration=[140] * (len(paths) - 1) + [1200], optimize=False)


def plot_areas(rows: list[Statistics], target: Path, subtitle: str) -> None:
    fig = Figure(figsize=(10, 4.8), dpi=160, facecolor=PAPER)
    fig.text(0.075, 0.885, "Grain area over time", size=19, weight="bold", color=INK)
    fig.text(0.075, 0.812, subtitle, size=10, color=MUTED)
    steps = [r.mcs for r in rows]
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.66, bottom=0.16, wspace=0.24)
    for ax, title, values, color, marker in (
        (axes[0], "Mean area (sites)", [r.mean_area for r in rows], TEAL, "o"),
        (axes[1], "Maximum area (sites)", [r.max_area for r in rows], RUST, "s"),
    ):
        ax.set_facecolor(PAPER)
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=12)
        ax.plot(steps, values, color=color, linewidth=1.9, marker=marker, markersize=3.2)
        ax.set_xlabel("Monte Carlo steps (MCS)", color=MUTED, labelpad=7)
        ax.set_ylim(0, max(values) * 1.1)
        extent = max(steps[-1], 1)
        ax.set_xlim(-0.02 * extent, 1.02 * extent)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#D5DEDD", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9, colors=MUTED)
    fig.savefig(target)
