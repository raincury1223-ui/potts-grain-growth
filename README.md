# 二维 q-state Potts 模型 · 晶粒长大

[![Tests](https://github.com/raincury1223-ui/potts-grain-growth/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/raincury1223-ui/potts-grain-growth/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

从随机取向的二维点阵出发，用 Metropolis 单点更新观察晶界迁移。每种颜色对应一个取向。沿上下左右可以相互到达的同色格点组成一个晶粒，跨越图像相对两边的区域也可能属于同一个晶粒。

> **教学演示，参数不代表真实材料。** 温度采用约化单位，面积以格点数计。MCS 衡量更新尝试次数，不能直接换算为真实时间。

![默认参数下从 0 到 500 MCS 的取向演化和同步面积统计](examples/grain_growth.gif)

## 运行

使用 Python 3.11，直接依赖仅有 NumPy、Matplotlib 和 Pillow。在终端中下载仓库并进入项目目录。

~~~bash
git clone https://github.com/raincury1223-ui/potts-grain-growth.git
cd potts-grain-growth
python -m venv .venv
~~~

在 Windows PowerShell 中用 `.\.venv\Scripts\Activate.ps1` 激活环境，在 macOS 或 Linux 中用 `source .venv/bin/activate`。然后安装依赖、运行小规模示例和完整模拟。

~~~bash
python -m pip install -r requirements.txt
python main.py --N 32 --steps 50 --output output/small
python main.py --N 100 --q 16 --T 0.5 --steps 500 --seed 42 --frame-interval 10
~~~

最后一条命令等价于 `python main.py`。若只想跳过 GIF 合成，运行 `python main.py --no-gif`。用 `python main.py --help` 查看全部参数。Matplotlib 直接写入图片，无需打开图形窗口。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--N` | 100 | 点阵边长，整数且至少为 2 |
| `--q` | 16 | 取向数量，整数且至少为 2 |
| `--T` | 0.5 | 非负、有限的约化温度 |
| `--steps` | 500 | 非负整数，0 表示仅输出初态 |
| `--seed` | 42 | 非负整数随机种子 |
| `--frame-interval` | 10 | 采样间隔，单位为 MCS，正整数 |
| `--output` | `output` | 结果根目录 |
| `--no-gif` | 关闭 | 加上此开关可跳过 GIF 合成 |

## 如何读图

![默认模拟中平均晶粒面积与最大晶粒面积随 MCS 的变化](examples/grain_area.png)

两幅图各自使用独立的纵轴刻度。点是实际采样值，线段连接相邻采样点。默认示例中，初始的 8,727 个晶粒到 500 MCS 时剩下 768 个。平均面积从 1.15 增至 13.02 个格点，最大面积从 6 增至 345 个格点。有限温度允许局部能量上升，因此曲线可以出现回落。统计包含只有一个格点的小晶粒。

初态和末态总会保存，即使总步数不能被采样间隔整除。默认运行得到 51 帧。结果目录已有内容时，程序会在其中新建 `run-002`、`run-003` 等子目录，保留旧结果。运行结束时终端会打印本次目录。

| 文件 | 内容 |
|---|---|
| `frames/frame_0000.png` 等 | 按 MCS 编号的取向图和同步统计，格点按整数倍放大 |
| `grain_growth.gif` | 按时间顺序合成的循环动画，末帧停留 1.2 秒 |
| `grain_area.png` | 平均和最大晶粒面积曲线 |
| `statistics.csv` | 依次为 MCS、晶粒数、平均面积、最大面积、总能量，保留未取整的均值 |
| `final_grid.npy` | 末态的整数取向点阵，形状为 $N\times N$ |
| `run.json` | 命令行参数（输出路径除外）、Python 与三个依赖库的版本 |

GIF 每帧最多支持 256 种颜色，取向数量很大时显示颜色可能合并。所有统计均直接使用整数点阵。将下面的路径换成终端打印的本次目录，即可在项目根目录重算末态的面积与能量。

~~~python
from pathlib import Path
import json
import numpy as np
from potts.analysis import measure

folder = Path("output")
run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
grid = np.load(folder / "final_grid.npy", allow_pickle=False)
print(measure(grid, run["parameters"]["steps"]))
~~~

默认示例的末态共有 768 个晶粒，总能量从 18,727 降至 4,376。可以与 [示例 CSV](examples/statistics.csv) 的首行和末行核对。零温时总能量不会上升，正温度下允许涨落。

## 模型与算法

点阵大小为 $N\times N$，上下、左右均采用周期边界。每个格点的初始取向独立均匀抽自 $\{0,\ldots,q-1\}$。采用四最近邻，取 $J=k_B=1$。每条键计一次，取向不同的邻居对贡献一个单位的能量。

$$
H=J\sum_{\langle i,j\rangle}(1-\delta_{s_i,s_j}).
$$

每次有放回地均匀抽取一个格点，从其余 $q-1$ 个取向中等概率选一个候选取向。正反提议概率相同。设四个邻居中与原取向、候选取向相同的数目分别为 $n_{\rm old}$ 和 $n_{\rm new}$，则

$$
\Delta E = J(n_{\rm old}-n_{\rm new}),\qquad
P_{\rm acc} =
\begin{cases}
1 & \Delta E \le 0, \\
\exp[-\Delta E/(k_BT)] & \Delta E > 0,\ T>0, \\
0 & \Delta E > 0,\ T=0 .
\end{cases}
$$

每 $N^2$ 次尝试计为 1 MCS，拒绝也计入。程序预先计算周期邻居下标和四种正能量差的接受概率，按 MCS 批量抽取随机数，再依次判定并立即写回每次接受的更新。同一步内某些格点可能多次被选中，另一些可能从未被选中。

采样时用栈遍历同取向的四连通分量。若共有 $G$ 个晶粒，晶粒面积是各分量的格点数 $A_i$，则 $\bar A=N^2/G$，$A_{\max}=\max_i A_i$。仅沿对角线接触的区域不连通。取向数 $q$ 与晶粒数 $G$ 可以相差很大。

## 自测与性能

每次推送都会触发 [GitHub Actions](.github/workflows/tests.yml)，在 Ubuntu 和 Python 3.11 环境下自动运行全部测试及端到端性能基准。点击页首的 Tests 徽章可查看运行记录。本地可执行相同的检查。

~~~bash
python -m unittest discover -s tests -v
python benchmarks/benchmark.py
~~~

- 验证同取向重赋值的能量差为零，非正能量差必接受，零温拒绝所有升能尝试。
- 对四组正能量差和温度组合各抽样 100,000 次。接受计数与二项分布期望 $np$ 的偏差须不超过 $5\sqrt{np(1-p)}$，其中 $p=\exp(-\Delta E/T)$。
- 在小点阵重放随机序列，逐次重算全局能量并检查每轮的点阵。另测跨边界连通、对角分离、单晶粒、固定种子复现、非整间隔末帧和 GIF 开关。
- 基准脚本用临时目录运行完整默认命令，从启动新 Python 进程计时到进程退出，包含统计、绘图和文件写入。它会检查输出并在用时达到 60 秒时返回失败。

一次完整基准实测为 **5.57 秒**，配置为 Windows、AMD Ryzen 9 7940HX、Python 3.11.5、NumPy 2.4.6、Matplotlib 3.11.2、Pillow 11.1.0。不同机器耗时会变化。在相同软件环境下，固定种子和模型参数可以复现点阵演化。改变采样间隔或关闭 GIF 不消耗额外的模拟随机数。

## 源码导航

`main.py` 解析参数并写文件。`potts/model.py` 实现能量与更新，`potts/simulation.py` 控制步数和采样，`potts/analysis.py` 识别晶粒，`potts/visualization.py` 生成图片和动画。示例保存在 `examples/`，本地运行结果默认由 Git 忽略。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。Copyright (c) 2026 raincury1223-ui.
