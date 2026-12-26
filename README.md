# 短程粒子群搜索与 Armijo 线搜索的正则化神经网络优化

本仓库提供《基于短程粒子群搜索与 Armijo 线搜索的正则化神经网络优化研究》对应的实验代码、复核脚本、保存的模型权重及原始公开数据集。

研究围绕单隐层前馈神经网络（8–15–1，151 个参数）的两阶段优化展开：分析粒子群优化（PSO）向 Adam 交接时因首步尺度过大导致的损失反弹，实现带方向范数限制、内积下降检验与倍增/减半 Armijo 回溯线搜索的局部更新（LSAdam），并在 UCI 混凝土抗压强度数据集上按配方分组完成两轮五折交叉验证（共 22 种配置、1500 个候选训练记录、135960 条折外预测），同时纳入等预算随机搜索、L-BFGS 与变量投影（Variable Projection）对照。

## 主要结果摘要

两轮配方分组五折交叉验证（428 个配方组，合并 6180 条折外预测）的核心对比：

| 训练方案 | A 轮 RMSE (MPa) | B 轮 RMSE (MPa) | 合并 RMSE (MPa) | MAE (MPa) | $R^2$ | 含选参平均前向次数 | 平均耗时 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 PSO–Adam | 7.607 | 7.416 | 7.512 | 5.644 | 0.7976 | 328081 | 36.502 |
| **短程 PSO–LSAdam，正则化（主方案）** | **6.779** | **6.598** | **6.689** | **4.930** | **0.8395** | **7580** | **0.887** |
| 主方案取消早停 | 6.722 | 6.470 | 6.597 | 4.861 | 0.8439 | 39706 | 5.837 |
| 随机搜索–LSAdam，正则化 | 6.878 | 6.463 | 6.674 | 4.985 | 0.8402 | 8132 | 1.085 |
| 正则化 L-BFGS | 6.626 | 6.712 | 6.669 | 4.926 | 0.8405 | 614 | 0.130 |
| 变量投影 LSAdam | 6.728 | 6.438 | 6.585 | 4.835 | 0.8445 | 3818 | 0.613 |

> 完整 22 种配置的指标见 [`paper_experiment/paper/summary.csv`](paper_experiment/paper/summary.csv)。

## 目录结构

```text
.
├── concrete+compressive+strength/   # UCI 原始数据集与版权说明（保留原目录名以兼容相对路径）
│   ├── Concrete_Data.xls
│   └── Concrete_Readme.txt
├── paper_experiment/                # 核心实验代码、保存的权重与汇总结果
│   ├── reproduce.py                 # 一键复现入口（默认复核并重绘图；支持 --reevaluate / --retrain）
│   ├── folds.py                     # 配方分组五折划分与标准化
│   ├── solvers.py                   # 短程 PSO、LSAdam、L-BFGS、变量投影等求解器
│   ├── train.py                     # 22 种配置并行训练与验证选参
│   ├── evaluate.py                  # 折外预测与指标汇总
│   ├── audit.py                     # 权重与折外预测独立复算及聚类配对 Bootstrap
│   ├── plots.py / handoff.py        # 汇总图与同起点交接实验
│   ├── requirements.txt
│   ├── results/                     # A 轮五折数据划分、权重与日志
│   ├── replication/                 # B 轮五折数据划分、权重与日志
│   └── paper/                       # 复核后的汇总表与图表
├── pso_experiment/                  # 第一轮基线依赖模块（供 paper_experiment 调用）
│   ├── swarm.py
│   └── compare.py
└── optimization_paper/              # 独立逐步轨迹核查与矢量图重建脚本
    ├── check.py                     # 校验 1500 个候选配置、135960 条预测与 30 条轨迹的 Armijo/回溯恒等式
    ├── figures.py                   # 重建矢量图（剖面、交接、逐折、收敛、Bootstrap 区间）
    ├── extras.py                    # 重建矢量图（PSO 轨迹、回溯分布、折外散点、开销对比）
    ├── metrics.py                   # 由 summary.csv 生成 LaTeX 表格行
    ├── data/                        # 绘图汇总表
    ├── review_data/                 # 核查日志（含 step_checks.csv）
    └── figures/                     # 矢量 PDF 插图
```

## 环境配置与复现

实验在 Windows + Python 3.11.7 环境下完成，依赖见 `paper_experiment/requirements.txt`。

```bash
python -m pip install -r paper_experiment/requirements.txt
```

### 1. 快速复核（基于已保存权重，无需重训）

在 `paper_experiment` 目录下运行默认复现流程（复算折外预测、聚类 Bootstrap 区间、同起点交接实验并重建图表）：

```bash
cd paper_experiment
python reproduce.py
```

如需从已保存权重重新汇总折外指标：

```bash
python reproduce.py --reevaluate
```

### 2. 完整重新训练（从原始 Excel 数据从头运行）

```bash
cd paper_experiment
python reproduce.py --retrain
```

> 五进程并行执行，各进程 BLAS 线程设为 1；不同硬件下的运行耗时会有波动。

### 3. 独立审计与论文矢量图重建

返回仓库根目录后进入 `optimization_paper`，可独立检验所有配方分组、梯度/步长约束、Armijo 条件及累计回溯次数恒等式，并重建全部矢量 PDF 图表：

```bash
cd optimization_paper
python check.py
python figures.py
python extras.py
```

更多字段与文件说明可参见 [`paper_experiment/README.md`](paper_experiment/README.md)。

## 数据集版权与引用

本仓库包含的 `concrete+compressive+strength/Concrete_Data.xls` 来自 UCI Machine Learning Repository 的 **Concrete Compressive Strength** 数据集：

- **许可协议**：[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)；原始说明文件 [`concrete+compressive+strength/Concrete_Readme.txt`](concrete+compressive+strength/Concrete_Readme.txt) 明确注明在保留 Prof. I-Cheng Yeh 版权声明与原论文引用的前提下允许无限重用。
- **数据来源与引用**：
  - Yeh, I-Cheng (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67
  - Yeh, I-Cheng (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797–1808. https://doi.org/10.1016/S0008-8846(98)00165-3

## 开源许可

- 本仓库中的原创代码采用 [MIT License](LICENSE) 开源。
- `concrete+compressive+strength/` 目录下的第三方数据集沿用其原始 CC BY 4.0 许可及 `Concrete_Readme.txt` 中的版权声明。
