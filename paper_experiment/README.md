# 复现实验

请将压缩包解压到可写目录，保留三个并列文件夹。paper_experiment 为本轮代码和结果，pso_experiment 中的 swarm.py 与 compare.py 提供第一轮基线函数，concrete+compressive+strength 保存用户提供的数据及原始说明。仅运行 paper_experiment 下的 reproduce.py。

实验环境使用 Windows、Python 3.11.7 与 requirements.txt 中的软件版本。作图默认使用微软雅黑。

在 paper_experiment 文件夹打开终端，按需执行以下命令。

    python -m pip install -r requirements.txt
    python reproduce.py

默认从权值、原表和现有结果复核逐样本预测，重新生成汇总表和图片。若需从权值重新计算折外指标，执行下列命令。

    python reproduce.py --reevaluate

若需完整重训，在副本中执行下列命令。重训会更新两个试验目录及图表，静态中文报告保留本次记录。

    python reproduce.py --retrain

程序按 folds、solvers、train、evaluate、audit、plots 的顺序工作。五进程并行，各进程的 BLAS 线程设为 1。训练耗时因硬件和负载不同而波动，浮点误差可能令粒子搜索轨迹不同。不要混用不同批次的权值和数据划分。

## 数据与输出

- results 与 replication 对应 A、B 两轮。各轮中 1 至 5 号子目录依次为测试折。dataset.npz 保存数组和索引，swarm 文件保留 PSO 轨迹，fit 文件保留全部候选的验证最优权值及训练记录。
- folds.csv 给出 Excel 行号、配方编号和测试、验证折。validation.csv 含所有候选，chosen 表示验证集选择。predictions.csv 为选定模型逐记录预测。curves.csv 记录选中模型在本地精化阶段的训练轨迹，pso.csv 为原始长程粒子群轨迹。局部目标 objective 为标准化半 MSE 加惩罚项，train_rmse 和 val_rmse 已换回 MPa。
- paper/summary.csv 中 rmse、mae、r2、mse 为合并折外预测的指标。rmse_1 和 rmse_2 对应两种划分。run_rmse_sd 是 30 个模型的测试 RMSE 样本标准差，不能用作独立样本标准误。
- seconds、nf、ng 为验证选中配置的耗时、前向和梯度求值次数。grid_seconds、grid_nf、grid_ng 包括所有备选系数。前向次数含线搜索试探和梯度求值对应的前向，不含验证和诊断。first 为局部第一步后与更新前的目标值之比，rises 为上升次数，bt 为回溯次数，resets 为方向回退次数。
- comparisons.csv 中 difference 为主方案减对照的合并 RMSE 差值。wins 按每折三个初值的平均 RMSE 比较，折之间存在样本依赖。

数据归属 Prof. I-Cheng Yeh。原始说明和版权信息随数据文件保留。I-Cheng Yeh (1998), Modeling of strength of high performance concrete using artificial neural networks, Cement and Concrete Research 28(12), 1797–1808. [UCI 数据集](https://doi.org/10.24432/C5PK67)。
