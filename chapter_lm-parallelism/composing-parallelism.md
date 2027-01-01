# 组合并行与拓扑（Composed Parallelism and Topology）
:label:`sec_lm_composing_parallelism`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.7 Composed Parallelism and Topology · T4 (T0 cost model; T1 gloo)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.7。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 一种配置是数据、张量（tensor）、流水线、上下文（context）与专家（expert）各轴上的网格（mesh），映射到集群的链路上，而由五节公式建成的代价模型（cost model）在任何一种可行配置运行之前给它们排出次序。
**开篇：** 读者从 6.2 到 6.6 各有一个内存公式和一个每步字节公式，以及第 5 章的链路数字。一个具体例子：十六块图形处理器（graphics processing unit, GPU）上的 Qwen3-8B 允许世界大小（world size）在四个轴上的 35 种有序因子分解；大多数放不进 40 GB，在放得进的那些里，有的比另一些慢三倍。开放问题：由各部分组成的代价模型是否预测测得次序，以及它在何处出错。
**要教的内容：**
- 网格：命名轴、它们的次序、哪一轴跨越哪条链路；按暴露体积放置（把暴露字节最大的轴放到最快的链路上）；常见次序（张量并行最内，然后上下文并行、流水线并行，数据并行最外）作为结果而不是定律，以及它何时翻转。
- 可行性：由五个 `*_costs` 函数得到的每 GPU 内存、由全局批量得到的微批量（microbatch）计数、可整除性；`d2l.enumerate_configs` 返回可行列表以及带理由的被拒者。
- 步时模型：按形状测得的 GEMM 效率下的计算、来自 6.4 模拟器的流水线气泡（bubble）、来自 alpha-beta 拟合的每轴一项暴露项、跨节点的分层分片（hierarchical sharding）；模型浮点运算利用率（model FLOPs utilization, MFU）作为因子的乘积，每个因子是瀑布图的一根柱；弱缩放对照强缩放，以及固定全局批量下最大有用 GPU 数。
- 两句话的库图景，链接 `tab_training_tools`；一份 TorchTitan 配方作为配置的可执行形式。
**推导：** 放置与 MFU 瀑布（蓝图 ch06 6.7 D1、D3）。对暴露体积 U_1 >= U_2 与链路 beta_1 >= beta_2 的轴，把更大体积分给更快链路更好，优势为 (U_1 - U_2)(1/beta_2 - 1/beta_1) >= 0，相邻交换把它延伸到 n 个轴（重排不等式）。以执行的 FLOPs 为 rho_r Phi（完全重计算下 rho_r = 4/3）、平均 GEMM 效率 eta、气泡份额 b 与暴露时间 T_exp，T_step = rho_r Phi / (N F eta (1 - b)) + T_exp 且 MFU = (eta (1 - b) / rho_r) / (1 + T_exp / T_compute)，因此在任何通信之前 MFU 被 eta (1 - b) / rho_r 界住。最小数值情形：把 2^a 有序因子分解成四个因子的数目是 C(a+3, 3)，16 块 GPU 为 35，32 块为 56，`enumerate_configs` 在无约束下精确返回。
**笔记本：**
1. 问题：代价模型对两节点上 Qwen3-8B 布局的排序是否与测量一致，测得 MFU 是否分解成预测的因子？
2. 单节点校准（在两节点运行之前预先登记）：按形状的 GEMM 效率表（`lm-matmul-eff`）、来自 6.2 扫描的重叠参数、来自 `lm-pp-calibration` 的阶段时间；没有任何参数在它所评判的布局上调过。
3. T0：全局批量 512 x 4,096 词元（token）下 16 块 GPU 的 `enumerate_configs`；带 NVSwitch 行与 PCIe 对行的 `ParallelCostModel.rank`；前三名、一种预测为慢的布局，以及一种跨节点张量并行布局作为对照。
4. T4（来自一次两节点分配的已提交包，约一小时）：所选布局用 TorchTitan 运行（若钉住的配方集支持其 TP、PP 与 CP 则用 Qwen3-8B，否则用已核验的 Llama-3-8B 形状并打印 `ModelShape`），八分钟运行；测得步时、两种约定下的 MFU、`exposed_comm`、每秩时间线。
5. 瀑布：每次运行，eta 来自仅计算的计算核（kernel），b 来自 PP 时间线，T_exp 来自 `exposed_comm`；乘积对照报告的 MFU（在 5% 以内；更大的缺口归因于未建模余项，并点名）。
6. 可选：一次四节点遍，以及 17 亿混合的一次 EP = 16 运行（6.6 的那一个测得的跨节点全到全点）。
7. 缩减的 T1 配置：CPU 上的网格与代价模型单元；2 秩 gloo 网格测试组成员关系；构建机单 GPU 上的 GEMM 效率校准作为方法演示，其数字不用于 A100 预测。
8. 能经受噪声的主张：前三名的测得次序是预测次序；预测为慢的布局至少慢预测因子；步时在预测的 15% 以内；跨节点张量并行布局按 5.6 比值所预测的因子更慢。
**图：** `fig_lm_par_mesh_links`（两节点链路上的五个轴，一块 GPU 的组被高亮）；`fig_lm_par_layout_rank`（图：所跑布局的预测对照测得步时）；`fig_lm_par_mfu_waterfall`（图：每次运行作为柱的 MFU 因子）。
**重述 / 前向：** `eq_dp_cost`（弱缩放对照强缩放）；`eq_global_batch`（全局批量作为设备批量乘秩乘累积；复用，不再推导）；`sec_batch_size`（临界批量给有用全局批量设上限）；`sec_scaling-laws`（6ND）；`sec_training_systems` 与 `tab_training_tools`（链接）；5.6 的 `axis_ratio` 与 `layout_fit`（本节细化的一阶计算器）；5.7 的分层全归约。前向：无。
**练习：** 6 到 8。推导 Qwen3-8B 的 DP 2 x TP 4 x PP 2 的每秩内存（推导）；推导在 2M 词元批量下、三种 (t, p, c) 选择中保持 FSDP 重叠的最大 GPU 数（推导）；在固定全局批量下测量从 8 到 16 块 GPU 的强缩放，并标出最佳布局的 MFU 下降处（测量）；测量跨两节点的分层分片对照扁平分片并比较字节（测量）；用第五个轴核对因子分解计数（核对）；开放：为混合加上 EP = 16 并重新排序；第二个开放：为顶级布局写 TorchTitan 配方，并把它的 MFU 约定与本书的比较。
**作者笔记：** 陷阱（蓝图 6.7）：在随后被评判的布局上调代价模型（因此预先登记与单节点校准）；混用 MFU 约定（因果注意力计入或不计入、重计算计入或不计入、嵌入与头计入或不计入）；在不同全局批量下比较布局；一种布局需要比全局批量提供的更多微批量；从不同节点上的一次运行读取一种布局的 MFU；把“TP 至多 8”当作定律；在计时区域里忘记优化器步、数据加载与检查点；相信一个规模上的最佳布局在另一规模上也最佳。风险：TorchTitan API 与配方漂移（钉住一次提交；已核验的 Llama-3-8B 配方作为退路；代价模型接受任一 `ModelShape`）；分配规模（核心是两节点约一小时；四节点遍与 EP = 16 可选，从上一发布的包连同日期展示或省略）；受限的 Llama 分词器（优先 Qwen3 路径）；跨节点 TP 运行可能因内存失败（短步数与超时）；把模型过拟合到集群（发表残差）；TorchTitan 的 MFU 约定不同（两者都打印）。导出：`d2l.ParallelConfig`、`d2l.make_mesh`、`d2l.enumerate_configs`、`d2l.ParallelCostModel`；工件 `lm-matmul-eff`、`lm-mfu-table`（JSON：配置 id 到模型、GPU、布局、每 GPU 每秒词元、MFU、约定、来源日志；由 5.8 消费）。2.1M 词元的参考全局批量只适用于 6.7，是参考模型一步的四倍；不对这里运行的任何模型的临界批量作主张。细节：蓝图 ch06 6.7（D1 到 D5、步骤、风险）。EP = 16 运行可选，在核心分配之外。
**来源：**
- 论文：[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)（组合与拓扑感知放置）；[TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training](https://arxiv.org/abs/2410.06511)（可执行组合）；[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（一次前沿运行的轴次序及其 MFU）；[MegaScale](https://arxiv.org/abs/2402.15627)（一万块 GPU 上的 MFU 及其背后的杠杆）。
- 代码与文档：[TorchTitan](https://github.com/pytorch/torchtitan)（配方、多节点 SLURM 脚本）；[DeviceMesh tutorial](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html)；[Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)（代价模型点名的旋钮）。
- 课程、教程与博客：[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（作为定性地面真值的配置扫描）；[Scaling Book: training](https://jax-ml.github.io/scaling-book/training/)（解析组合）；[Berkeley Scalable AI syllabus](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf)（其单节点并行作业）。
-->
