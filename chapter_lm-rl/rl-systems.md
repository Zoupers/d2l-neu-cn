# 强化学习训练系统（RL Training Systems）
:label:`sec_lm_rl_systems`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“8.5 RL Training Systems · T3”）。
蓝图：docs/llm/blueprints/ch08_rl.md section 8.6。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 生成主导强化学习的计算，因此系统把推演（rollout）与更新分开，而分开的代价是：梯度（gradient）来自一个落后若干步的策略（policy）的样本。
**开篇：** 在 8.4 里，阶段计时器把采样排在每一步的第一：256 词元（token）的回答在批量宽度下要 256 次前向，更新只要一次。推理（inference）引擎采样比训练器的前向快好几倍，但它持有自己的一份权重（weight）副本，在自己的进程里，带着自己的计算核（kernel）与精度（precision）。悬而未决的问题是：当样本来自落后一、四或十六个优化器（optimizer）步的采样器时，梯度意味着什么。
**要教的内容：**
- 作为四阶段流水线的强化学习步：生成、验证或打分、更新与权重同步，在共享时间线上用 `cuda.synchronize` 计时，并作为甘特图读取；屋顶线（roofline）看法（训练与预填充（prefill）约每词元 $6N$ 浮点运算次数（FLOPs），解码（decode）在批量到达脊点（ridge point）之前内存受限）。
- 引擎与训练器作为两个服务：共置（一个进程组，更新期间引擎休眠，权重就地重载）对照解耦（分开的 GPU 池，权重由 NCCL 广播、CUDA IPC 句柄推送，或在 LoRA 下只推适配器（adapter））；权重字节 $2N$（0.6B 为 1.2 GB，1.7B 为 3.4 GB）；FSDP 在推送前按层全收集（all-gather）；带版本的批量。
- 带最优的计时模型：$T_{\textrm{col}} = (t_g + t_\tau)/G + c + s$，同步拆分 $T^*_{\textrm{sync}} = (\sqrt{t_g} + \sqrt{t_\tau})^2/G + s$，生成份额 $G_g^* = G\sqrt{t_g}/(\sqrt{t_g} + \sqrt{t_\tau})$，异步 $T_{\textrm{async}} = \max(t_g / G_g,\ t_\tau / G_t + s)$，异步相对同步的加速被 $1 + 2\sqrt{t_g t_\tau}/(t_g + t_\tau) \le 2$ 界住。
- 策略滞后与校正：序列级重要性权重 $\pi_\theta / \pi_e$ 无偏，逐词元替代目标有偏且方差更低，权重的散布随回答长度增长，截断用有界偏差换取封顶方差，滞后为零时训练器与引擎的对数概率不匹配本身就是异策略（off-policy）误差的来源。
- 2026 年的校正作为一个设计空间，用一段：裁剪或掩码的重要性权重（小滞后稳健，大滞后不稳健）、按有效样本量缩放学习率（learning rate）并带闭式（closed-form）基线（baseline）的方差受控异策略更新、无比率的异策略学习，以及单推演异步优化；一次运行需要哪一种，取决于布局产生的滞后。
**推导：** 有效样本量以及它减半时的滞后。有 $n$ 个权重 $w_i$，$\textrm{ESS} = (\sum_i w_i)^2 / \sum_i w_i^2$；若逐词元对数比独立、方差 $s^2$、跨 $T$ 个词元，则序列对数权重是方差 $\varsigma^2 = T s^2$ 的高斯，且 $\textrm{ESS}/n \to e^{-\varsigma^2}$；若 $s^2$ 随滞后 $k$ 线性增长，ESS 在 $k_{1/2} = \ln 2 / (T s_1^2)$ 减半。最小情形：四个样本权重 $(1, 1, 1, 1)$ 给出 ESS 4，权重 $(2, 2/3, 2/3, 2/3)$ 给出 $16/5.33 = 3.0$，权重 $(4, 0, 0, 0)$ 给出 1。笔记本在 $\varsigma \in \{0.3, 0.6, 1.0\}$ 下把 $\textrm{ESS}/n$ 对照蒙特卡洛（0.914、0.698、0.367）核对到 1% 之内，并把序列权重的枚举无偏性核对到 `1e-12`。
**笔记本：**
1. 问题：共置与拆分布局下，每个强化学习步的墙钟时间如何在阶段之间切开，策略滞后对每个优化器步的准确率（accuracy）做什么？
2. 模型与数据：`Qwen/Qwen3-1.7B-Base`，全参数 FSDP2（训练状态 27.5 GB，三块训练 GPU 上每块 9.2 GB），以及 8× A100 40 GB 上张量并行 1 的 vLLM 副本；`d2l.ArithmeticTasks('mixed')`，$K = 8$，每步 128 个提示，至多 512 个新词元，GRPO 配 8.4 的常数除数且不归一化。五次 T3 运行：带休眠模式的共置（滞后 0）、同步拆分 4+4（滞后 0）、最大滞后 1、4 与 16 的异步拆分；每次运行校准五步，然后跑能放进两小时的固定优化器步数。
3. 核对：计时模型的预言对照测得阶段时间，在 15% 之内；每个滞后的有效样本量比例与平均 $|\log \rho|$；权重同步往返（滞后 0 时八条固定序列的引擎对数概率在测得的 bf16 容差之内）。
4. 能经受噪声的主张：每种布局下生成都占 GPU 秒的最大份额；异步布局相对同步布局缩短步时，幅度小于该界；滞后 1 时每个优化器步的准确率在共置运行的两种子范围之内不变，滞后 16 时落到范围之外，ESS 比例预言顺序。
5. 缩减的 T1 配置：一块 GPU 上带 LoRA 的 Qwen3-0.6B，共置对照模拟拆分（两个进程共享 GPU），15 步、每步 32 个提示，滞后 0 与 1，两个随机种子；主张限于归因与校正代码的正确性。一个 T0 单元通过 `d2l.simulate_pipeline` 回放已提交的 `lm-rlsys-logs`，并复现测得的步时。
6. 复用：`d2l.grpo_train`（8.4）、`d2l.launch`（6.1）、`d2l.fsdp_wrap` 与 `d2l.fsdp_train_step`（6.2）、`d2l.chip_specs`（5.1）。
**图：** `fig_lm_rls_layouts`（两种放置，带权重同步路径与带版本的批量队列）；`fig_lm_rls_lag`（图：每个优化器步的准确率与 ESS 比例对照滞后）；`fig_lm_rls_gantt`（图：两种布局下一步的阶段时间线）。
**重述 / 前向：** `sec_mdl-bayesian-computation`（重要性采样重加权一个分布的样本，以估计另一个分布下的期望；有效样本量度量损失）；`sec_hardware`（`subsec_hw-two-workloads`：解码带宽受限，预填充计算受限）。前向：13.2（引擎自己的批处理）。
**练习：** 6 到 8。推导：独立词元模型下滞后 $k$ 的 ESS；异步加速界及其在 $t_g = t_\tau$ 的最大值。测量：同步时间对照模型规模与链路（NVLink 对对照 PCIe）；256 个回答上滞后为零时训练器与引擎的对数概率差距。开放：已提交日志上滞后 16 的掩码比率与方差受控更新，哪种校正恢复滞后 1 的曲线。
**作者笔记：**
- 策略滞后是本节的受控变量；蓝图的四布局设计（ch08 §8.6）缩减为上面五次运行，共置与同步布局作为滞后为零的参考。蓝图的 `Qwen3-4B-Base` 目标被运行模型 `Qwen3-1.7B-Base` 替换；若内存允许，4B 是拉伸目标，训练器至少三块 GPU（状态 64.4 GB）。
- 没有 `cuda.synchronize()` 的计时测的是排队，不是工作。在相等 GPU 数与批量下比较布局，用每 GPU 小时训练的词元与每墙钟小时的准确率，绝不用“每小时步数”。一块 GPU 上两个进程不是解耦；在 T1 单元里说明这一点。
- 引擎与训练器在滞后为零时对数概率就不一致（计算核、精度、采样路径）；任何滞后实验之前，在 256 个回答上测量不匹配（均值、标准差、超过 0.1 的比例），因为它是每一种校正的地板。
- 权重同步对版本敏感：`d2l.sync_weights` 包装 vLLM 的权重重载与休眠唤醒钩子（hook）（`mode` 属于 `nccl`、`ipc`、`lora_only`）；作者在 `config.json` 记录 vLLM、torch 与 transformers 版本。回退：若 FSDP2 与 vLLM 在 NCCL 上争用，则仅同步 LoRA；仅 PCIe 的节点把同步代价改变一个数量级，因此先测链路带宽。
- 不要重教：重要性采样与 ESS（`sec_mdl-bayesian-computation`）、屋顶线（`sec_perf_model`）、过时样本比率及其裁剪（`sec_rl_sequences`、`sec_ppo`）。不要引用任何系统相对另一系统报告的加速；`tab_lm_rls_systems` 点名每个系统做什么，而不是有多快。
- 托管：T3 每次发布跑一次；笔记本的分析单元读取 `lm-rlsys-logs`。若节点不可用，已提交日志加仿真器就是本节，T1 单元现场运行。
- 蓝图细节：ch08 §8.6（D1 计时模型及其 T0 仿真核对、D2 关于带截断偏差的过时推演、`Timeline`、`rl_step_model`、0.6B 与 4B 的每 GPU 内存表）。
**来源：**
- 论文：[HybridFlow](https://arxiv.org/abs/2409.19256)（verl 设计：混合引擎，训练与生成之间重新分片（sharding））；[AReaL](https://arxiv.org/abs/2505.24298)（带陈旧度界与解耦目标的异步训练）；[Asynchronous RLHF](https://arxiv.org/abs/2410.18252)（一次 RLHF 运行能走多远的异策略）；[Stable Asynchrony: Variance-Controlled Off-Policy RL for LLMs](https://arxiv.org/abs/2602.17616)（按有效样本量缩放的学习率，闭式基线）；[OpenRLHF](https://arxiv.org/abs/2405.11143)（共置对照分离放置）。
- 代码与文档：[verl documentation](https://verl.readthedocs.io/en/latest/)（混合引擎开与关）；[AReaL repository](https://github.com/inclusionAI/AReaL)（带版本的推演；仓库现位于 areal-project 组织下）；[vLLM RLHF guide](https://docs.vllm.ai/en/latest/training/rlhf.html)（从引擎一侧看权重更新与休眠模式）；[OpenRLHF repository](https://github.com/OpenRLHF/OpenRLHF)（另一种工作者布局）。
- 课程、教程与博客：[ICML 2026 poster, Stable Asynchrony](https://icml.cc/virtual/2026/poster/62012)（低滞后与高滞后下裁剪与掩码的比较）；[DeepSeek-V4.1-Flash report, §5.2](https://arxiv.org/html/2609.19969v1)（作为案例研究的前沿异步后训练（post-training）流水线）；[Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)（异策略校正讲义）。
-->
