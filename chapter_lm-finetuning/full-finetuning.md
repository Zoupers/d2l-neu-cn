# 全量微调（Full Fine-Tuning）
:label:`sec_lm_full_finetuning`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“7.1 Full Fine-Tuning · T2”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md section 7.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 解冻模型（model）的更多部分能买到任务准确率（accuracy），代价是内存与遗忘，而这两项代价都可以在运行之前由一份账本预言。
**开篇：** 读者在基础部分冻结过骨干（backbone）并训练过一个头（`subsec_freezing`）。Qwen3-1.7B 有 28 个块，一个单元表明：为 77 路意图分类器解冻全部块，在每参数 16 字节下要 27.5 GB 静态内存，而只解冻顶部四块只花一小部分，却几乎达到同样的准确率。悬而未决的问题是：是否每个权重（weight）都必须动，7.4 来回答。
**要教的内容：**
- 解冻深度与逐层学习率（learning rate）（$L$ 层中的第 $i$ 块取 $\eta \cdot \gamma^{L-1-i}$；归一化与偏置（bias）不衰减）；为何冻结嵌入（embedding）也会冻结绑定头。
- 最后一个非填充词元（token）上的任务头（task head），对照由约束选择打分的生成式答案（`d2l.score_choices`），并以输出有效率作为生成臂的额外代价，以及各自何时胜出（小标注集对照大标注集）。
- 作为函数的内存账本：权重、梯度（gradient）、主副本、优化器（optimizer）状态、激活与 logit 项，按精度方案（fp32 每参数 16 字节；bf16 加 fp32 主权重为 16，或带 fp32 梯度累加器为 20；纯 bf16 为 8；8 位优化器状态约 10）；为何 1.7B 能放进一张 40 GB 卡而 8B 不能；bf16 吸收陷阱（小于权重半个 ulp 的更新会丢失，因此纯 bf16 在学习率 1e-5 时会冻结幅度大约超过 2.6e-3 的权重）。
- 在第 1 章套件上测得的遗忘，作为带配对区间的保持差值，以及作为标准补救的回放（replay）（在 7.7 测量）。
**推导：** 静态内存 $M = P(b_w + b_g + b_m + s\,b_s)$，对应权重、梯度、主权重与优化器状态的字节，以及吸收阈值：bf16 权重仅当 $|\Delta| \ge \tfrac12 \textrm{ulp}(w)$ 时才改变，其中 $\textrm{ulp}(w) = 2^{\lfloor \log_2 |w| \rfloor - 7}$，因此在 Adam 量级的更新 $|\Delta| \approx \eta$ 下，权重须满足 $|w| < 256\eta$（充分）或 $512\eta$（必要）。最小情形：$\eta = 10^{-5}$ 给出 2.6e-3 与 5.1e-3。笔记本对照 `max_memory_allocated` 在 3% 之内核对账本的静态项，并把一个真实投影权重的改变比例核对到预言的一个百分点之内，随机舍入的均值与 $\Delta$ 相符。
**笔记本：**
1. 问题：任务准确率、保持与峰值内存如何随解冻深度移动，以及在每个数据规模上头或生成式答案谁胜出？
2. 模型与数据：Qwen3-1.7B-Base 在 77 意图银行分类集上（10,003 条训练消息，其中 1,003 条划出作验证，3,080 条测试；CC-BY-4.0，打印引用），序列 128，微批量 32，三轮（epoch），余弦调度加 3% 预热，fp32 主权重，学习率来自验证集上对 $\{5, 10, 20, 50\} \cdot 10^{-6}$ 的扫描；臂 {全部，顶部 14，顶部 4，仅头} 乘 {头，生成式}，在 $n \in \{64, 256, 1024, 9000\}$，头的学习率是骨干的十倍；三个随机种子。T1：Qwen3-0.6B-Base，两个种子，在 $n = 1024$ 上一轮，臂 {全部，顶部 4}。
3. 核对：账本的参数计数等于 `sum(numel)`，绑定权重只计一次；`d2l.chunked_lm_loss` 在三种分块大小上与 `F.cross_entropy(reduction='sum')` 相对误差到 `1e-6`；末词元池化在左填充与右填充批量上等于手工索引；`freeze_until` 恰好留下预期名称可训练，优化器不为冻结参数持有状态；Transformers `Trainer` 在累积归一化、主副本与默认权重衰减（weight decay）对齐之后，复现从零循环的第 0 步损失，相对误差在 `1e-3` 之内，第 20 步权重在 bf16 容差之内。
4. 能经受噪声的主张：全解冻臂相对顶部 4 臂在任务上增益、在套件上损失，配对区间覆盖 3,080 个测试项与三个种子；内存与遗忘随冻结深度单调下降；仅头臂表现不足；在 $n = 64$ 时生成臂领先，在 $n \ge 1024$ 时两者相遇（只报方向，区间含零时打印“噪声之内”）。
5. 复用：`d2l.EvalSuite`、`d2l.paired_bootstrap`、`d2l.score_choices`、`d2l.chunked_lm_loss`；8 位 AdamW 臂经由 `bitsandbytes.optim.AdamW8bit`。
**图：** `fig_lm_ft_depth`（图：任务准确率、保持下降与峰值内存对照可训练比例）；`fig_lm_ft_ledger`（按精度方案的堆叠柱账本，叠上测得值）；`fig_lm_bf16_absorb`（图：权重改变比例对照学习率，带随机舍入曲线）。
**重述 / 前向：** `subsec_freezing`（`requires_grad=False` 把一个参数从优化器中拿掉，并把它的梯度从内存中拿掉）；`subsec_adamw-memory`（AdamW 每参数持有两个矩，fp32 下 8 字节）；`sec_memory_precision`（每参数 16 字节的账本，此处加上 logit 项）。前向：无。
**练习：** 6 到 8。推导：8B 在八块 GPU 上 ZeRO-3 下的账本；给定学习率的吸收阈值以及随机舍入的修复。测量：验证划分上学习率对照轮数；词表 151,936 时未分块对照分块损失（4,096 词元时 logit 为 6.2 GB）。开放：恢复套件所需的回放比例，作为通向 7.7 的桥。
**作者笔记：**
- 本节不是 `sec_fine_tuning` 引用的目标：那一节住在图像模型部分，并保留。
- 陷阱：处处 bf16 会丢掉小更新（账本说明为何 fp32 主权重花 8 字节却买到正确性）；单看可训练比例会误导，优化器状态与 logit 项才决定；末词元池化必须用注意力掩码（mask），绝不能索引 $-1$；Transformers `Trainer` 默认对归一化与偏置施加权重衰减 0.01；在测试划分上选学习率会抬高结果（在验证上选，在测试上报）。
- 参考实现与容差：Transformers `Trainer`，`bf16=True`、`optim='adamw_torch_fused'` 与梯度检查点（gradient checkpointing），20 步；第 0 步损失相对误差在 `1e-3` 之内，第 20 步权重在 bf16 容差之内；漂移的三个来源列在一张表里。
- T2 内存：1.7B 全量微调是 27.5 GB 静态；头条在序列 128、微批量 32 与检查点下能放下；未分块单元使用纯 bf16 方案或 0.6B 模型；若槽位被共享，8 位 AdamW 臂（约每参数 10 字节，17.2 GB）是回退。
- 不要重教：冻结（`subsec_freezing`）、内存账本（`sec_memory_precision`）、AdamW（`sec_adamw`）、调度（`sec_scheduler`）。此处新的：逐层学习率、带 logit 项的账本函数、吸收、头对照生成式、测得的遗忘。
- 蓝图：ch07 §7.1（臂、为后续各节预留 `shard` 与 `quant` 参数的 `ft_memory` 签名、D1 到 D3、关于何时微调、提示或检索的 `tab_lm_ft_decision`）。
**来源：**
- 论文：[Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146)（逐步解冻与判别学习率）；[LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)（对照全量微调测得的遗忘，7.4 的框架）。
- 代码与文档：[torchtune](https://github.com/pytorch/torchtune)（全量微调配方，冻结参考）；[TRL documentation](https://huggingface.co/docs/trl/index)（预言机对其默认值做对齐的那个训练器）。
- 课程、教程与博客：[Hugging Face LLM course, task chapter](https://huggingface.co/learn/llm-course/en/chapter7/1)（任务表述：头对照文本到文本）；[Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1)。
-->
