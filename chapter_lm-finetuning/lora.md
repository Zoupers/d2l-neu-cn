# 低秩适配（Low-Rank Adaptation）
:label:`sec_lm_lora`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“7.4 Low-Rank Adaptation · T1”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md section 7.4；docs/llm/blueprints/ch07_finetuning.md section 7.5。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 秩为 $r$ 的更新以可训练状态的一小部分捕获微调（fine-tuning）的大部分，而它的缩放、目标与学习率（learning rate）决定捕获多少。
**开篇：** 读者从 7.1 取出一个权重（weight）增量并看它的奇异值：它们在几十个方向之内就掉下去，因此更新可以是两个薄因子（`subsec_mdl-low-rank-updates`）。一个单元把一个投影包进 $B = 0$ 的 LoRA 层（layer），表明输出不变，训练一百步，再把因子精确合并回去。悬而未决的问题是：即便冻结权重也放不下时该怎么办，7.5 来回答。
**要教的内容：**
- 从零写的 `d2l.LoRALinear`：$A$ 均匀初始化，$B$ 为零（因此模型（model）起步不变），bf16 基座上的 fp32 适配器（adapter），前向 `base(x) + scaling * (x A^T) B^T`，`merge`、`unmerge`、面向量化基座的 `merged_weight`，一个关闭每个适配器的上下文管理器（第 8 章的参考策略，不额外占内存），以及带元数据的状态字典格式。
- 目标与秩：在匹配参数下，仅注意力（attention）对照注意力加 MLP；每层参数计数 $r(m + n)$（重述），Qwen3-0.6B 全部线性层上秩 16 为 10.09M（1.7%）。
- 缩放与学习率：$\alpha / r$ 作为默认（PEFT 的），$\alpha / \sqrt r$ 作为秩稳定选项，为何最好的 LoRA 学习率大约是全量微调（full fine-tuning）的十倍，以及 $A$ 到 $B$ 的学习率比。
- 合并进 bf16：小于基座权重半个 ulp 的增量会丢失，因此在 fp32 里合并再一次性转换，或未合并地服务。
- 一张按各自改动什么排列的近亲表：PiSSA（从顶部奇异方向初始化）、DoRA（幅度与方向参数化）、VeRA（共享随机因子加训练的缩放向量）、瓶颈适配器、前缀与提示微调（参数从何处进入）、IA³（逐通道缩放）、GaLore（优化器（optimizer）状态投影到低秩，全部权重可训练）；一道 DoRA 练习及其梯度（gradient）恒等式。
**推导：** $B = 0$ 时一步之下的缩放。SGD 下输出变化为 $\|\Delta y\| = \eta \gamma^2 r \sigma^2 |\langle x, x' \rangle| \|g\|$，因此秩无关需要 $\gamma \propto 1 / \sqrt r$；Adam 下第一步给出 $\Delta B = -\eta\,\textrm{sign}(\cdot)$ 且 $\|\Delta y\| \approx \eta \gamma r c \sqrt{d_{\textrm{out}}}$，因此 $\gamma \propto 1 / r$。最小情形：$d_{\textrm{in}} = 1024$、$d_{\textrm{out}} = 512$，秩 1 到 256，此时秩 256 与秩 1 的输出变化比在 $\gamma = 1$ 时约 200，在 SGD 加 $\alpha / \sqrt r$ 下约 0.8，在 Adam 加 $\alpha / \sqrt r$ 下约 17。LoRA+ 比：两步 SGD 给出 $\|c_A\| / \|c_B\| \approx \eta_A \eta_B \gamma^2 \|g\|^2 \|x\|^2$，因此平衡两个因子希望 $\eta_B / \eta_A$ 随宽度增长；实践建议是固定比值，最高约 16。笔记本在 NumPy 里核对两个闭式。
**笔记本：**
1. 问题：在哪个秩与哪些目标下，LoRA 在噪声之内匹配 7.1，以及在固定学习率下缩放规则是否要紧？
2. 模型与数据：Qwen3-0.6B-Base 在 `lm-sft-mix-v0` 的 150 万词元切片上，行长 1,024，每步 8 行（约 180 步），3% 预热，线性衰减，fp32 适配器，bf16 基座，$\alpha = 32$，随机种子 {0, 1, 2}。现场 T1 切片：秩 {4, 64} 乘目标 {注意力，全部}，在 $\alpha / r$ 下三个学习率，全量微调两个学习率，秩 16 下学习率比 {1, 16}，以及固定学习率切片（全部线性层，秩 {1, 8, 64}，两种缩放，取秩 4 的最优）；完整网格（秩 {1, 4, 16, 64} 乘三组目标乘两种缩放乘六个学习率）提交为 `lm-ch07-lora-sweeps`。
3. 核对：$B = 0$ 时输出与基座逐位相等；在 $4 \times 3$ 例子上梯度公式对照自动微分到 `1e-6`；fp32 合并对照未合并在 $\|y\|_\infty$ 的 `1e-5` 之内，unmerge 在 4 个 ulp 之内，并与保留的原件逐位精确；PEFT 的 `LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', use_rslora=...)` 在三个提示上 fp32 logit 相对误差在 `1e-5` 之内；本书自己的检查点（checkpoint）（`d2l.load_qwen3`）配同一适配器，在 bf16 容差内一致，argmax 一致率高于 99.9%；状态字典往返；`lora_disabled` 精确复现基座 logit。
4. 能经受噪声的主张：注意力加 MLP、秩 8 落在 7.1 的区间之内；仅注意力在匹配参数下表现不足；在 $\alpha / r$ 下最好学习率跨秩变化不到两倍，前 50 步几乎重合；在固定学习率下，$\alpha / r$ 随秩增大不再改进，而 $\alpha / \sqrt r$ 在一段范围内继续改进，或在秩 64 发散，以运行为准；差异只在超过跨种子标准差两倍时才算数，笔记本对照每个来源的主张打印“一致”或“不一致”。
5. 复用：`d2l.sft_train`、`d2l.render_chat`、`d2l.ft_memory`（增加 `lora_r`、`lora_targets`）、`d2l.load_qwen3`。本书检查点上一个 150 步、秩 8 的适配器提交为 `lm-lora-r1-demo`，供 13.9（服务多个适配器）使用。
**图：** `fig_lm_lora_merge`（适配器旁是冻结权重与合并后的矩阵）；`fig_lm_lora_targets`（图：每组目标的最佳验证损失对照可训练参数，带全量微调）；`fig_lm_lora_fixedlr`（图：固定学习率下两种缩放的验证损失对照秩，带秩 4 的三种子带）。
**重述 / 前向：** `subsec_mdl-low-rank-updates`（秩为 $k$ 的校正 $BA$ 有 $k(m + n)$ 个参数；秩为 $k$ 的更新所能表示之物的 Eckart–Young 界）；`subsec_adamw-memory`（优化器状态只在可训练参数上支付）。前向：无。
**练习：** 7 到 9。推导：一步方差论证与 LoRA+ 比；DoRA 的梯度恒等式（方向更新与方向正交，以及 `detach_norm` 丢掉什么）；PiSSA 相对随机初始化的捕获比。测量：DoRA 层对照 PEFT 的 `use_dora=True`（记录范数轴与 detach 约定是否一致）；bf16 合并后仍存活的增量比例。开放：匹配质量下 GaLore 的优化器状态内存对照 LoRA 的。
**作者笔记：**
- $\alpha$ 是与优化器相互作用的乘数；在固定 $\alpha / r$ 下改 $r$ 会静默改变缩放；绝不要在一个学习率下比较秩（最小值会移动）；可训练比例不是内存（适配器状态是 fp32，激活不变）；暂退法（dropout）大于零时，合并与未合并路径只在 `eval()` 下一致；目标名在 Hugging Face 模型（`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`）与本书（`W_q`、`W_k`、`W_v`、`W_o`、`W_g`、`W_1`、`W_2`）之间不同，`d2l.LORA_TARGETS` 是映射它们的唯一地方。
- 默认是 `rslora=False`（$\alpha / r$，PEFT 的），网格两者都报告（2026-10-29 决定）；任何建议都来自测量，固定学习率下 $\alpha / \sqrt r$ 在秩 64 的发散作为发现报告。
- 变体表（`tab_lm_peft_taxonomy`：改动的轴、每层可训练参数、可否合并）取代蓝图 §7.5 的头条；DoRA 是那一道练习；PiSSA 经由 `chapter_mdl-linear-algebra/further-reading.md` 引用，那里该想法已经出现；VeRA、适配器、前缀与提示微调、IA³ 与 GaLore 是表行，引用在来源里，正文各不超过一句。
- 参考实现：PEFT（`get_peft_model`、`merge_and_unload`、`use_rslora`、`use_dora`、`init_lora_weights='pissa_niter_4'`）；TRL 的 `SFTTrainer(peft_config=...)`。PEFT 的 LoRA+ 优化器名称待对照钉住的版本确认。
- T1 内存：至多 12 GiB；bf16 基座加 fp32 适配器要付转换代价，替代方案（bf16 适配器加 fp32 主权重）不推荐。
- 不要重教：参数计数与 Eckart–Young 界（`subsec_mdl-low-rank-updates`、`subsec_mdl-eckart-young`）、优化器状态账本（`subsec_adamw-memory`）。此处新的：这一层、合并与取消合并、缩放、目标、学习率比、近亲表。
- 蓝图：ch07 §7.4（`LoRALinear` 契约及其别名 `A`、`B`、`scale`、`enabled`；D1 到 D3；网格与固定学习率切片）以及 §7.5（带每层计数的分类表、`pissa_init`、`DoRALinear`，匹配内存协议现为练习）。
**来源：**
- 论文：[LoRA](https://arxiv.org/abs/2106.09685)（低秩更新及其合并）；[A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732)（$\alpha / \sqrt r$ 论证）；[LoRA+](https://arxiv.org/abs/2402.12354)（学习率比）；[DoRA](https://arxiv.org/abs/2402.09353)（幅度与方向）；[PiSSA](https://arxiv.org/abs/2404.02948)（主方向初始化）；[VeRA](https://arxiv.org/abs/2310.11454)；[Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)（瓶颈适配器）；[Prefix-Tuning](https://arxiv.org/abs/2101.00190)；[The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691)；[Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638)（IA³）；[GaLore](https://arxiv.org/abs/2403.03507)；[LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)。
- 代码与文档：[PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)（配置与支持的变体，预言机）；[PEFT documentation](https://huggingface.co/docs/peft/index)。
- 课程、教程与博客：[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)（扫描设计与十倍学习率主张）；[Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)（秩与 alpha 实验，带种子告诫）。
-->
