# 合并与保持能力（Merging and Retaining Capabilities）
:label:`sec_lm_merging`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“7.7 Merging and Retaining Capabilities · T1”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md section 7.9。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 同一基座的适配器（adapter）与检查点（checkpoint）可以相加，若处理好符号不一致的条目，这个和能保住两项任务。
**开篇：** 把两个任务适配器的增量相加，有时得到一个两项任务都会做的模型（model）；一个单元用普通加法合并 Qwen3-0.6B 的一个数学适配器与一个 SQL 适配器，表明一项任务保住、另一项丢掉一半，旁边打印两个增量的符号不一致率。收尾问题是：一条新事实究竟该放进权重（weight），还是放进一段检索到的段落。
**要教的内容：**
- 任务向量 $\tau = \theta_{\textrm{ft}} - \theta_0$ 与任务算术 $\theta_0 + \sum_t \lambda_t \tau_t$，可加性作为线性化残差来测量；为何不同谱系或分词器（tokenizer）不能合并（插值上的损失（loss）屏障，在小模型上演示）。
- TIES（按幅度裁到顶部比例，为每个条目选出一个符号，对一致条目取平均）与 DARE（以比例 $p$ 随机丢弃并按 $1 / (1 - p)$ 重缩放），各自作为一处改动；SLERP 作为保范数的插值，对同一基座的微调（fine-tuning）退化为平均。
- 检查点汤（一项任务的种子、参考模型的分支检查点），以及朝基座的权重插值作为保持旋钮。
- 组合适配器：拼接因子是精确的（秩 $\sum r_i$），分别平均 $A$ 与 $B$ 则不是。
- 在套件上测得的遗忘与回放（replay）；微调对照检索以获得新事实，作为练习的开放问题。
**推导：** DARE 的无偏性：带保留概率 $1 - p$ 的伯努利掩码（mask）$m$ 时，$\tilde\tau = m\tau / (1 - p)$ 满足 $\mathbb{E}\,\tilde\tau = \tau$ 与 $\textrm{Var}\,\tilde\tau = \tau^2 p / (1 - p)$，因此一层的输出保持其均值 $\sum_i x_i \tau_i$，方差为 $(p / (1 - p)) \sum_i x_i^2 \tau_i^2$。最小情形：$p = 0.9$ 把存活条目乘以 10，方差乘以 9。笔记本在 $10^4$ 个掩码上把均值与方差核对到 2% 之内，并核对 TIES 的能量事实（高斯条目的顶部 20% 携带约 65% 的能量）。
**笔记本：**
1. 问题：哪种合并保住两项任务与套件，干扰能预言多少？
2. 模型与数据：Qwen3-0.6B-Base 上两个 LoRA 适配器（秩 16，全部线性层，$\alpha = 32$），一个在 GSM8K 训练题上（两轮（epoch）），一个在带模式的文本到 SQL 集上（一轮），离线训练并缓存在 `lm-ch07-merge-adapters`，带三个 GSM8K 种子；变体：基座、每个适配器、两套数据上的联合训练、权重平均汤、$\lambda \in \{0.3, 0.5, 0.7, 1.0\}$ 的任务算术、TIES（密度 0.2）、带任务算术与带 TIES 的 DARE（$p = 0.9$，三个掩码种子）、权重的与任务向量的 SLERP、拼接与因子平均的适配器；`lm-sft-mix-v0` 的 0、10 与 30% 回放臂；朝基座的五个插值点。
3. 核对：任务向量加 $\lambda = 1$ 的任务算术精确恢复微调权重；两个手工构造向量上的 TIES 复现一张六条目的手算表；`slerp` 在 $t \in \{0, 1\}$、对跖与共线情形；拼接精确到 `1e-6`；PEFT 的 `add_weighted_adapter` 在 `combination_type` 属于 {`cat`, `ties`} 时于 fp32 下一致到 `1e-5`；键与形状不匹配（参考模型对照 Qwen3）会抛出。
4. 能经受噪声的主张：$\lambda$ 在 0.5 与 1 之间的任务算术保住每项增益的大部分，套件损失小于任一单独适配器；TIES 以及带 TIES 的 DARE 在普通加法丢掉一项任务处保住两项，仅当 200 项上的配对区间排除零且超过种子散布时才这么说（笔记本打印区间半宽，若干个百分点）；权重的 SLERP 等于平均；10 到 30% 的回放以很小的任务代价减少遗忘。在自身任务上差于两个单独适配器的合并，如实报告。
5. 复用：`d2l.lora_state_dict`、`d2l.merge_lora`（7.4）、`d2l.score_choices`、`d2l.EvalSuite`（ARC-Challenge 与 MMLU-Pro 各 500 的子集）、`d2l.paired_bootstrap`；谱系演示用 `d2l.load_reference_model`；练习用 `d2l.book_corpus`、`d2l.book_qa`、`d2l.BookRetriever`、`d2l.rag_judge`。
**图：** `fig_lm_merge_additivity`（两个任务向量作为稀疏柱，带其符号冲突以及裁剪、选出后的结果）；`fig_lm_merge_pareto`（图：每个变体的任务 A 准确率（accuracy）对照任务 B 准确率，标记大小为套件得分，画出插值曲线）；`fig_lm_merge_ancestry`（图：相同与不同谱系下沿插值的损失）。
**重述 / 前向：** 7.4 的精确合并（适配器在 fp32 里折进权重并一次性转换）；2.5 的检索路线（检索段落里的事实不需要改权重）；`subsec_scheduler-branching`（参考模型的分支检查点是汤的天然成员）。前向：无。
**练习：** 5 到 7。推导：DARE 对方差对 $p$ 的依赖；线性化残差的交叉曲率项；SLERP 围绕平均的展开。测量：参考模型分支检查点的汤（`lm-r2-s{4500,4800,5100}`）在套件上；符号冲突率对照裁剪密度。开放：微调对照检索获得新事实，在本书问答集的 100 道开发题上四种条件（基座、检索、在本书块上的 LoRA、两者），由 `d2l.rag_judge` 用本部分的 Qwen3.8-27B 评判模型以及一份 20 项人工评分细则来评判。
**作者笔记：**
- 只在同一谱系与分词器内合并（`task_vector` 拒绝不匹配并点名）；绝不要分别平均 LoRA 因子（合并乘积或拼接）；习惯上取 $\lambda = 1 / k$ 对任务算术是错的（它是相加）；在验证项上调合并超参数，从不在报告集上；对同一基座的微调，SLERP 并不比平均更好（它们之间的夹角很小）；在 fp32 里合并（bf16 会丢掉小增量）；在套件上测遗忘，而不只在训练任务格式上；用留出问题评判知识注入，从不看训练损失。
- 参考实现：PEFT `add_weighted_adapter`（`cat`、`ties`、`dare_ties`、`svd`）与 `merge_and_unload`；mergekit YAML（`task_arithmetic`、`ties`、`dare_ties`、`slerp`）在 CPU 上对 0.6B 运行作为第二预言机（它按张量裁剪并按质量选出，因此一致只到这两条约定；若它需要自己的环境，从零合并独立成立）。合并进量化基座是有损的（7.5）；先在 bf16 里合并。
- 微调对照检索的比较是练习，不是笔记本的实验；四种条件协议、配对自助法与评分细则已在上面规定，以便练习可评分。评判模型是 Qwen3.8-27B：2.5 在 FP8 且开启思考下验证过它，本部分的 INT4 构建在练习依赖它之前对照 2.5 的标签（`lm-rag-judge-labels-v1`）核对。
- 噪声：200 项评估只能分辨若干个百分点的差异；已提交的 T2 评估缓存是更细主张的回退。若数学与 SQL 适配器干扰太小，使 TIES 与 DARE 显示不出增益，就如实说明并保留干扰诊断；第二项数学风格任务是练习的替代。SQL 划分在训练与测试之间共享模式；告诫会打印出来。
- 不要重教：LoRA 合并（7.4）、检索（2.5）、调度与分支（`sec_scheduler`）。此处新的：任务向量及其算术、TIES、DARE、SLERP、汤、组合、测得的回放。
- 蓝图：ch07 §7.9（fp32 状态字典上的导出、D1 到 D4、变体清单、`tab_lm_merge_interference`、`tab_lm_merge_qa`、`tab_lm_merge_choose`）。
**来源：**
- 论文：[Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089)（任务向量）；[TIES-Merging](https://arxiv.org/abs/2306.01708)（裁剪、选出、合并）；[Language Models are Super Mario: DARE](https://arxiv.org/abs/2311.03099)（丢弃与重缩放）；[Model Soups](https://arxiv.org/abs/2203.05482)（一次运行的检查点平均）；[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)（练习里权重对照上下文的比较）。
- 代码与文档：[PEFT documentation](https://huggingface.co/docs/peft/index)（适配器合并与组合，预言机）；[Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)（回放数据来源点名一次）。
- 课程、教程与博客：[Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1)（适配器工作流）；[Hugging Face LLM course](https://huggingface.co/learn/llm-course/en/chapter1/1)（适配的背景）。
-->
