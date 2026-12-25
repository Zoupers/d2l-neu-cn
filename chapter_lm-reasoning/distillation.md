# 知识蒸馏（Knowledge Distillation）
:label:`sec_lm_distillation`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“9.1 Knowledge Distillation · T1”）。
蓝图：docs/llm/blueprints/ch09_reasoning.md section 9.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 学生可以从教师对下一词元（token）的整个分布中学习，而不只从教师的样本中学习，二者之间的选择就是学生看见什么、以及存放它要花多少的选择。
**开篇：** 读者在第 7 章用 1.7B 模型（model）的答案微调（fine-tuning）了一个 0.6B 模型，得到一份更弱的副本。在教师答案上训练的学生每个位置只看见一个词元；教师在该位置的分布为 151,936 个条目中的每一个都持有一个概率，包括它几乎选中的那些替代。具体例子是一道 GSM8K 解答的一个位置，教师的前五个词元及其概率挨着那一个被采样的词元。悬而未决的问题：样本从未展示什么，为保存它每词元花 300 KB 是否值得？
**要教的内容：**
- 定义一种蒸馏（distillation）方法的三项决定（`tab_lm_kd_design`）：谁生成前缀（教师、人工数据或学生）、每个位置用什么标注（一个硬词元、完整分布、一个 top-k 切片）、以及最小化哪一种散度。序列级蒸馏（在教师样本上做 SFT）与词元级（token-level）蒸馏（在教师自己的前缀上匹配教师分布）是两个做完的代表。
- 散度表：前向 KL（覆盖质量；单样本估计量是在教师样本上做 SFT；词元级全词表匹配是其 Rao–Blackwell 化形式；kappa 等于 1 时 logit 梯度（gradient）为 q 减 p）、反向 KL（寻找模式；需要学生样本；得分函数梯度）、带混合 alpha 的广义 Jensen–Shannon（插值）。每一行说明它用在何处（SFT、GKD、MiniLLM、9.2 的同策略蒸馏（on-policy distillation））；没有一项被重新推导。
- 作为存储的 top-k 教师 logit：把尾部桶粗化成 k 加 1 个格子，是完整散度的下界，对 k 单调；重新归一化的 top-k 不是粗化，可能高估或低估；每个位置 m 个采样词元给出方差为 1 除以 m 的无偏替代。存储算术：151,936 乘 2 字节，bf16 下每词元 303,872 字节（每百万词元约 304 GB）；top-32 缓存每词元 194 字节（32 个 int32 加 32 个 fp16 加一个 fp16 尾部），比值约 1,566。
- 每个后续比较都使用的计算账本：每个生成或打分词元 2 N_ne，每个训练词元 6 N_ne，做完的实例是：在 1.7B 模型上给 1,000 个教师词元打分花费 2 乘 1.4e9 乘 1e3，约 2.8e12 浮点运算次数（FLOPs），在同样词元上训练 0.6B 学生花费 6 乘 0.44e9 乘 1e3，约 2.64e12。
- 各用一句：API 背后的教师只返回文本，因此那里序列级蒸馏是唯一选项；分词器（tokenizer）不匹配禁止 logit 匹配，练习用与词表无关的排序概率损失（loss）接手。
**推导：** 序列散度的链式法则：D_KL(P||Q) 等于教师前缀下各位置期望逐位置 KL 之和，反向版本在学生前缀下（`eq_lm_kd_chain`），以及 top-k 截断的偏差。最小情形：两符号词表、长度 2 的序列，教师 P(AA) 0.7 与 P(BB) 0.3，以及带逐位置参数 a 的因子化学生。前向最优是 a 等于 0.7，它把质量 2 乘 0.7 乘 0.3，即 0.42，放到教师从不发出的 AB 与 BA 上；反向 KL 只在 a 属于 {0, 1} 时有限，a 等于 1 时为 0.357 奈特（nat），a 等于 0 时为 1.204 奈特，即 `sec_mdl-fwd-vs-rev-kl` 的那两个数。练习的 top-k 偏差情形：P (0.5, 0.3, 0.2)，Q (0.3, 0.5, 0.2)，k 等于 2，重新归一化损失为 0.25 ln(5/3)，0.128 奈特，对照完整 KL 0.2 ln(5/3)，0.102 奈特。
**笔记本：**
1. 问题：在匹配的学生词元下，在教师分布上训练是否胜过在教师样本上训练，分布必须存放多少？
2. 模型与数据：学生 Qwen3-0.6B-Base，全部线性层上秩 64 的 LoRA；教师非思考模式的 Qwen3-1.7B（温度 0.7，top-p 0.8，top-k 20），只在构建 top-32 缓存的打分单元与评估单元加载，从不在训练单元加载。2,000 道 GSM8K 训练提示加 1,000 道 `chain` 提示；同一份样本文件上两轮（epoch），使各臂词元相同；序列长度 512；预热后恒定学习率（learning rate）的 AdamW，在 SFT 金标准臂上从 {5e-5, 1e-4, 2e-4} 按验证损失选一次并复用。
3. 臂：人工解答上的 SFT、教师样本上的 SFT（序列级）、top-32 logit 上的前向 KL、top-32 上的反向 KL、top-32 上 alpha 0.5 的 JSD；全词表前向 KL 只在 T2 主机上（`full_ft=True`）。
4. 核对：`d2l.kd_loss` 等于 `F.kl_div(..., log_target=True)` 到 1e-6；kappa 为 1 时前向 KL 梯度等于 q 减 p 到 1e-6；alpha 为 1e-3 的 JSD 除以 alpha 与前向 KL 相差在 1% 之内，alpha 为 1 减 1e-3 时与反向 KL 相差在 1% 之内；玩具方向单元复现 0.42、0.3567 与 1.2040，分别在 1e-3 与 1e-4 之内；1,000 词的类 Zipf 词表上的 top-k 偏差单元表明尾部桶 KL 对 k 非减，且至多等于完整 KL 到 1e-9，平均后的采样梯度落在完整梯度的 3 个蒙特卡洛标准误之内。
5. 能经受噪声的主张：三个随机种子下，若配对区间排除零且种子范围不重叠，分布臂在匹配词元下胜过样本臂；教师前缀上各散度之间的排名报告为“未分辨”，除非同一检验通过。带区间的准确率（accuracy）：GSM8K 测试（贪心，1,319，标为公开）、`test_unseen_templates` 与 `test_harder`（各 500）、教师强制的留出损失、学生样本反向 KL 估计、pass@8，以及账本。
6. 复用部件：带自定义 `loss_fn` 的 `d2l.sft_train`、`d2l.sft_collate`、`d2l.render_chat`、`d2l.LoRALinear`、`d2l.pass_at_k`、`d2l.paired_bootstrap`、`d2l.load_hf`。
7. T1 是完整配置（缓存教师、LoRA 学生）；T2 主机加上全词表臂。
**图：** `fig_lm_kd_modes`（玩具四序列密度，带前向与反向拟合，以及 top-32 臂的答案直方图旁是 pass@8）；`fig_lm_kd_topk`（捕获的完整前向 KL 比例对照 k 属于 {1, ..., 128}，尾部桶对照重新归一化，第二轴为存储）（图）；`fig_lm_kd_cost`（每臂准确率对照全包 FLOPs）（图）；`fig_lm_kd_tokenizer`（图，来自测量练习：出现在 Qwen3.5 词表中的 Qwen3 词表字符串比例）。表 `tab_lm_kd_design`、`tab_lm_kd_cost`、`tab_lm_kd_results`。
**重述 / 前向：** `subsec_mdl-distillation`（带温度的软目标以及 kappa 平方梯度因子，用一段重述，温度改名为 kappa）；`sec_mdl-fwd-vs-rev-kl`（0.357 与 1.204 奈特这两个数是交叉核对，不是推导）；`eq_seq_factorization` 与 `tab_rl_notation`（所有者 `sec_mdp`）用于回答得分（score）与策略（policy）记号；`sec_scaling-laws`（每词元 2N 与 6N 浮点运算次数）。前向：无。
**练习：** 7。推导：三词元情形上的 top-k 偏差，以及在已提交缓存上使尾部桶差距保持在 1% 以下的最小 k；kappa 平方因子对梯度范数的影响。测量：固定词元下教师采样的温度扫描对照学生准确率；出现在 Qwen3.5 词表中的 Qwen3 词表字符串比例（`fig_lm_kd_tokenizer`）。核对：`F.kl_div` 的参数顺序。开放：用 `d2l.uld_loss` 从 Qwen3.5-2B 教师做跨分词器蒸馏。
**作者笔记：**
- 会静默破坏本节的陷阱：`F.kl_div` 的参数顺序在作者期望前向时给出反向 KL；填充的嵌入（embedding）行与未使用的特殊词元（special token）会泄漏质量，除非在 softmax 之前把 logit 掩到分词器长度；温度加在教师上却没加在学生上；在相等步数而不是相等词元下比较各臂，或忽略教师的生成代价；把重新归一化的 top-k 当作无偏截断；贪心教师输出多样性低，因此采样温度决定学生看见 P 的多少。
- 模板不匹配是第一件要测的事：Qwen3 的非思考模板插入空的 `<think></think>`；`d2l_chatml_v1` 不插入。把教师样本存为文本，并用 `d2l.render_chat` 重新渲染双方；一个单元断言教师与学生渲染的前 20 个词元一致。
- 参考实现与容差：`d2l.kd_loss` 对照 `F.kl_div` 到 1e-6（fp32，按词表以 `chunk=4096` 分块）；TRL 的 `GKDTrainer` 损失函数（`generalized_jsd_loss`，名称在钉住版本中核实）作为生产预言机，用一个单元；若 API 漂移，比较一步运行的最终损失并标“在钉住版本中核实”。
- 不要重教：kappa 平方推导（`subsec_mdl-distillation`）、KL 方向数字（`sec_mdl-fwd-vs-rev-kl`）；散度是一张用途表，不是推导。
- 库新增：`d2l.nonembedding_params(config) -> int`（对 Qwen3 阶梯的 0.44B、1.4B、3.6B、6.95B 在 3% 之内）、`d2l.ComputeLedger`（`.add_generate`、`.add_score`、`.add_train`、`.flops()`、`.tokens(kind)`、`.table()`、`.to_jsonl`）、`d2l.make_problems`、`d2l.kd_loss(student_logits, teacher_logits, mask, kind='fkl', alpha=0.5, kappa=1.0, chunk=4096)`、`d2l.topk_compress(logits, k=32) -> (idx, logp, tail)`、`d2l.kd_topk_loss(student_logits, idx, logp, tail, mask, mode='tail_bucket')`、`d2l.uld_loss`。`make_problems` 故意与 8.4 的 `d2l.ArithmeticTasks`（扁平来源）区分；不要合并它们。(模板, 数字) 对的确定性与训练–测试不相交有单元测试。
- 硬件回退：若 T1 缓存放不下，降到 k 等于 16 或 1,000 道提示并打印缓存大小；若钉住的 Transformers 无法加载 Qwen3.5-2B 分词器，使用已提交的仅文本样本并跳过现场比较。
- 撰写时敲定：GSM8K 污染警告阈值（若 GSM8K 准确率超过 `test_seen_templates` 达到第一次测量后设定的幅度，打印警告）；`sft_collate` 是否携带教师张量，或各臂用生成器包装批量。细节：蓝图 ch09 §9.1（推导 D1 与 D2、测试清单、风险 a 到 f）。
**来源：**
- 论文：[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)（软目标与温度）；[Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)（序列级形式；假设所引用的翻译结果）；[MiniLLM](https://arxiv.org/abs/2306.08543)（学生样本上的反向 KL，白盒教师约束）；[GKD](https://arxiv.org/abs/2306.13649)（广义 JSD 与学生前缀；与 9.2 一起读）；[DistiLLM](https://arxiv.org/abs/2402.03898)（偏斜 KL 与自适应异策略（off-policy）混合，一句近亲）；[Universal Logit Distillation](https://arxiv.org/abs/2402.12030)（`uld_loss` 背后的跨分词器损失，练习）；[Sparse Logit Sampling](https://arxiv.org/abs/2503.16870)（有偏 top-k 对照无偏采样）；[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)（已发布家族中的由强到弱蒸馏）。
- 代码与文档：[TRL GKD trainer](https://huggingface.co/docs/trl/gkd_trainer)（生产预言机）；[MiniLLM code](https://github.com/microsoft/LMOps/tree/main/minillm)（反向 KL 实现）；[verl OPD documentation](https://github.com/verl-project/verl/blob/main/docs/algo/opd.md)（教师打分接口）。
- 课程、教程与博客：Thinking Machines，[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)（在 9.2 之后读）；[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（微调与蒸馏讲义）；[RLHF Book](https://rlhfbook.com/)（后训练（post-training）序列中的蒸馏）。
-->
