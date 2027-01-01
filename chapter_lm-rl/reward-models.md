# 奖励模型（Reward Models）
:label:`sec_lm_reward_models`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“8.1 Reward Models · T2”）。
蓝图：docs/llm/blueprints/ch08_rl.md section 8.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 奖励模型（reward model）是语言模型（language model）骨干（backbone）上的比较分类器，它奖励什么必须测量，不能假定。
**开篇：** 读者在 `sec_regularized` 的网格世界（gridworld）上从比较拟合过 Bradley–Terry 奖励，那里奖励是一张表。这里，0.6B 模型（model）最后一个词元（token）上的标量头必须从 10,000 次聊天机器人回答的比较中泛化（generalization），而第一个单元表明：只读回答长度的预测器已经能把公开对的大多数判对。悬而未决的问题是：训练后的头在长度之外还奖励什么，以及如何查明。
**要教的内容：**
- 最后一个非填充词元上的奖励头，成对逻辑损失（loss）$-\log \sigma(r_w - r_l)$，带可选间隔与中心化惩罚，以及作为按提示分组、带许可证与标注者的偏好数据（HH-RLHF 为人，UltraFeedback 为模型）。
- 一致上限：翻转概率为 $\varepsilon$ 的标签把留出准确率（accuracy）封顶在 $\varepsilon + (1 - 2\varepsilon)\,\mathbb{E}[\sigma(|\Delta^*|)]$，因此 70% 准确率可以是噪声上限，而不是弱模型。
- 移位不变性（奖励加上提示的任意函数给出同一损失）与校准（calibration）（可靠性图、期望校准误差），作为损失能修与不能修的两个性质。
- 在提示内部测得的长度与格式相关，以及扰动探针（填充段、markdown、奉承、截断末句、错误数字、附和用户）作为分数被什么推动的反事实测试。
- best-of-n 曲线作为奖励模型的第一次使用：从策略（policy）抽 n 个样本，留下得分（score）最高的一个，质量由独立评判模型读取。
**推导：** 成对损失的梯度（gradient）是 $-(1 - \sigma(\Delta))(\nabla r_w - \nabla r_l)$，其中 $\Delta = r_w - r_l$：对间隔的一次推动，当这对已经排好序时强度消失；对 $\Delta$ 的凸性由二阶导数 $\sigma(\Delta)\sigma(-\Delta)$ 得出。最小情形：best-of-2，奖励以概率 $p$ 正确排序一对时，以概率 $p$ 留下更好的回答，对照随机选取的 $1/2$；噪声上限在 $\varepsilon = 0.2$ 且 $|\Delta^*| \in \{0, 1, 2\}$ 时算得 0.50、0.64 与 0.73。笔记本在 float64 下把梯度对照自动微分核对到 `1e-10`，并把上限对照 $N = 2 \cdot 10^5$ 对的模拟拟合核对到三个标准误之内。
**笔记本：**
1. 问题：0.6B 奖励模型在留出比较上有多准，其分数有多少是长度，best-of-n 能把独立评判模型推动多远？
2. 模型与数据：7.2 SFT 检查点（checkpoint）上的 `d2l.RewardModel`；UltraFeedback 二值化 `train_prefs` 过滤到 512 词元（T2：全量微调（full fine-tuning），1 轮（epoch），学习率（learning rate）来自 2,000 对开发集上的网格；T1：LoRA r=16，4,000 对，学习率 2e-4）；HH-RLHF `helpful-base` 作为第二套、人工标注的迁移集。
3. 核对：带自助法区间的留出成对准确率对照仅长度基线（baseline），15 箱上的可靠性图与期望校准误差，奖励与对数长度的提示内秩相关，每种扰动的翻转率。
4. 能经受噪声的主张：训练后的头在自己的测试集上于区间之外胜过仅长度预测器，向人工标注集的迁移更差；长度相关的幅度与方向被报告，不被解释为奖励模型的排名。
5. 已提交工件上的 best-of-n 单元：SFT 策略在 $n \in \{1, 2, 4, 8, 16, 32, 64\}$ 的样本由头打分，选中答案由 Qwen3.8-27B 评判模型对照 $n = 1$、两种顺序评判。
6. 复用：`d2l.add_lora`、`d2l.lora_disabled`、`d2l.paired_bootstrap`、`d2l.judge_pairwise`；缩减的 T1 配置是 4,000 对上的 LoRA 头，每套 500 对测试。
**图：** `fig_lm_rm_head`（一对的末词元上的头，两个回答共享提示）；`fig_lm_rm_acc_vs_bon`（图：best-of-n 的评判胜率对照 $n$，第二轴为解析 KL $\log n - (n - 1)/n$）；`fig_lm_rm_length`（图：按对数长度比分箱的准确率）。
**重述 / 前向：** `sec_regularized`（`eq_bradley_terry`：一次比较是奖励差的逻辑函数，奖励只在逐提示移位之内可识别）；7.2 的模板与掩码（mask）（奖励读取的回答，渲染方式与策略将产生的完全相同）。前向：8.6（同一颗头，被对着优化，被利用）。
**练习：** 6 到 8。推导：间隔梯度与不可识别的逐提示移位；给定翻转率的一致上限。测量：人工标注集上标注者一致对照留出准确率；一种新扰动的翻转率。开放：长度去偏的头（长度匹配对或协方差惩罚）及其准确率代价。
**作者笔记：**
- 头读取最后一个非填充词元处的隐藏状态（hidden state）；左填充时这是最后一列，右填充时是逐行的，左填充下读位置减一是经典的静默错误。掩码来自模板偏移（`d2l.render_chat`），从不来自字符串搜索；断言提示 id 加回答 id 等于完整模板化 id。
- 按提示划分，不按对划分：HH-RLHF 是多轮的，提示级泄漏会抬高准确率。平局计为错（严格比较）。训练一轮；第二轮会过拟合对集（报告，不要调掉）。
- 参考实现：`transformers` `AutoModelForSequenceClassification(num_labels=1)` 作为头（输出在测得的 bf16 填充对照单独差的两倍之内相等），以及同一 4,000 对上的 TRL `RewardTrainer`（比较前 20 个损失与最终准确率）；`d2l.token_logprobs` 对照 `-F.cross_entropy` 在四条序列上核对，含一条左填充，bf16 下 `atol=1e-3`，fp32 下 `1e-5`；`d2l.lora_disabled` 必须给出与基座模型逐位相等的输出（起步时 B 为零）。
- `d2l.token_logprobs` 在 151,936 词元词表上分块 log-softmax；没有 `torch.compile` 时分块路径慢 1.5 到 2 倍（待测），并接受这一点。
- 不要重教：`eq_bradley_terry` 与可识别性论证（`sec_regularized`）；自助法（`sec_mdl-statistics`）；配对（`subsec_mdl-paired-comparisons`）。
- 蓝图细节：ch08 §8.1 持有三项推导及其数值核对、扰动清单、40 项谄媚探针 `data/rm_probe.jsonl`，以及各图。评判模型是本部分的 Qwen3.8-27B；Skywork 奖励模型只作为练习里可选的第二裁判出现（单家族规则）。
- 硬件：T2 全量微调按每参数 16 字节，激活之前约 9.5 GB；T1 用 LoRA 与微批量 4 加累积能放下。
- 数据表：UltraFeedback 的许可证说明及其 GPT-4 标注在表中陈述（`tab_lm_rm_data` 携带源、规模、平均长度与选中更长的比率）。
**来源：**
- 论文：[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)（流水线：演示、比较、奖励学习、策略优化）；[RewardBench](https://arxiv.org/abs/2403.13787)（按类别的留出奖励准确率能预言什么、不能预言什么）；[Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)（为何奖励的准确率不是它的有用性，8.6 的预告）；[Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475)（练习中使用的长度受控比较）。
- 代码与文档：[TRL reward modelling](https://huggingface.co/docs/trl/reward_trainer)（头与损失的库预言机）；[UltraFeedback binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)（模型标注的对集）；[Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf)（人工标注的对集及其收集告诫）。
- 课程、教程与博客：[RLHF Book, reward models](https://rlhfbook.com/)（词汇与训练配方）；[Illustrating RLHF](https://huggingface.co/blog/rlhf)（奖励模型在流水线中的位置）。
-->
