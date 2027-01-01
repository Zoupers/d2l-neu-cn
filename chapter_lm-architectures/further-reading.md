# 延伸阅读（Further Reading）
:label:`sec_lm_architectures_fr`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“FR Further Reading: Architectures · T0”）。
蓝图：docs/llm/blueprints/ch14_architectures.md section 14.8；docs/llm/blueprints/ch14_architectures.md section 14.9。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 阅读笔记本持有过时最快的内容，开放权重（open-weight）发布日历以及尚未进入核心的设计，以及托管综合项目（capstone）的预算约束下设计清单。
**开篇：** 已经走过七条轴的读者想知道过去一年已发布模型（model）还试过什么，以及用自己的预算先试什么。具体例子是日历最近一行及其由配置导出的数字。收尾点名四条件规则会接纳的下一条轴。
**要教的内容：** 开放权重发布日历（名称、Hub `createdAt` 日期以及来自 14.1 登记表的由配置导出的数字；没有关于排序的正文主张，以及每版刷新流程）。字节级补丁（byte-level patching）：基于熵（entropy）的补丁（BLT）与动态分块（dynamic chunking）（H-Net），以及在相等浮点运算次数（FLOPs）下对照字节对编码（byte pair encoding, BPE）模型的每字节计算比较（到 2026 年 11 月未发现生产采用）。扩散语言模型（diffusion language model）：掩码扩散（masked diffusion）扩展到 16B 与总量 100B 的模型（LLaDA2.0）、并行去掩码及其速度–质量权衡，文本规模例子在该章落定后向 `sec_diffusion-discrete` 请求。深度聚合（DenseFormer、值残差（value residuals））作为 14.7 的指针。零计算专家（LongCat-Flash）作为 14.2 的练习。测试时训练与记忆层用一段（Titans；Memory Layers at Scale），作为唯一没有核心归宿的课程主题。预算约束下设计清单（任务分布、数据、计算、硬件、上下文（context）、对外服务（serving）目标、质量门）、实验排序规则（先验不确定性乘决策敏感度除以代价）以及综合项目的档案格式（`sec_lm_capstone`）：一次测得基线（baseline）、一份带预注册规则与证据的被拒设计、不从两个 sigma 之内的差异得出裁决。
**推导：** 无（综合项目的绑定资源公式是 5.3 的解码（decode）模型，带 14.1 的每词元（token）字节与状态；补丁模型的每字节计算恒等式是一行）。
**笔记本：** 无（阅读）；综合项目的起步代码（`load_scenario`、`check_design`、`predict_decode`、`comparators`）随本章数据交付并在 T0 运行，其测得基线在 T1。
**图：** 无。
**重述 / 前向：** 14.1 的表作为数据源；`sec_diffusion-discrete`（`eq_diffusion-masked-loss`，去掩码采样器）与 `sec_text-sequence`（字节级 BPE）各一句。前向：无。
**练习：** 仅综合项目。
**作者笔记：**
- 放置：本笔记本覆盖字节补丁与扩散语言模型（多词元预测在 12.5）并托管预算清单与综合项目，即蓝图的可选各节。保持在 1,000 到 2,000 词，没有训练运行，每一条引用带一句说明它增加了什么，并每一版随 14.1 登记表刷新。
- 综合项目自足：情景 B（一块 16 GB GPU，总量至多 1B 参数（parameter），Qwen3-0.6B 对照 Qwen3.5-0.8B 作为测得对）是 T1 路径；自动评分器把手推主张核对到 0.5%（GQA、MLA 与 GDN 层的精确缓存字节）、测得峰值内存落在 15% 之内、解码吞吐落在 `predict_decode` 的 25% 之内（或一份定位差距的剖析）、一份预注册的 `rules.yaml` 且运行日志携带其哈希，以及与区间一致的裁决；人工量规惩罚任何来自噪声之内差异的结论以及任何没有来源的数字。综合项目使用 16 GB，而不是蓝图的 24 GB 情景文本。
- 扩散范例：LLaDA2.0-mini（16B）放不进一块 16 GB 卡；LLaDA-8B-Instruct 放得进，二者都只是指针；Mercury 是闭源的。文本规模掩码扩散例子向 `sec_diffusion-discrete` 请求，本笔记本不重复它。
- 库：`d2l.Scenario`、`d2l.load_scenario`、`d2l.check_design`、`d2l.predict_decode`（`ServingModel` 加 `config_stats` 的组合）、`d2l.design_matrix`、`d2l.rank_experiments`（约 100 行，精确单元测试）。细节：蓝图 ch14 “Assignment: Design under a budget”、§14.8 与 §14.9。
**来源：**
- 论文：[Byte Latent Transformer](https://arxiv.org/abs/2412.09871)（基于熵的补丁）与 [H-Net](https://arxiv.org/abs/2507.07955)（动态分块）；[LLaDA2.0](https://arxiv.org/abs/2512.15745)（16B 与总量 100B 的掩码扩散）与 [LLaDA](https://arxiv.org/abs/2502.09992)（8B 表述）；[Mercury](https://arxiv.org/abs/2506.17298)（商业扩散语言模型，闭源）；[D3PM](https://arxiv.org/abs/2107.03006)（离散扩散基础，在 `sec_diffusion-discrete` 讲授）；[DenseFormer](https://arxiv.org/abs/2402.02622) 与 [Value Residual Learning](https://arxiv.org/abs/2410.17897)（深度聚合）；[LongCat-Flash](https://arxiv.org/abs/2509.01322)（零计算专家）；[Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)（测试时更新的神经记忆）与 [Memory Layers at Scale](https://arxiv.org/abs/2412.09764)（可训练键值记忆，代替前馈网络（feed-forward network, FFN）计算）；[Better and Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)（预训练（pretraining）目标，现属 12.5；为日历的头列引用）。
- 代码与文档：[BLT repository](https://github.com/facebookresearch/blt)；[LLaDA repository](https://github.com/ML-GSAI/LLaDA) 与 [GSAI-ML/LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct)；[Hub API endpoints](https://huggingface.co/docs/hub/api)（日历的 `createdAt` 来源）；[nanochat](https://github.com/karpathy/nanochat)（综合项目基线的一份完整小模型配方）。
- 课程、教程与博客：[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) 与 [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)（预算核算与实验选择）；[Stanford CS336, Spring 2026](https://cs336.stanford.edu/)（综合项目所复制的端到端（end-to-end）作业纪律）；Alex Smola，[MLSS efficiency lecture](https://alex.smola.org/posts/45-mlss-efficiency/)（推理（inference）预算核算）；[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（扩散与流讲义）。
-->
