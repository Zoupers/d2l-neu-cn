# 延伸阅读（Further Reading）
:label:`sec_lm_rl_fr`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“FR Further Reading: Post-Training · T0”）。
蓝图：无（计划新增本节）。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 那些未通过可教核心检验、但实践者会遇到的后训练（post-training）结果，每一项带一句说明它增加了什么。
**开篇：** 读者已经跑过 PPO、DPO、GRPO、一次滞后扫描与一次安全评估；这个笔记本点名其中每一项漏掉了什么，以及 2026 年领域移到了哪里。
**要教的内容：**
- 超出 8.5 那一段的异步校正：单推演（rollout）异步优化（每提示一次推演，训练了 GLM-5.2）、无重要性比率的异策略（off-policy）强化学习、ICML 2026 的发现：裁剪与掩码在低滞后成立，高滞后下没有一种稳健。
- 对照成文原则的训练：宪法人工智能（原则给对打标签，然后从人工智能反馈做强化学习）与审慎对齐（模型在回答之前在规则上推理）；各自改变 8.7 的两个比率中的什么。
- 奖励模型（reward model）集成（它们缓解什么、不缓解什么）与强化学习缩放研究（sigmoid 形计算曲线，哪些配方选择改变渐近线，哪些只改变速度）。
- 水印：采样时的绿名单偏置（bias），可用 z 分数检出，对轻度编辑稳健；为何它是采样时方法，而不是训练时方法。
**推导：** 无。
**笔记本：** 无（阅读）；1,000 到 2,000 词，没有训练运行。
**图：** 无。
**重述 / 前向：** 无；没有任何东西依赖这个笔记本。
**练习：** 无。
**作者笔记：** 每一段点名一项工作及其一项贡献；不教方法，不引用二手覆盖的数字（sota 文件里 GLM-5.2 与加速主张是二手的）。把 ICML 海报作为裁剪对照掩码比较的一手来源来引用。审慎对齐的方法描述保持在一手论文自己的措辞之内。水印一段用一句话陈述检出统计量，并指向 1.4 的打分约定。
**来源：**
- 论文：[Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.07508)（SAO）；[LLMs Can Learn to Reason Via Off-Policy RL](https://arxiv.org/abs/2602.19362)（OAPL，无重要性比率）；[Stable Asynchrony: Variance-Controlled Off-Policy RL for LLMs](https://arxiv.org/abs/2602.17616)（VCPO）；[Constitutional AI](https://arxiv.org/abs/2212.08073)；[Deliberative Alignment](https://arxiv.org/abs/2412.16339)；[Helping or Herding?](https://arxiv.org/abs/2312.09244)（集成）；[The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786)（强化学习缩放）；[A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226)。
- 代码与文档：[AReaL repository](https://github.com/inclusionAI/AReaL)（与校正一起阅读的异步系统）；[verl documentation](https://verl.readthedocs.io/en/latest/)。
- 课程、教程与博客：[ICML 2026 poster, Stable Asynchrony](https://icml.cc/virtual/2026/poster/62012)；[RLHF Book](https://rlhfbook.com/)（其宪法人工智能与过度优化各章）。
-->
