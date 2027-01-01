# 指令数据（Instruction Data）
:label:`sec_lm_instruction_data`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“7.3 Instruction Data · T1”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md section 7.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 在相等词元（token）预算下，一小份精选集胜过一大份随机集，而精选必须就长度、污染与许可证加以核对。
**开篇：** 一份公开混合里有一百万段对话，而一千段选得好的可以与之匹敌，这是读者见过被引用的主张。一个单元抽样 80,000 段对话，用一个小模型（model）给每段的质量与复杂度打分，并表明分数与长度相关。悬而未决的问题是模型能否写出自己的训练数据，Magpie 单元来回答。
**要教的内容：**
- 作为带许可证分类的来源：人工撰写、模板化、模型生成（从种子任务出发的 Self-Instruct；从用户轮开场出发的 Magpie，生成器续写 `<|im_start|>user\n` 并写出双方）；作为来自 Hub API 的活表的许可证审计，数据集级许可证对照行级条款，以及与数据一起存放的生成模型条款。
- 按质量、难度与多样性选择：由打分器数字词元概率得到的期望评分、在高质量档内的最远优先选择（带其 2-近似保证及其挑离群值的倾向），以及使“同样多的数据”有意义的等词元规则。
- 长度匹配对照：质量分数代理长度，因此把随机子集匹配到精选集的长度直方图，才是把精选单独分离出来的比较。
- 用哈希 8-gram 对提示、回答、验证集与提示池对照评估集做去污染，其在改写下的检出概率，以及它给人的虚假安心。
- 生成器不在评判模型的家族里（Qwen3-1.7B 生成，Qwen3.5-2B 打分，Qwen3.8-27B 评判），因此没有模型给自己的写作打分。
**推导：** 在保持词元的改写下，8-gram 污染的检出概率：长度为 $L$ 个词元、$n$-gram、保持率 $\rho$ 时，存活 $n$-gram 的期望个数是 $(L - n + 1)\rho^n$，检出概率约为 $1 - \exp(-(L - n + 1)\rho^n)$。最小情形：$L = 60$、$n = 8$，在 $\rho = 0.9$ 时给出 22.8 个期望存活者（几乎必然检出），$\rho = 0.7$ 时 3.05，$\rho = 0.5$ 时 0.21（约 19%）。笔记本用 1,000 道 GSM8K 训练题的词元丢弃改写来核对，在 $\rho \le 0.7$ 时相差几个百分点，并在第 1 章开发划分上测量假阳性。
**笔记本：**
1. 问题：在相等监督词元预算下，精选的 5,000 样例子集是否胜过随机子集，长度解释了差距的多少？
2. 模型与数据：Qwen3-0.6B-Base 加 7.2 配方；来自 smol-smoltalk 的 80,000 段对话池离线打分（至多一小时的 T2 预计算；提交为 `lm-ch07-instr-pool`，每项带质量、复杂度与 256 维嵌入（embedding））；臂 R（随机）、R_len（随机、长度匹配）、C（精选：质量乘复杂度，在前 30% 中最远优先）；预算 300 万监督词元，全量微调（full fine-tuning），学习率（learning rate）1e-5，余弦，打包行长 2,048，时间允许则三个随机种子，否则一个种子加三次评估重抽样；可选臂 M 加入来自 Qwen3-1.7B 的 3,000 对 Magpie，已去污染，由开关控制。
3. 核对：在 1,000 段文本中的 3 段植入 8-gram 能被找到，打乱对照上零假阳性；`llm_rating` 落在 $[1, 5]$ 且对批量大小不变到 `1e-3`；12 个点上最远优先半径对照穷举搜索；`budget_subset` 与预算相差不超过一项；长度匹配直方图的 L1 距离在 0.05 之内；同一种子给出逐字节相同的清单；`lm-evaluation-harness` 的去污染在同一 $n$ 下标记同一集合。
4. 能经受噪声的主张：C 在指令遵循（IFEval 提示级严格）上胜过 R，且落在配对区间之外，R_len 居中，GSM8K 在噪声之内；每一臂上的去污染标记率为零；因为打分器与评判模型来自同一模型家族（Qwen3.5-2B 与 Qwen3.8-27B），结论建立在 IFEval 与 GSM8K 上，200 对评判胜率只作为支持证据报告。
5. 复用：`d2l.near_dedup`（3.3）、`d2l.embed_texts`（2.3）或截断到 256 维的 Qwen3-Embedding-0.6B 模型、`d2l.judge_pairwise`、`d2l.paired_bootstrap`。A7 预算下的精选混合成为 `lm-sft-mix-v1`，其 `val` 与 `prompt_pool` 划分重新筛过。
**图：** `fig_lm_instr_select`（选择漏斗：池、去污染、去重、高质量档、最远优先）；`fig_lm_instr_arms`（图：三臂的 IFEval、GSM8K 与胜率，带区间）；`fig_lm_ngram_detect`（图：检出概率对照保持率）。
**重述 / 前向：** 3.3 的近重复检测（瓦片上的 MinHash 找出 Jaccard 超过阈值的对）；3.5 的坍塌（在模型自己的输出上训练会收窄分布）；`subsec_mdl-paired-comparisons`（按提示配对，把提示难度从比较中拿掉）。前向：无。
**练习：** 5 到 7。推导：给定污染率与集合大小时的期望测试重叠；最远优先界。测量：固定预算下簇数对照准确率（accuracy）；按来源分层的 C 变体。开放：精选集内部的难度课程。
**作者笔记：**
- “相等数据”需要一个单位；单位是监督词元，绝不是样例计数。始终包含长度匹配对照。对提示、回答、`val` 与 `prompt_pool` 去污染，而不只是训练提示。不要在类似测试的数据上调任何东西。
- Magpie 转移的是教师的风格与错误，不是知识；其输出携带 Qwen3-1.7B 的 Apache-2.0 条款，并与生成器修订及采样参数一起存放。按约定规则，生成器保持为 Qwen3-1.7B（与打分器和评判模型不同的模型）。
- `tab_lm_instr_licenses` 里的许可证从 `huggingface.co/api/datasets/<id>` 实时读取（smol-smoltalk Apache-2.0；Tulu 3 混合 ODC-By，部分子集非商业；UltraChat MIT；Dolly CC-BY-SA；OASST1 Apache-2.0；No Robots CC-BY-NC）；正文说明这不是法律意见。若需要更严的商业立场，池切换到 UltraChat。
- 参考实现：`lm-evaluation-harness` 去污染作为被标记集合的预言机；打分器对照 Qwen3.8-27B 评判模型在 500 项上（Spearman）作为可选单元。评判模型是本部分 RedHat W4A16 构建里的 Qwen3.8-27B（`RedHatAI/Qwen3.8-27B-INT4`），在一张 24 GB 卡上。
- 硬件：T1 上三次至多四分钟的运行加两分钟选择；池打分是已提交的 T2 预计算（回退池为 30,000）。
- 不要重教：MinHash 去重（3.3）、合成数据坍塌（3.5）、自助法（`sec_mdl-statistics`）。此处新的：带许可证的分类、评分与选择、长度对照、n-gram 去污染、Magpie。
- 蓝图：ch07 §7.3（导出、D1 到 D3、各臂、`tab_lm_instr_licenses`、`tab_lm_instr_contam`）。
**来源：**
- 论文：[Self-Instruct](https://arxiv.org/abs/2212.10560)（从种子任务自举出的指令）；[LIMA](https://arxiv.org/abs/2305.11206)（一千个精选样例，谨慎解读）；[Magpie](https://arxiv.org/abs/2406.08464)（从用户轮开场得到的数据）；[Tulu 3](https://arxiv.org/abs/2411.15124)（带来源标注与去污染的开放后训练（post-training）数据设计）。
- 代码与文档：[Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)（每个子集的来源标签与许可证）；[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)（池）；[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)（去污染预言机）。
- 课程、教程与博客：[Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1)（SFT 的数据集处理）；[alignment handbook](https://github.com/huggingface/alignment-handbook)（作为文件的混合配方）。
-->
