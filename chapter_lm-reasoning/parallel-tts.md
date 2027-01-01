# 并行测试时计算（Parallel Test-Time Compute）
:label:`sec_lm_parallel_tts`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“9.5 Parallel Test-Time Compute · T1”）。
蓝图：docs/llm/blueprints/ch09_reasoning.md section 9.5。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 更多样本有帮助，直到它们相关；多数投票饱和于模型（model）多数时候做对的题目比例，而覆盖率继续按幂律上升，任何可部署的选择器都达不到。
**开篇：** 读者对一道题采样 16 个答案并取多数，准确率（accuracy）上升；到 256 个样本时它停止上升，而 pass@256 继续攀升。具体例子是一道 `chain` 题，其 16 个答案被分进等价类，多数以一票之差错误。悬而未决的问题：投票为何停止回报，一条更长的轨迹会不会是更好的购买？
**要教的内容：**
- 自洽（在答案等价类上取多数）、带打分器的 best-of-n（9.4 的表）、加权投票；作为诊断、从不部署的预言机 pass@n；每一个丢弃的样本与每一个验证器（verifier）词元（token）都计入。
- 独立样本的多数准确率：一个错误类的二项尾、极限（若 p 超过最大错误类则为 1，否则为 0，平局在众数类之间均分）、二元情形下指数为 log(2 sqrt(p(1 减 p))) 的切尔诺夫界，以及投票降低准确率的情形（p 为 0.3 对照错误类 0.5）。
- 相关样本：每题成功率 p_i 从 Beta(a, b) 抽取；多数的极限是 Pr[p_i 高于 1/2]；经验比率的方差带有因子 1 加 (N 减 1) rho，其中 rho 等于 1/(a 加 b 加 1)，因此有效样本数趋于 a 加 b 加 1。
- 覆盖与平台：Beta 模型下的 pass@N 是未覆盖比例上指数为 a 的幂律；不完美的二元验证器（以 alpha 接受正确、以 beta 接受错误）把选择封顶在 alpha p/(alpha p 加 beta(1 减 p))，在 (0.9, 0.1, 0.3) 处为 0.794；best-of-n 的 KL 代价 log N 减 (N 减 1)/N 是上界。
- 准确率对照生成词元作为前沿，旁边报告墙钟。
**推导：** 准确率 p 下 N 个独立样本的多数准确率（N 为 3 给出 3p 平方减 2p 立方），以及共享错误模式下的侵蚀。最小情形（`tts-majority`）：二元 p 为 0.6，N 为 1、3、5、9、15 给出 0.6、0.648、0.6826、0.7334、0.7869；p 为 0.4 对照两个错误类各 0.3 给出 0.4、0.424、0.447、0.4887、0.5341；p 为 0.3 对照 (0.5, 0.1, 0.1) 下降为 0.3、0.282、0.2738、0.2362、0.1871；该界在至多 33 的全部 N 上支配精确误差，在 p 为 0.6、N 在 257 与 513 之间的斜率与 log(2 sqrt(0.24)) 相差在 10% 之内。相关（`tts-correlation`）：Beta(2, 1) 在 N 为 1、3、9、33、129 时给出独立性 0.6667、0.7407、0.8552、0.9765、1.0，对照 Beta–二项 0.6667、0.7000、0.7273、0.7429、0.7481 与极限 0.75。覆盖（`tts-coverage`）：Beta(0.3, 2) 在 N 为 1、10、100、1,000 时给出精确覆盖 0.1304、0.4415、0.7084、0.8532，渐近形式从 N 为 100 起相符到 1e-3。
**笔记本：**
1. 问题：多数投票、打分器重排序与预言机的准确率如何随生成词元缩放，各自在何处饱和？
2. 模型与数据：已提交池 `lm-tts-pools-v1`（Parquet），来自非思考模式的 Qwen3-0.6B、1.7B 与 4B（温度 0.7，top-p 0.8，top-k 20，至多 1,024 个新词元）以及思考模式的 Qwen3-1.7B（温度 0.6，top-p 0.95，top-k 20，min-p 0，至多 6,144 个新词元，N 至多 16）；0.6B 生成器是 9.3 的 T2 缩减检查点（checkpoint），池至多 N 为 256（更大的生成器停在 64）；题目是 `chain` 未见与更难（各 500，干净）、GSM8K 测试的带种子 500 题子集、MATH-500 以及 AIME 2024 加 2025（60 道题，仅思考），后三者标为公开。
3. 方法：单样本、多数、按 ORM 加权、按 ORM 的 best-of-n、按 PRM-minimum 的 best-of-n、按零样本生成式验证器的 best-of-n、预言机；在池允许处 n 属于 {1, 2, 4, 8, 16, 32, 64, 128, 256}，200 个无放回随机子集，共用随机数发生器使比较成对。
4. 核对：上面三个推导单元；`d2l.maj_accuracy_indep` 对照闭式到 1e-10；一百万次蒙特卡罗（Monte Carlo）抽样落在 3 个标准误之内；在 N 至多 16 上的 `d2l.fit_beta_mle` 在自助法区间内预测 N 为 64 的覆盖（报告通过或失败）；真实池上三种预测的比较（单比率独立性、在留出样本 33 到 64 上拟合、在样本 1 到 32 上投票的每题独立性，以及测得曲线）。
5. 能经受噪声的主张：多数饱和于 pass@k 之下，每个 n 的区间来自按题聚类的自助法（`cluster=problem_id`）；选择 200 次试验使子集噪声低于问题噪声（在一个面板上用 1,000 次试验核实）；不对 AIME 的 60 道题做排名主张。
6. 复用部件：`d2l.pass_at_k`、`d2l.extract_answer`、`d2l.verify_math` 与 `d2l.canonical_answer`（等价类）、`d2l.select_by_score`、`d2l.ece`、`d2l.auroc`、`d2l.paired_bootstrap`、来自 `sec_decoding` 的 `sample_next`。
7. T1 是完整配置：对已提交池的 CPU 分析，加上 Qwen3-0.6B 在 100 道 MATH-500 题上 N 为 16 的现场迷你运行（至多 768 个新词元，无常驻打分器）；池生成是笔记本之外的一次 T2 作业（`gen_pools.py`，用 `%%writefile` 提交）。
**图：** `fig_lm_tts_majority_theory`（三个解析情形，切尔诺夫界虚线）（图）；`fig_lm_tts_frontier`（按方法的准确率对照生成词元，预言机虚线并标为“诊断，不可部署”）（图）；`fig_lm_tts_coverage`（覆盖对照 N，带拟合的 Beta 预测）（图）。表 `tab_lm_tts_headroom`、`tab_lm_tts_wallclock`（N 属于 {1, 4, 16}）。
**重述 / 前向：** 1.4 的 pass@k 估计量用一句；`sec_decoding`（采样器及其截断；模型卡的思考模式参数）；`subsec_rl_sequences_group`（此处 N 是测试时样本，不同于训练组 K）；`sec_mdl-statistics`（自助法）；`sec_scaling-laws` 与 `sec_kv-cache`（词元到浮点运算次数（FLOPs），以及为何解码（decode）时间不与 FLOP 成比例）。前向：无。
**练习：** 8。推导：N 为 5 的投票公式以及双错误模式情形（p 为 0.35 对照 (0.4, 0.15, 0.1) 的极限为 0）；p 为 0.01 的题达到 50% 覆盖所需的 N（约 69）；Beta(2, 3) 下 Pr[p 高于 1/2]（0.3125）；p 为 0.55、N 为 101 时精确误差对照该界（约 0.156 对照 0.60）。测量：现场迷你运行上温度对照覆盖；共享前缀样本对照独立样本。核对：`1/2`、`0.5` 与 `\frac{1}{2}` 上的等价类。开放：0.6B 模型的 64 个样本对照一次 Qwen3-4B 回答，在相等 FLOPs 与相等墙钟下（规模阶梯是 9.6 的已提交扩展）；竞赛日期在模型截止日期之后的 LiveCodeBench 子集（仅运行时下载；Hub 许可证标签含糊）。
**作者笔记：**
- 最常见的错误：把 pass@N 报告为准确率。预言机在每张图上画成虚线并加标签。第二常见：在字符串上投票而不是在答案等价类上（`d2l.answer_classes` 使用 8.4 的 Math-Verify 等价；整数用精确字符串）。
- 把投票准确率与相同温度下的采样单答案比较，而不是与贪心比较；独立性公式是每题陈述，不是总体预测；低温或共享前缀的样本并不独立；`n_trials` 噪声是子集噪声，从不作为问题噪声。
- 池：超过上限的思考轨迹计为错误并单独报告；上限是池名称的一部分。MATH-500 没有 Hub 许可证标签（记录“上游 MIT”，PRM800K 与 MATH，并在运行时带署名下载）；AIME 题目是 MAA 材料，运行时加载，池只存放逐样本正确性。若池代价过高，4B 生成器与 MATH-500 的 N_max 降到 32，图陈述实际 N_max；0.6B 池到 N 为 256 是最昂贵的新增，其代价是首先要测的。
- 打分器只存在于 GSM8K 与 `chain`；MATH-500 与 AIME 使用多数、预言机与零样本生成式验证器。
- 参考预言机：Raschka 在 50 道题上的投票代码（钉住提交）；`d2l.majority_vote` 均匀打破平局。
- 库新增：`d2l.load_tts_pool(dataset, model, mode) -> DataFrame`、`d2l.answer_classes`、`d2l.majority_vote(classes, weights=None, rng=None)`、`d2l.accuracy_vs_cost(pool, method, n_list, n_trials=200, seed=0, cost='tokens'|'gte')`、`d2l.maj_accuracy_indep(p, q, N, ...)`、`d2l.maj_error_bound(p, q, N)`、`d2l.coverage_beta(a, b, N)`、`d2l.fit_beta_mle(correct_counts, n)`（至多 25 行）。细节：蓝图 ch09 §9.5（推导 D1 到 D3 及其数字，风险 a 到 f）。
**来源：**
- 论文：[Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)（在采样推理路径上取多数）；[Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314)（选择与搜索对照难度；9.6 接手的分配问题）；[Large Language Monkeys](https://arxiv.org/abs/2407.21787)（覆盖在数量级上对数线性；没有验证器时选择器平台）；[Inference Scaling Laws](https://arxiv.org/abs/2408.00724)（跨模型规模的计算最优推理（inference））；[Theoretical guarantees on the best-of-n alignment policy](https://arxiv.org/abs/2401.01879)（best-of-n 的 KL 代价是界，不是精确值）；[LiveCodeBench](https://arxiv.org/abs/2403.07974)（带日期的竞赛题，代码练习）。
- 代码与文档：[reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)（投票预言机）；[search-and-learn](https://github.com/huggingface/search-and-learn)（带 PRM 的 best-of-n 与束搜索）；[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)（练习数据）；[PRM800K](https://github.com/openai/prm800k)（MATH-500 来源）。
- 课程、教程与博客：Hugging Face，[Scaling test-time compute with open models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute)；Lilian Weng，[Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/)；[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（测试时缩放讲义）。
-->
