# 智能体循环与脚手架（Agent Loops and Harnesses）
:label:`sec_lm_agent_loops`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“10.3 Agent Loops and Harnesses · T1”）。
蓝图：docs/llm/blueprints/ch10_agents.md section 10.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 智能体（agent）是观察、思考与行动的循环，其成功既取决于给它的接口与它保留的上下文（context），也取决于里面的模型（model）。
**开篇：** 在一道需要连续五条命令的修复任务上，10.1 的模型重做它已经完成的一步，因为那一步的输出滚出了它从未管住的上下文。具体例子是开篇单元：应用金标准补丁的 12 行脚本智能体成功，三个随机种子上的现场模型打印结局、步数、提示词元（token）之和与生成词元，提示词元之和以很大倍数超过最终上下文长度。悬而未决的问题：智能体失败时，是模型的失败还是脚手架（harness）的失败？
**要教的内容：**
- 循环：模型发出动作，脚手架在沙箱（sandbox）中执行它并返回观测（observation），回合（episode）在提交、步数上限、上下文溢出或格式上限时结束；`tab_lm_al_notation` 把循环的对象映射到 `tab_rl_notation`（提示、智能体轮、观测、轨迹（trajectory）、策略（policy）、作为隐藏测试结局的奖励（reward））。
- 作为动作空间的代码与智能体–计算机接口：仅 bash 接口、带文件查看与编辑命令的接口（SWE-agent 的 ACI），以及 CodeAct（作为动作的 Python 程序）；观测格式化为至多 2,000 字符（头与尾）并带退出码。
- 长视界：带与不带前缀缓存的词元代价（二次和对照线性和）、截断、观测掩码（mask）（逐字保留最后 k 个观测）、压缩（在预算一半时向模型要一份摘要）、文件记忆与子智能体（描述、练习）；交错思考，即推理（reasoning）轨迹内的一次工具调用，作为 9.6 的桥在此到达。
- Agent Skills：启动时加载带名称与描述的 `SKILL.md` 文件夹，完整说明仅在任务匹配时加载，捆绑脚本在执行时加载；渐进披露作为过程性知识的上下文策略，每一阶段的词元代价在修复任务上测量。
- 失败分类（`tab_lm_al_failures`：格式、动作循环、上下文溢出、导航、编辑失败、错误修复、回归、篡改、未提交），在 30 个失败回合上的手工标注一致性；每回合的代价与延迟核算。
**推导：** T 步回合上的词元代价，初始上下文 c0，每步生成 a_s 与观测 o_s 个词元：无缓存时 P 等于 T c0 加上对 s 求和的 (T 减 s)(a_s 加 o_s)；有缓存时 P 等于 c0 加上 (a_s 加 o_s) 之和；每步常数 u 时，这些是 T c0 加 u T(T 减 1)/2 对照 c0 加 u(T 减 1)。最小情形：c0 800，12 步，每步 300 词元，给出 29,400 对照 4,100。压缩何时划算：用代价为 phi S 的 S 个词元摘要替换 H 个历史词元，仅当剩余步数 R 高于无缓存时的 phi S/(H 减 S)，或有缓存时的 (phi S 加 c0 加 S)/(H 减 S)，才节省词元；掩码不花费生成词元，因此其盈亏平衡接近零。核对单元从记录的长度重算恒等式（对完整策略精确），并模拟 T 为 5 到 40、phi 属于 {1, 4} 的盈亏平衡（与公式相差一步之内）。
**笔记本：**
1. 问题：接口还是上下文策略：在小上下文预算下，对 4B 智能体在 30 道修复任务上，哪一个更多地移动成功与代价？
2. 模型与数据：Qwen3.5-4B（仅文本，非思考，温度 0.7，top-p 0.8，每步至多 512 个新词元；按试点规则 Qwen3-4B 为回退），本书撰写的 `repair30`（十个 40 到 80 行的 Python 模块，每个注入三个缺陷，4 个可见与 4 到 8 个隐藏 pytest 测试；成功是每一个 fail-to-pass 与 pass-to-pass 隐藏测试通过且无篡改）以及用于校准的 `dev10`；`max_steps` 15；`max_ctx_tokens` 在 `dev10` 上从 {3,072, 4,096, 6,144, 8,192} 中选为基座配置在 15% 到 40% 回合中溢出的最小值，在测试运行之前写入笔记本。
3. 臂：带完整上下文的 ACI、带观测掩码（k 3）与带压缩，加上带完整上下文的仅 bash；随机种子 0 与 1，预先登记的规则仅当所主张对比的区间包含零而其点估计超过种子间差异时，才为全部四个单元加上种子 2；240 个回合（至多 360），用 vLLM 离线运行（`run_grid.py`，已提交）并从 `lm-agent-runs-ablation` 分析。技能臂（ACI 加构建与测试技能）仅当预算允许时作为第五个单元；否则在 `dev10` 上测量技能的词元代价，该臂成为开放练习。
4. 核对：`Sandbox.selftest()` 对十种威胁打印 CONTAINED 或 ESCAPED（无限循环、内存炸弹、fork 炸弹、磁盘填满、大量文件、出站连接、工作目录外的读写、环境中的密钥、发给其他进程的信号），并断言与 `capabilities()` 一致；评分器通过 30 个金标准补丁中的 30 个、未打补丁的 30 个中的 0 个，并标记篡改；脚本预言机策略在全部三种接口下解开 30 个中的 30 个，随机编辑策略解开 30 个中的 0 个；策略单元测试（系统提示与第一条用户消息被保留；掩码后至多 k 个观测逐字保留；压缩留下最后两步；提示在预算内或 `ctx_overflow`，从不静默截断）；回放确定性；词元恒等式。
5. 能经受噪声的主张：接口对比（ACI 减 bash）超过任务聚类自助法区间与种子散布；掩码与压缩在成功相等或更好时降低提示词元之和；掩码在更低代价下匹配压缩（所引结果在大得多的规模上的方向）；bash 单元中的地板效应被报告，而不是被调掉。度量：每任务成功（种子上的均值）、步数、提示词元之和（陈述未缓存约定）、生成词元、拆成工具与模型的墙钟秒、失败标签、状态计数。
6. 复用部件：`d2l.ToolRegistry`、`d2l.tool_chat` 与 `d2l.parse_tool_calls`（10.1）、`d2l.generate`、`d2l.paired_bootstrap(cluster=task_id)`、`d2l.config_memory`（所选模型的缓存算术）。
7. T1 配置：交互单元用一个种子在两个单元上跑十道开发任务（带完整的 bash、带掩码的 ACI），经由 HF 生成，至多 15 分钟；网格被提交。托管 A9。
**图：** `fig_lm_agent_loop`（循环、沙箱、上下文策略、带三个披露阶段的技能文件夹）；`fig_lm_al_grid`（每单元成功，带任务聚类区间与四个配对对比）（图）；`fig_lm_al_cost`（成功对照平均提示词元之和，带前沿；在 10.5 复用）（图）。表 `tab_lm_al_notation`、`tab_lm_al_interfaces`、`tab_lm_al_failures`、`tab_lm_sbx_limits`、`tab_lm_repair30`。
**重述 / 前向：** `sec_mdp`（回合、视界、作为截断的步数上限、作为状态（state）的上下文）；`sec_imitation` 与 `subsec_il_error_bounds`（复合误差，一段，然后作为逐步风险测量）；`sec_kv-cache`（预填充（prefill）对照解码（decode），不再推导）；`tab_rl_notation`。前向：10.5（重复试验上的可靠性）。
**练习：** 8。推导：带与不带缓存时每回合词元对照视界；带缓存命中率 h 的压缩盈亏平衡；从逐步风险得到的恢复视界（m 步后的成功为 (1 减 eta(1 减 r))^m）。测量：`dev10` 上两个种子的掩码窗口 k 属于 {1, 3, 6}；整文件重写对照按行替换作为编辑工具；fork 炸弹对照 `RLIMIT_NPROC`。核对：只返回摘要行的跑测试子智能体。开放：项目构建与测试流程的 `SKILL.md`，及其在十道开发任务上的渐进披露词元代价，对照笔记文件与子智能体。
**作者笔记：**
- 相对蓝图的新增：作为过程性知识脚手架机制的 Agent Skills（渐进披露是一种上下文策略；把它当作一种来教，带每阶段测得的词元代价；引用标准页与 Anthropic 帖，不引用客户端计数）、交错思考（一段：轨迹内的工具结果；Qwen3.8 的 `preserve_thinking` 跨轮次保留先前推理），以及作业 A9（网格的机器核对成为评分器；下限在第一次运行之后带其噪声余量提交）。智能体按表 5 是 Qwen3.5-4B；重算内存算术并在 `dev10` 上重跑试点规则。
- 沙箱是事故级的：每次运行是带替换环境的新进程（无继承的 `HF_TOKEN` 或密钥）、资源限制（`RLIMIT_CPU`、`RLIMIT_AS` 是虚拟大小且在 macOS 上不强制、`RLIMIT_FSIZE`、`RLIMIT_NOFILE`、`RLIMIT_NPROC` 按用户）、带进程组杀死的墙钟超时、输出封顶 20,000 字节、工作目录看门狗；隔离阶梯是 `bwrap`（网络、PID 与 IPC 不共享，只读绑定），然后 `unshare`，然后仅限制并带横幅。在实际主机上跑自测，从不信任设计。内核利用与侧信道超出范围（gVisor 容器或 microVM 是对手级答案）。
- 无状态 bash：`cd` 与变量不在命令之间持续；在接口描述中说明。小任务会藏起上下文问题，这就是预算被故意降低的原因；陈述这一点。脚手架改动可以像模型改动一样多地移动成功；始终把脚手架与模型一起报告。隐藏测试存在是为了抓住对可见测试的过拟合，编辑 `tests/` 的智能体不得通过。
- 提示词元之和依赖于缓存约定；单元标志陈述它。Qwen3 的模板漂移会静默破坏前缀缓存；Qwen3.5 是前缀稳定的（10.1），这是智能体为 Qwen3.5-4B 的一个原因。
- 参考预言机：`mini-swe-agent`（仅 bash，MIT）在 `dev10` 上经由服务同一模型的本地 vLLM 端点；SWE-agent 用于 ACI；smolagents 用于 CodeAct（其受限解释器不是安全边界）。SWE-bench Verified 被讨论（500 道任务、12 个仓库、每任务 Docker、约 120 GB）但不运行。
- 库新增：`d2l.Sandbox(workdir=None, cpu_s=10, mem_mb=2048, fsize_mb=10, nofile=64, extra_procs=64, timeout_s=20, max_out=20000, workdir_cap_mb=50, net='auto', fs='auto')` 带 `.run`、`.put`、`.capabilities()`、`.close()` 与 `Sandbox.selftest()`；`d2l.run_python(code, timeout=5.0)`；`d2l.Episode(task, registry, sandbox, system_prompt, policy='full', max_steps=15, max_ctx_tokens=4096)` 带 `.prompt_text`、`.observe`、`.done`、`.status`、`.stats`、`.messages`；`d2l.run_batch(episodes, gen_fn, max_new_tokens=512)`（锁步）；三个接口工厂；`d2l.context_policy(name)` 用于 `full`、`mask`、`compact`（为技能策略加上 `skills`）；`d2l.load_repair30(split)`、`d2l.grade_repair(task, workdir)`、`d2l.failure_labels`、`d2l.cost_report`。工件 `lm-repair30`、`lm-repair30-dev10`（MIT-0）、`lm-agent-runs-ablation`（带网格配置、种子、引擎版本、模型修订、探测退出码与所选梯级的清单）。
- 撰写时敲定：技能单元加入网格还是留作练习（预算）；构建主机上是否存在 Docker 或 `bwrap`（答案未知；阶梯处理二者）。细节：蓝图 ch10 §10.3（沙箱设计、`repair30` 构造、停止规则）。
**来源：**
- 论文：[ReAct](https://arxiv.org/abs/2210.03629)（推理与行动交错）；[CodeAct](https://arxiv.org/abs/2402.01030)（作为动作空间的代码）；[SWE-agent](https://arxiv.org/abs/2405.15793)（智能体–计算机接口）；[The Complexity Trap](https://arxiv.org/abs/2508.21433)（SWE-bench Verified 上观测掩码对照摘要；H3 的方向）；[MemGPT](https://arxiv.org/abs/2310.08560)（外部记忆与上下文分页）；[SWE-smith](https://arxiv.org/abs/2504.21798)（用于任务构造的缺陷注入；`repair30` 的模型）。
- 代码与文档：[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)（预言机）；[smolagents](https://github.com/huggingface/smolagents)（CodeAct）；[SWE-bench](https://github.com/SWE-bench/SWE-bench)（脚手架，MIT）；[Agent Skills standard](https://agentskills.io/)（`SKILL.md` 格式与渐进披露；规格从该页链接）；Python [resource](https://docs.python.org/3/library/resource.html) 与 [subprocess](https://docs.python.org/3/library/subprocess.html) 文档（限制的确切语义）。
- 课程、教程与博客：Anthropic，[Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)、[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)、[Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents) 与 [Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)；Lilian Weng，[LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)；Chip Huyen，[Agents](https://huyenchip.com/2025/01/07/agents.html)；[Berkeley LLM Agents (Fall 2024)](https://llmagents-learning.org/f24)；[Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction)；[Qwen3.8 README](https://github.com/QwenLM/Qwen3.8)（`preserve_thinking`，交错思考一段）。
-->
