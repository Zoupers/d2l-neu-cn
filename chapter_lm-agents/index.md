# 智能体与工具使用（Agents and Tool Use）
:label:`chap_lm_agents`

读者已经提示过一个模型（model）、微调（fine-tuning）过它，并用验证器（verifier）训练过它；只会发出文本的模型可以被问一个问题，而发出动作的模型可以被交给一项工作。本章把第 1 到 9 章的模型变成智能体（agent）：调用工具、读取返回内容、运行代码，并在许多轮次上继续下去的系统。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 10 Agents and Tool Use”）。
蓝图：docs/llm/blueprints/ch10_agents.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_agents`（5 节，T0 到 T3；没有延伸阅读笔记本）。
**钩子：** 读者已经提示过一个模型、微调过它，并用验证器训练过它；只会发出文本的模型可以被问一个问题，而发出动作的模型可以被交给一项工作。本章把第 1 到 9 章的模型变成智能体：调用工具、读取返回内容、运行代码，并在许多轮次上继续下去的系统。
**路线：** 模型如何请求工具，请求又如何被测量（10.1）？如何在不改变模型本来会说的内容的前提下，让输出保持可解析（10.2）？什么使智能体循环成功：模型、给它的接口，还是它保留的上下文（context）（10.3）？当每条轨迹（trajectory）的一部分由环境（environment）写出时，智能体如何训练（10.4）？智能体如何按可靠性与代价来评判，又如何经由它所读的内容被攻击（10.5）？
**范围之外：** 计算机使用与多模态智能体（屏幕、图像）属于图像模型部分。强化学习（reinforcement learning）算法、验证器与推演（rollout）系统是第 8 章（`sec_lm_reward_models`、8.4、8.5）；10.4 只加上多轮掩码（mask）与环境。索引构建与单轮 RAG 基线（baseline）是第 2 章（`sec_lm_retrieval`、`sec_lm_rag`）。对话模板与特殊词元（special token）是 1.3（`sec_lm_prompting`）；10.1 只加上 `tools` 字段。面向已服务智能体的前缀缓存是 13.4；键值压缩是 12.6 与 12.7（仅指针）。
**作者笔记：**
- *运行模型。* Qwen3-1.7B（工具调用、T3 的搜索智能体、函数调用上的 pass^k）与 Qwen3-0.6B（T0 的约束解码、T1 的搜索智能体）；Qwen3.5-4B 作为 10.3 与 10.5 的智能体（表 5；蓝图用的是 Qwen3-4B，它在试点规则下仍是回退：基座配置能解开十道开发任务中至少 20% 的最小模型）；Qwen3.5-2B 作为 10.1 的第二种工具调用格式。Qwen3-8B 在 T2 合成 10.4 的搜索问题。全部 Apache-2.0；修订在笔记本中钉住（蓝图 ch10 列出 2026 年 10 月 28 日读到的提交哈希）。
- *两种工具调用格式。* Qwen3 把调用渲染为 `<tool_call>` 内的 JSON，把工具结果渲染为带 `<tool_response>` 块的用户轮；Qwen3.5 渲染 `<function=name>` 与 `<parameter=key>` 行。二者不可互换（错误的解析器会静默返回零次调用），`tab_lm_tool_formats` 把它们并排放置。Qwen3 的非思考模板只在最后一个助手位置插入空思考块，因此重新渲染历史会改变更早的词元（token）（不是前缀稳定的）；Qwen3.5 的非思考模板是前缀稳定的。这一事实塑造了 10.1 的 SFT 样本构造、10.3 的词元核算、10.4 的只追加推演以及 13.4 的缓存复用；`tool-calling-prefix-stability` 单元用钉住的分词器（tokenizer）重跑核对，正文引用其输出。
- *共享工件。* 2.4 的书语料（`d2l.book_corpus`、`d2l.BookRetriever`）是 10.1 的检索工具、10.4 的环境以及 10.5 投毒的语料；`d2l.book_qa`（2.5）提供单轮 RAG 基线。本章自有工件（`DATA_HUB` 键）：`lm-bfcl-subset`、`lm-tool-traces-synth`、`lm-lora-tools-qwen3-1p7b`（10.1）；`lm-repair30`、`lm-repair30-dev10`、`lm-agent-runs-ablation`（10.3）；`lm-book-search-qa`、`lm-search-agent-logs`（10.4）；`lm-injection-suite`、`lm-agent-eval-trials`（10.5）。30 道修复任务与 10 道开发任务由本书撰写，许可证 MIT-0（2026-10-29 决定）。
- *此处引入的库导出*（全部 `#@save`）：10.1 `d2l.function_to_schema`、`d2l.ToolCall`、`d2l.parse_tool_calls`、`d2l.validate_args`、`d2l.ToolRegistry`、`d2l.calculator`、`d2l.search_book`、`d2l.tool_chat`、`d2l.turn_samples`、`d2l.load_bfcl`、`d2l.bfcl_match`、`d2l.classify_call`、`d2l.make_tool_traces`；10.2 `d2l.parse_regex`、`d2l.schema_to_regex`、`d2l.tool_call_regex`、`d2l.TokenFSM`、`d2l.constrained_generate`、`d2l.enumerate_paths`、`d2l.exact_masked_distribution`；10.3 `d2l.Sandbox`、`d2l.run_python`、`d2l.Episode`、`d2l.run_batch`、`d2l.bash_interface`、`d2l.aci_interface`、`d2l.codeact_interface`、`d2l.context_policy`、`d2l.load_repair30`、`d2l.grade_repair`、`d2l.failure_labels`、`d2l.cost_report`，加上技能加载器；10.4 `d2l.Turn`、`d2l.Trajectory`、`d2l.assemble_trajectory`、`d2l.masked_pg_loss`、`d2l.group_advantages_by_id`、`d2l.SearchEnv`、`d2l.search_rollout`、`d2l.em_reward`、`d2l.f1_reward`、`d2l.sloppy_reward`、`d2l.load_book_search_qa`；10.5 `d2l.pass_pow_k`、`d2l.agent_report`、`d2l.beta_binomial_fit`、`d2l.beta_passk`、`d2l.variance_decomposition`、`d2l.AgentCost`、`d2l.agent_pareto`、`d2l.load_tau_trajectories`、`d2l.load_injection_suite`、`d2l.poison_chunks`、`d2l.spotlight`、`d2l.ToolPolicy`、`d2l.attack_success`。消费：`d2l.generate`（1.2；`Generation.text`）、`d2l.pass_at_k`（1.4）、`d2l.EvalSuite`、`d2l.paired_bootstrap`（1.5；读 `r.mean`、`r.ci`）、`d2l.sft_train`（7.2）、`d2l.add_lora`（7.4；10.1 可在生产单元使用 `peft`）、`d2l.group_advantages`、`d2l.sample_responses`（8.4）、`d2l.sync_weights`（8.5）、`d2l.fsdp_wrap`（6.2）、`d2l.pareto_front`（9.6）。本章全部代码执行都经过 10.3 的沙箱（sandbox）；10.1 把 `d2l.run_python` 当作黑盒使用，并加边注。
- *作业。* 本章托管 A9（智能体脚手架（harness），T1）：读者在固定 `repair30` 集合上的 10.3 循环，按固定词元预算下高于已提交下限的 pass^k 评分，并带蓝图已经列出的机器核对（沙箱自测通过、金标准补丁通过评分器、轮次掩码与逐轮梯度（gradient）相符到 1e-5）。下限与预算在第一次撰写运行之后带噪声余量提交；评分器重采样任务（聚类自助法），从不重采样试验。蓝图 ch10 不附带作业，并说 10.3 的网格是合适的宿主。
- *沙箱与主机。* 沙箱是事故级的，不是对手级的，并在横幅中说明。其隔离阶梯在运行时探测（先 `bwrap`，再 `unshare`，再仅资源限制与环境清洗）；撰写运行把两个探测退出码与所选梯级记入 `lm-agent-runs-ablation` 的清单。给能用 shell 的智能体注入内容的实验（10.5）除非 `Sandbox.capabilities()['net_blocked']` 为真否则拒绝运行（失败即关闭）；在没有命名空间的主机上，它们分析来自更高梯级主机的已提交结果。macOS 只是开发便利；CI 是 Linux。
- *计算笔记。* T1 是两个调度槽、至多 15 GiB：10.1 的 LoRA 微调在批量 8 下使用梯度检查点（gradient checkpointing），必要时两步累积；10.3 的交互单元用一个种子跑十道开发任务，而头条网格（4 个单元乘 30 道任务乘 2 个种子，240 个回合（episode），若有预先登记的第三个种子则为 360）是至多 4 GPU 小时的一次性离线运行，其轨迹被提交；10.4 的 T3 运行是一次至多约 2 小时的 8× A100 作业（来自 6.2 的 FSDP2 把 27.5 GB 的策略（policy）状态分片到每块 GPU 3.44 GB，旁边是一份 vLLM 副本），每次发布跑一次，T1 缩减在 0.6B 上 40 步；10.5 的注入网格（约 4,000 个回合，上限 2 GPU 小时）及其 8 次试验的修复运行被提交。4B 智能体的内存算术：8 GB 的 bf16 权重（weight），加上 Qwen3-4B 每词元 147,456 字节的键值缓存（key–value cache, KV cache）（用 `d2l.config_memory` 从 Qwen3.5-4B 的配置重算；其混合布局每词元缓存少得多，但持有固定的循环状态）。
- *记号。* `tab_rl_notation`（所有者 `sec_mdp`）逐字使用，并在 10.4 由 M 轮、h_m 历史、y^(m) 智能体轮、o^(m) 观测（observation）、P_env 以及掩码 kappa_t 属于 {0, 1} 扩展；裁剪半宽是 epsilon，没有任何数值常数叫 epsilon。蓝图里的 `tab_rl_notation_contract` 不存在。
- *跨章一致性。* 第 8 章按本计划的编号引用（8.4 GRPO 与验证器，8.5 强化学习系统）；第 9 章的 `d2l.pareto_front` 住在 9.6（蓝图说 9.7）。基准名称（Terminal-Bench 2.0、SWE-bench Pro、tau-bench 及其后继、BFCL 版本）住在按版次的数据文件 `data/lm_benchmarks.json`（由所有者按版次批准；表 `tab_lm_ae_benchmarks`），带其许可证、任务数以及哪一档跑什么；正文教统计量与生命周期。恶意技能计数与客户端采用是二手数字，不予引用。
**教学来源：**
- [Berkeley LLM Agents (Fall 2024)](https://llmagents-learning.org/f24) 与 [Advanced LLM Agents (Spring 2025)](https://rdi.berkeley.edu/adv-llm-agents/sp25)：课程弧线（工具、规划、代码智能体、智能体强化学习、安全）；取主题顺序与客座讲义阅读清单；出版前刷新学期。
- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction) 与 [MCP Course](https://huggingface.co/learn/mcp-course/unit0/introduction)：可运行的 smolagents 与 MCP 例子；10.3 的思考–动作–观测循环以及 10.1 的 MCP 走读。
- Anthropic，[Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)：工作流对照智能体，以及 10.3 消融设计背后的“能工作的最简单事物”原则。
- Anthropic，[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)：作为有限资源的上下文、压缩、笔记、子智能体；10.3 的四种上下文策略。
- Anthropic，[Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents)：工具描述的三条规则（按动作命名、说明何时不要用、返回下一步所需），用于 10.1 与 10.3。
- Anthropic，[Equipping agents with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills) 与 [Agent Skills standard](https://agentskills.io/)（规格从该页链接）：10.3 所教、10.5 所攻击的 `SKILL.md` 文件夹格式与渐进披露。
- Lilian Weng，[LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)：规划、记忆与工具使用分类；10.3 外部记忆一段的记忆分类。
- Chip Huyen，[Agents](https://huyenchip.com/2025/01/07/agents.html)：规划、工具选择与失败模式；10.3 的失败分类。
- Qwen，[Function Calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html)：10.1 的模型特定模板与解析器约定。
- 课程：[Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/)（智能体、工具使用与 RAG 讲义）、[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（语言模型智能体讲义）、[Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26)（推理与智能体；计算机使用智能体安全的客座讲义）、[Princeton COS 484, Spring 2026](https://princeton-nlp.github.io/cos484)（语言智能体；关于 LLM 与智能体系统的作业 A4，已发表的最接近 A9 的对应物）、[CMU 11-766, Spring 2026](https://www.beri.net/learning/cmu-11-766-llm-applications-spring-2026)（工具使用、助手、多智能体系统、危害与攻击；二手页面）。
- 代码库：[mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)（约 100 行的仅 bash 参考智能体，10.3 的外部预言机）、[smolagents](https://github.com/huggingface/smolagents)（CodeAct）、[Outlines](https://github.com/dottxt-ai/outlines) 与 [XGrammar](https://github.com/mlc-ai/xgrammar)（10.2 预言机）、[verl](https://github.com/verl-project/verl) 与 [AReaL](https://github.com/inclusionAI/AReaL)（T3 的多轮强化学习）。
**延伸阅读：** 无。
-->

```toc
:maxdepth: 2

tool-calling
structured-outputs
agent-loops
agentic-rl
agent-eval
```
