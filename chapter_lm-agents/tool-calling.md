# 工具调用（Tool Calling）
:label:`sec_lm_tool_calling`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“10.1 Tool Calling · T1”）。
蓝图：docs/llm/blueprints/ch10_agents.md section 10.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 工具调用是对话模板中的结构化助手轮，工具的回答是另一轮，因此调用工具就是文本生成，其准确率（accuracy）像任何其他输出一样被测量。
**开篇：** 第 1 章的对话模型（model）把一个三位数乘以一个两位数并算错，当被要求使用计算器时，它写出任何程序都无法解析的东西。具体例子是开篇单元：200 个带种子的乘积，Qwen3-1.7B 带与不带经由 `d2l.tool_chat` 可达的计算器，精确匹配准确率，模式的提示词元（token）开销，以及一份渲染后的提示。悬而未决的问题：一旦调用可解析且工具作答，模型应当在多大程度上信任返回的文本？
**要教的内容：**
- 工具轮：每个函数一份 JSON 模式，由对话模板渲染进系统提示（`apply_chat_template` 的 `tools` 参数），调用作为 `<tool_call>` 内的文本发出（Qwen3），或作为带 `<parameter=key>` 行的 `<function=name>`（Qwen3.5），由返回错误而不是抛出的解析器解析，结果作为工具轮返回；并行调用作为一轮中的若干块，依赖调用作为两轮；`tab_lm_tool_formats` 带两种格式、它们的思考默认值与词表。
- 错误分类（`tab_lm_tool_errors`）：无调用、虚假调用、语法、截断、未知工具、模式、值、错误选择、错误计数、执行；脚手架（harness）把哪些错误作为带一次重试的 `Error:` 工具消息返回给模型。
- 工具使用的训练数据：仅当能执行才保留的合成轨迹（trajectory）（三个验证阶段：格式、执行、语义），轨迹混合（单次调用、并行、依赖、弃权、错误恢复）；Toolformer 的自监督插入用一句，Gorilla 的检索感知 API 调用用一句（历史）；当前信号是智能体（agent）强化学习（reinforcement learning）（10.4）与大规模合成轨迹。
- MCP 作为模型与工具服务器之间的协议：带 `initialize`、`tools/list` 与 `tools/call` 的 JSON-RPC 2.0，一个 30 行的服务器与客户端，打印出的 20 条工具描述的词元代价；关于治理的一句：MCP 于 2025 年 12 月连同 AGENTS.md 与 goose 捐赠给 Linux 基金会的 Agentic AI Foundation。
- 按名称、按参数与按执行的准确率，在 BFCL 风格集合上，区间按函数名聚类。
**推导：** 没有作为本节结果的推导；两个小推导带核对单元。Toolformer 的过滤器是带阈值的加权对数似然比：若 min(L(none), L(call text)) 减 L(call and result) 至少达到阈值则保留一次调用，额外基线（baseline）排除仅来自调用文本的增益；在 30 条带种子的算术句子上用 Qwen3-0.6B 核对（正确结果给出正增益，被破坏的给出负增益；带自助法区间的符号比例）。逐轮 SFT 样本恰好等于掩码（mask）全序列损失（loss），当且仅当模板前缀稳定；在一条轨迹上用 Qwen3.5-0.8B 于 fp32 核对（相对相符到 1e-4，两种渲染的词元相等），并表明对 Qwen3-0.6B 失败（词元序列不同，打印损失差距）。
**笔记本：**
1. 问题：在已执行合成轨迹上做 SFT，是否提高留入工具家族上的调用准确率，它对留出家族、BFCL 类别与弃权率做什么？
2. 模型与数据：Qwen3-1.7B，非思考，贪心，至多 256 个新词元，批量 32；工具 `calculator`（带指数与结果大小上限的 AST 白名单）、`python`（10.3 的沙箱（sandbox））与 `search_book`（2.4 的检索器）；每个 BFCL v3 类别 60 项（simple、multiple、parallel、parallel-multiple、irrelevance；id 提交在 `lm-bfcl-subset`，修订钉住，Apache-2.0），加上 100 项留入与 50 项留出合成项，合计约 450；来自 `d2l.make_tool_traces` 在六个训练家族上的 2,000 到 3,000 条已验证轨迹，`convert_currency`、`send_note` 与每一个 BFCL 函数被留出（一个单元断言子集中不出现任何训练函数名）。
3. 微调（fine-tuning）：LoRA 秩 16，alpha 32，暂退法（dropout）0.05，全部线性层，学习率（learning rate）2e-4 余弦带 3% 预热，一轮（epoch），批量 16，长度 768，损失只在目标词元上，随机种子 0 与 1；Qwen3.5-2B 以其原生 XML 格式作为不微调的比较。
4. 核对：`d2l.function_to_schema` 在五个函数上等于 Transformers 的 `get_json_schema`；解析器在两种格式上往返 200 对带种子的（名称，参数）（有文档的反例：含 `</tool_call>` 的参数破坏非贪心匹配）；`d2l.validate_args` 在 200 个随机模式上与 `jsonschema.validate` 一致；计算器在 1,000 个带种子表达式上与 `eval` 一致，并在 10 ms 内拒绝 `__import__('os')` 与 `9**9**9`；`d2l.bfcl_match` 在 200 个输出上与 `bfcl-eval` 至少 98% 一致；`d2l.turn_samples` 的提示与 `d2l.tool_chat` 的推理（inference）提示在 20 条轨迹上逐词元相等。
5. 能经受噪声的主张：留入家族的增益超出配对自助法区间（按函数名聚类），两个种子符号相同；BFCL 类别与留出家族被报告，不断言方向，基座模型重跑一次以暴露 bf16 批量非确定性（预期少数项翻转）。度量：调用准确率、格式有效率、错误计数、每项轮数与词元、一次重试后的修复率。
6. 复用部件：`d2l.generate`、`d2l.BookRetriever.search`（带 `chunk_id, score, rank, text, heading_path, scores` 的 `Hit` NamedTuple）、`d2l.sft_train`、`d2l.paired_bootstrap`、`d2l.EvalResult`。
7. T1 是完整配置；若超预算，把轨迹砍到 2,000，把 BFCL 项砍到每类 40。
**图：** `fig_lm_tool_turn`（工具轮的带注释 Qwen3 渲染：系统提示中的模式、调用块、作为用户轮的结果）；`fig_lm_tc_accuracy`（按类别的分组柱：基座、两个种子的 LoRA、Qwen3.5-2B，95% 区间）（图）；`fig_lm_tc_mcp`（`initialize`、`tools/list`、`tools/call` 的时序图）。表 `tab_lm_tool_formats`、`tab_lm_tool_errors`、`tab_lm_tc_trace_stats`。
**重述 / 前向：** `subsec_il_sft`（SFT 作为行为克隆（behaviour cloning），一句）与 `subsec_il_error_bounds`（跨轮复合误差，一句）；`sec_rl_sequences`（轨迹中工具输出的练习，10.4 接手）；`sec_decoding`（采样不变）。前向：10.2（保证可解析）。
**练习：** 7。推导：为何一种格式需要模式而不只是文法；Toolformer 过滤器中的 min()；作为一轮的并行调用对照作为两轮的依赖调用（轮数）。测量：干扰工具（工具列表增长时的无关准确率）；按三条规则改写一条工具描述；在相同项上 `enable_thinking=True`。核对：手工修复一个前缀不稳定的模板并重跑稳定性单元。开放：书语料的 MCP 服务器，由 Qwen3-8B 用改写查询调用。
**作者笔记：**
- 模型没有工具 API，只有文本约定；模式的词元代价每一轮都要付，返回 50 KB 的工具是上下文（context）缺陷。结果作为用户轮返回，因此结果文本可能被误认为指令（10.5 拥有该攻击）。
- 错误的解析器会静默返回零次调用；`tab_lm_tool_formats` 与 `d2l.parse_tool_calls(fmt=...)` 使选择显式。BFCL 名称含点以及 `dict`、`float`、`tuple` 这类类型；转换成 JSON Schema（`object`、`number`、`array`）。
- 狭窄的工具微调可能提高无关项上的虚假调用率（过度调用）；在准确率旁边报告 `E_SPURIOUS`。贪心解码（decode）隐藏采样方差，不隐藏批量非确定性。
- 参考实现：Transformers `get_json_schema`，以及钉住发行版中若存在的 `tokenizer.parse_response`（否则跳过并打印说明）；vLLM 的 `--enable-auto-tool-choice --tool-call-parser hermes` 作为 Qwen3 的生产解析器，计数它在 450 次生成中读得不同的次数；`bfcl-eval` 用于打分。不要复制 BFCL 排行榜数字；子集分数不可比（采样、提示格式、仅 AST）。
- MCP：钉住规格修订（2026-07-28，于 2026 年 10 月 28 日解析）与 `mcp` 包主版本；若 SDK API 移动，从零的服务器与客户端是回退。治理一句引用 AAIF 公告（一手）；经由描述的工具投毒在这里是一句，是 10.5 的主题。
- 库新增（签名）：`d2l.parse_tool_calls(text, fmt='qwen3', schemas=None) -> (text, list[ToolCall])`；`d2l.ToolRegistry` 带 `.add(fn)`、`.schemas`、`.execute(call) -> str`（验证、运行、截断到 2,000 字符，从不抛出）、`.log`；`d2l.tool_chat(model, tokenizer, messages, registry, fmt='qwen3', max_rounds=4, enable_thinking=False, **sampling)`；`d2l.turn_samples(messages, tools, tokenizer, fmt)`（也是 10.4 的预言机）；`d2l.load_bfcl(category, n=None, seed=0, revision=...)`；`d2l.make_tool_traces(n, seed, families=...)`。BFCL v3 修订可能被 v4（智能体类别）取代；陈述使用 v3 单轮文件，把多轮留给 10.5。
- 撰写时敲定：生产单元使用 `peft` 还是 `d2l.add_lora`；蓝图说不要依赖 `d2l.LoRALinear` 的构造器。细节：蓝图 ch10 §10.1。
**来源：**
- 论文：[Toolformer](https://arxiv.org/abs/2302.04761)（自监督插入；推导的过滤器）；[Gorilla](https://arxiv.org/abs/2305.15334)（检索感知 API 调用；BFCL 的起源）；[ToolACE](https://arxiv.org/abs/2409.00920)（带复杂度分级的已验证合成函数调用数据；轨迹生成器的模型）；[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)（工具使用与思考开关）。
- 代码与文档：[Tool use in chat templates](https://huggingface.co/docs/transformers/chat_extras)（`tools` 参数与 `get_json_schema`）；[Model Context Protocol](https://modelcontextprotocol.io/)（规格）；[Qwen Function Calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html)（解析器约定）；[Gorilla repository](https://github.com/ShishirPatil/gorilla)（`bfcl-eval`）；[BFCL leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) 与 [BFCL v3 multi-turn post](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html)（类别与 AST 打分）；Anthropic，[Donating the Model Context Protocol and establishing the Agentic AI Foundation](https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation)（治理一句）。
- 课程、教程与博客：Anthropic，[Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents)；[Hugging Face MCP Course](https://huggingface.co/learn/mcp-course/unit0/introduction)；[Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/)（工具使用讲义）。
-->
