# 结构化输出与约束解码（Structured Outputs and Constrained Decoding）
:label:`sec_lm_structured_outputs`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“10.2 Structured Outputs and Constrained Decoding · T0”）。
蓝图：docs/llm/blueprints/ch10_agents.md section 10.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 字符上的文法变成词元（token）上的自动机，用它掩码（mask）logit 保证得到可解析字符串，并以可精确计算的方式改变分布。
**开篇：** 10.1 的一些调用无法解析：Qwen3-0.6B 在计算器提示上温度 0.7 的 100 个无约束样本，打印解析失败率与模式违反率（少数，不是零）。读者想要一个不能发出无效字符串的解码器（decoder）。悬而未决的问题：保证的代价是什么，在时间上，以及在模型（model）本来会说的内容上？
**要教的内容：**
- 作为正则语言的 JSON 模式（必选键在前，可选键作为组，空白策略为无、单个或任意），以及作为由导数构建的字节级自动机的正则语言；若词元的字节串到达活状态则该词元在该状态被允许，轮次结束词元恰好在状态为终态时被允许。
- 跨越若干转移或在字符串中途结束的词元：词元自动机经由字典树行走为每个词元跟踪一个状态；非规范分词被允许，因为自动机约束的是字符串而不是分词；logit 有 151,936 列而分词器（tokenizer）有 151,669 个 id，因此填充 id 始终被掩码。
- 掩码不是条件化：逐词元重新归一化产生 p(y)/prod Z(prefix)，真正的条件是 p(y)/p(L)，二者仅当归一化因子的乘积在语言上恒定时一致；它们之间的 KL 有闭式，以及在 T 个约束步上的界 T log(1/(1 减 lambda))。
- 触发文法（直到 `<tool_call>` 之前是自由文本）、在温度与 top-p 之前掩码、用一段讲跳跃前进解码；“有效语法不是正确答案”，以及在思考之后约束（文法在思考块关闭时开始）。
**推导：** 从字符自动机得到词元自动机（接受被保持；词表中有全部 256 个单字节时，没有活状态变成死状态），以及掩码采样产生的分布。最小情形：语言 {ax, by}，p(a) 0.5，p(b) 0.4，p(other) 0.1，p(x given a) 0.01，p(y given b) 0.9。则 p(ax) 为 0.005，p(by) 0.36，p(L) 0.365，真正的条件为 0.0137 与 0.9863；归一化因子在第一步为 0.9，在第二步为 0.01 或 0.9，因此掩码采样给出 0.5556 与 0.4444，ax 的比率为 40.56，by 为 0.45，KL 为 1.7028 奈特（nat）。精确修正按从该前缀完成语言的概率给每个词元加权，一般不可行。词表 {a, ab} 与语言 {ab} 的情形是词元跨越两次转移的一词元说明，最先出现。
**笔记本：**
1. 问题：感知分词器的掩码器能否在 100% 解析率下保持 10.1 的调用准确率（accuracy），空白策略与触发对准确率、虚假调用与时间做什么？
2. 模型与数据：CPU 上的 Qwen3-0.6B（T1 上 `--gpu` 背后的 Qwen3-1.7B，项数加倍），非思考，贪心；来自 `lm-bfcl-subset` 的 simple、multiple、parallel 与 irrelevance 每个 BFCL 类别 30 项（120 项）；经由 `d2l.tool_call_regex` 的 10.1 模式。
3. 臂：无约束；带单个空白的强制调用；触发文法；无空白的强制调用。
4. 核对：正则引擎对照 `re.fullmatch`，10 个模式乘 200 个字符串；`d2l.schema_to_regex` 在 8 个模式上（100 个有效实例匹配，100 个变异实例使正则与 `d2l.validate_args` 都失败）；词元自动机对照 `re`，在 10 个模式乘 200 条随机词元路径的解码字符串上，且没有掩码为空的可达状态；玩具分布单元复现 1.7028 奈特，200,000 个样本与掩码分布相符，落在 3 个标准误之内；与 XGrammar 的逐掩码比较，50 次补全乘 10 个模式（ASCII 模式上相同，其余每一处差异都被解释：结束词元、特殊词元（special token）、部分 UTF-8、空白）；真实模型单元用 `d2l.exact_masked_distribution` 枚举 12 到 20 个多词元城市名的有限答案集，并报告 KL、最大比率以及非规范分词上的质量。
5. 能经受噪声的主张：约束臂的模式有效性按构造为 100%（断言）；强制臂在每一个无关项上调用，触发臂不调用；准确率效应带配对区间报告（按函数名聚类，贪心因此无采样噪声），不断言方向。40 道题的旁路探针比较自由形式推理（reasoning）然后 `Answer: N`、约束的 `{"answer": N}`，以及约束的 `{"reasoning": ..., "answer": N}`（除非区间排除零，否则不作主张）。
6. 复用部件：来自 `sec_decoding` 的 `sample_next`，其 logit 步被替换，10.1 的 `load_bfcl`、`bfcl_match`、`parse_tool_calls`、`validate_args`、`classify_call`、`d2l.paired_bootstrap`。
7. T0 是完整配置；没有已提交工件（打印掩码缓存计时表，不存储）。
**图：** `fig_lm_token_automaton`（`-?(0|[1-9][0-9]*)` 的导数自动机，叠加词元边）；`fig_lm_so_distortion`（玩具柱以及真实模型上掩码对照条件概率的散点，对数轴）（图）；`fig_lm_so_headline`（按臂的模式有效性、准确率与虚假调用；两种空白策略的对数归一化因子之和的直方图）（图）。表 `tab_lm_so_engines`（测得的每步掩码秒数）、`tab_lm_so_patterns`（整数、五词枚举、ISO 日期、计算器调用的状态计数）。
**重述 / 前向：** `sec_decoding`（贪心、温度、top-k、top-p 与 min-p 不变；只替换 logit 步）；`sec_text-sequence`（字节级 BPE 用一段；特殊词元是单个符号）。前向：无。
**练习：** 7。推导：结束词元何时被允许（可空状态）；玩具的完成权重（0.01 与 0.9）以及它们给出的精确条件；T 为 20、lambda 为 0.05 时的 KL 界（约 1.03 奈特，大于 ln 2）。测量：相同项上的三种空白策略；Qwen3-1.7B 上 n 为 200 的推理顺序探针。核对：`calc` 状态中允许的词元集。开放：严格 UTF-8、`$ref` 与递归、跳跃前进解码。
**作者笔记：**
- 在温度与 top-p 之前掩码，从不在之后。有效性只在终态成立：被 `max_new_tokens` 切断的生成是有效前缀，不是有效输出（检查 `is_final`）。大于等于 0x80 的字节被自由接纳，因此输出可能是无效 UTF-8（开放练习）。解码部分 UTF-8 词元并不给出其字节；在字节上工作。
- `ws='any'` 可以永远发出空白；给它加界。属性顺序与模型习惯不同的模式会强迫低概率词元；不能表达“不要调用”的文法会使模型幻觉出一次调用（触发臂为此存在）。
- 参考实现：XGrammar（`TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size)`、`GrammarCompiler`、`compile_regex`、`compile_json_schema(..., any_whitespace=False)`、`GrammarMatcher`、位掩码函数；API 截至 0.1 到 0.2，在钉住发行版中核实）；Outlines（`outlines.from_transformers`）；仅当已安装时用 `llguidance`；vLLM `structured_outputs` 用于服务（serving）。钉住版本，冒烟测试第一次位掩码填充，若生产单元损坏则保留 `re` 预言机。XGrammar 支持回滚，这正是推测验证所需（12.4）。
- 性能回退：若纯 Python 字典树行走每状态超过 1 s，只预计算访问过的状态，把头条限制在 10.1 的工具，并按模式与分词器修订把掩码缓存到磁盘；若 120 项在 CPU 上超过 10 分钟，砍到每类 20 或要求 `--gpu`；精确枚举封顶 500 条路径。
- 库新增：`d2l.parse_regex(pattern) -> Node`（字面量、转义、字符类、组、交替、重复，以及特殊符号的 `@{<tool_call>}` 词元）；`d2l.schema_to_regex(schema, ws='single')`；`d2l.tool_call_regex(tools, fmt='qwen3', max_calls=3)`；`d2l.TokenFSM(pattern, tokenizer, vocab_size, trigger=None)` 带 `.start`、`.mask(state)`、`.step(state, token_id)`、`.is_final(state)`、`.n_states`、`.stats`；`d2l.constrained_generate(model, tokenizer, prompt_ids, fsm, max_new_tokens, temperature=0.0, top_p=1.0, seed=0)`（键值缓存（key–value cache, KV cache），记录每步 log Z）；`d2l.enumerate_paths`、`d2l.exact_masked_distribution`。Qwen3.5 的 XML 格式留给练习。细节：蓝图 ch10 §10.2。
**来源：**
- 论文：[Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)（Outlines；索引设计）；[XGrammar](https://arxiv.org/abs/2411.15100)（下推自动机与词元掩码缓存）；[Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047)（恰好是推导的失真以及一种近似修正）；[Guiding LLMs The Right Way](https://arxiv.org/abs/2403.06988)（子词不对齐、最小侵入）；[Let Me Speak Freely?](https://arxiv.org/abs/2408.02442)（格式限制与推理；旁路探针）；[SGLang](https://arxiv.org/abs/2312.07104)（服务运行时中的压缩自动机与跳跃前进解码）。
- 代码与文档：[outlines](https://github.com/dottxt-ai/outlines) 及其[文档](https://dottxt-ai.github.io/outlines/latest/)；[XGrammar](https://github.com/mlc-ai/xgrammar) 及其[文档](https://xgrammar.mlc.ai/docs/)；[vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/)；[llguidance](https://github.com/guidance-ai/llguidance) 与 [guidance](https://github.com/guidance-ai/guidance)。
- 课程、教程与博客：[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（解码算法讲义，约束解码）；[Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit0/introduction)（实践中的结构化工具参数）。
-->
