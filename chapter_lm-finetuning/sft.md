# 监督指令微调（Supervised Instruction Tuning）
:label:`sec_lm_sft`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“7.2 Supervised Instruction Tuning · T1”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md section 7.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 指令微调（instruction tuning）是在序列化对话上的行为克隆（behaviour cloning），损失（loss）只落在助手的词元（token）上，而序列化是模型（model）的一部分。
**开篇：** 基座 Qwen3-0.6B 会用更多问题去续写一个问题。一段对话是带角色标记的一条字符串，一个单元渲染两轮交换，打印每个词元及其标签（label）与掩码（mask），并表明第二轮的训练前缀恰好就是第二轮的推理（inference）提示。悬而未决的问题是好对话从哪里来，7.3 来回答。
**要教的内容：**
- 本部分的模板 `d2l_chatml_v1` 与 `d2l.render_chat` 作为唯一序列化器（内部从不调用 `apply_chat_template`）：角色、生成提示、回合结束对照序列结束，以及词表里已经存在的三个特殊词元（special token）。
- 仅补全掩码：监督助手内容加上 `<|im_end|>`；若监督它后面的换行（模型会发出它并继续），或两者都不监督（模型停不下来），推理时会出什么错；全序列损失是另一个目标，而不是更差的目标。
- 在有效批量上的损失归一化（`num_items` 是全部微批量的监督词元计数，在第一次反向传播之前算好）、均值之均值的偏差，以及按序列的替代方案。
- 用最佳适配递减打包，以及经由 4.1 约定的块对角因果掩码（causal mask）：与 RoPE 的精确性（位置重置是变长计算核（kernel）与无填充路径需要的，不是精确性需要的）、按策略的填充比，以及显式掩码 SDPA 路径省下什么、省不下什么。
- 作为测试的前缀不变量：对每一轮助手，带 `add_generation_prompt=True` 的渲染是下一轮渲染的精确前缀。
**推导：** 归一化恒等式。有 $K$ 个微批量，各含 $n_k$ 个监督词元，$N = \sum_k n_k$，意图中的损失是 $L = \tfrac1N \sum_k \sum_i \ell_{ki}$，而微批量均值的均值是 $L' = \tfrac1K \sum_k \tfrac{1}{n_k} \sum_i \ell_{ki}$；仅当所有 $n_k$ 相等时二者才一致，且 $L'$ 的梯度（gradient）把短微批量的词元过加权 $N / (K n_k)$。最小情形：两个微批量分别为 10 与 90 个词元，此时 $L'$ 把短者的词元加权 5 倍、长者加权 0.56 倍。笔记本在 fp32 下把 `sft_loss(num_items=N)` 对照 $\nabla L$ 核对到 `1e-6`，并打印朴素版本的比值。
**笔记本：**
1. 问题：推理提示是否与训练前缀逐词元相等，损失掩码又改变了什么行为？
2. 模型与数据：Qwen3-0.6B-Base 在 `lm-sft-mix-v0` 上（从 `HuggingFaceTB/smol-smoltalk` 抽样的 40,000 段对话，Apache-2.0，记录随机种子），全量微调（full fine-tuning），学习率（learning rate）1e-5，微批量为 8,000 个打包词元，每个变体约 200 万监督词元（各定到三分钟）。变体：A 本部分模板加仅补全损失；B 同样但用全序列损失；C 训练用 Qwen 出厂模板、推理用 Qwen 默认生成提示；D 变体 A 但不监督 `<|im_end|>`。
3. 核对：14 个夹具对照 `fixtures.json`（单轮、多轮、系统提示、空助手答案、作为文本的 `<|im_end|>`、截断、连续两轮用户、unicode、以换行开头与结尾的内容、类似 BOS 的字符串、生成提示情形，以及笔记本里的三个）；200 段验证对话上的前缀性质；按角色的监督词元计数；打包对照未打包 logit 在 `1e-4` 之内，泄漏在 `1e-2` 以上；`render_chat` 在每个夹具上等于 `tokenizer.apply_chat_template(..., chat_template=CHATML_V1, tokenize=True)`；关闭打乱的 TRL `SFTTrainer` 复现第 0 步损失，相对误差在 `1e-3` 之内。
4. 能经受噪声的主张：变体 C 的首词元损失与格式遵循差于 A（它的模板期望一个渲染从未展示过的思考块）；变体 D 在 512 个新词元内的回合结束率偏低；B 对照 A 连同其在 2,000 段验证对话与 300 次补全上的配对区间一并报告，不断言方向。
5. 复用：`d2l.PackedStream` 的约定（4.1）、`d2l.chunked_lm_loss`、在 200 道 GSM8K 题上的 `d2l.EvalSuite` 以测保持。本节末尾托管 A7 第 1 部分。
**图：** `fig_lm_sft_mask`（两轮对话作为词元、标签与掩码）；`fig_lm_sft_arms`（图：四个变体在助手词元上的验证损失、回合结束率与平均长度）；`fig_lm_sft_fill`（图：三种行长下无打包、分桶与最佳适配的填充比）。
**重述 / 前向：** `subsec_il_sft`（上下文是状态，下一词元是动作，精选回答是专家演示；交叉熵（cross-entropy）就是行为克隆）；4.1 的文档掩码与按词元加权的损失；3.6 的保留特殊 id（参考模型的模板使用 id 2 和 3）。前向：10.1（工具调用作为同一模板里的第四个角色）。
**练习：** 6 到 8。推导：由提示与补全长度分布得到的承载损失的比例；按序列归一化下一个词元的梯度权重。测量：缺失回合结束词元对停止率的影响；用参考模型分词器（tokenizer）的跨分词器边缘情形。开放：对长对话较后轮次加权。
**作者笔记：**
- 模板已决定（ch07 §7.2，2026-10-29），正文用一段给出四个理由：Qwen 的模板只在最后一轮用户之后渲染思考块，因此它的训练渲染不是其推理前缀的延伸；三个特殊词元已在 151,936 行的词表里，因此不必改大小；Jinja 比较字符串，因此对参考模型也成立；停止 id 属于 `generation_config.json`。钉住修订并打印模板哈希；TRL 会为已知家族打补丁模板（`assistant_only_loss=True` 需要 `{% generation %}` 标记），因此训练模板可能与检查点（checkpoint）的不同，笔记本在夹具上对词元 id 做差分。
- 静默损坏：把提示与补全分开分词（BPE 会跨边界合并 `\n`）；监督 `<|im_end|>` 之后的换行或角色头；用 `<|endoftext|>` 填充却把它当作 EOS；打包时不加掩码，或把每段第一个标签留着不掩（必须是 `-100`）；按微批量取均值。
- 基座模型里训练不足的 `<|im_start|>` 与 `<|im_end|>` 嵌入（embedding）是测得的风险；回退（均值嵌入加噪声）作为配方的一部分报告。
- 参考实现：TRL `SFTTrainer`（`completion_only_loss` 或 `assistant_only_loss`，`packing=True` 且 `packing_strategy` 属于 {bfd, bfd_split, wrapped}，`padding_free` 仅配 flash-attn），20 步、`shuffle_dataset=False`、批量 1、累积 4；然后 `packing=True`，报告 TRL 的按行归一化是否与 `sft_loss(num_items)` 相符（待测）。
- 检查点 `lm-sft-qwen3-0p6b` 在 `lm-sft-mix-v0` 上训练；`lm-sft-qwen3-0p6b-v1` 在 7.3 的精选混合上训练，契约相同。第 8 章可以用其中任一个。
- 不要重教：行为克隆与复合误差（`sec_imitation`）、文档掩码（4.1）、BPE 分词器与特殊词元（`sec_text-sequence`）。此处新的：作为接口的模板、掩码、归一化、前缀测试。
- 蓝图：ch07 §7.2（带签名的导出、D1 到 D3、四个变体、计算核表 `tab_lm_sft_kernels`、夹具）以及本章的 A7 第 1 部分与契约块。
**来源：**
- 论文：[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)（监督微调作为第一阶段）；[Tulu 3](https://arxiv.org/abs/2411.15124)（一份完整的开放 SFT 配方及其序列化）；[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)（对话模板、思考模式，以及基座与后训练配对）。
- 代码与文档：[Hugging Face chat templates](https://huggingface.co/docs/transformers/chat_templating)（序列化契约）；[TRL SFT trainer](https://huggingface.co/docs/trl/sft_trainer)（预言机的掩码与打包选项）；[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)（对话集）。
- 课程、教程与博客：[Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1)（库优先的 SFT 路径）；[CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment)（词元级（token-level）掩码作为评分核对）；[FlexAttention blog](https://pytorch.org/blog/flexattention/)（打包掩码计算核路径）。
-->
