# 微调（Fine-Tuning）
:label:`chap_lm_finetuning`

读者已经有一个会续写文本的预训练（pretraining）模型（model），以及一项它本该改去做的任务：遵循一条指令（instruction），守住一种格式，在答案写完时停下，给一条消息分类。在几千个样例上改动一部分权重（weight），是最老的一条路；剩下的问题是：哪些权重可以动、以何种精度（precision）、在哪些样例上，以及它们移动时基座模型忘掉了什么。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 7 Fine-Tuning”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_finetuning` · 7 节 · T1 到 T3（每个 T2 与 T3 笔记本都带一个 T1 开关）。
**钩子：** 读者已经有一个会续写文本的预训练模型，以及一项它本该改去做的任务：遵循一条指令，守住一种格式，在答案写完时停下，给一条消息分类。在几千个样例上改动一部分权重，是最老的一条路；剩下的问题是：哪些权重可以动、以何种精度、在哪些样例上，以及它们移动时基座模型忘掉了什么。
**路线：** 模型该动多少，每个解冻块在内存与遗忘上各付出什么代价（7.1）？一段对话如何变成一个训练样例，使其训练前缀与推理（inference）提示逐词元（token）相等（7.2）？在固定词元预算下，什么使一个样例值得拿来训练（7.3）？为什么秩为 8 的更新能做大部分工作，它又如何缩放、合并，并与其近亲比较（7.4）？冻结权重能否以四比特存放，而适配器（adapter）以十六比特训练（7.5）？同一套配方如何到达一个八块图形处理器（graphics processing unit, GPU）的节点，工具链又改变了其中什么（7.6）？两个适配器能否相加，什么使这个和不会遗忘（7.7）？
**范围之外：** 基于奖励（reward）的训练是第 8 章（`chap_lm_rl`）；为新事实做检索是 2.5（`sec_lm_rag`）；同策略蒸馏（on-policy distillation）是 9.2；钉版本、许可证与工具链全景是 `sec_software_ecosystem`；分片（sharding）训练本身是 6.2（`sec_lm_fsdp`），7.6 会运行它而不再推导；面向推理的量化（quantization）（激活、校准（calibration）、离群值、旋转、计算核（kernel））是第 11 章与 12.1，而 7.5 拥有本部分复用的权重量化器。冻结（`subsec_freezing`）、每参数 16 字节的账本（`sec_memory_precision`、`subsec_adamw-memory`）、调度（`sec_scheduler`）、作为行为克隆（behaviour cloning）的 SFT（`subsec_il_sft`），以及秩为 $r$ 的参数计数（`subsec_mdl-low-rank-updates`），各用一句话重述。
**作者笔记：**
- *运行模型。* 本章在 Qwen3 稠密（dense）阶梯上工作，经由 `d2l.load_hf`（Apache-2.0，修订已钉住）：每个 T1 笔记本用 `Qwen/Qwen3-0.6B-Base`（596,049,920 个参数；28 层，隐藏大小 1,024，16 个查询头与 8 个键值头，维度 128，SwiGLU 3,072，词表 151,936，绑定头）；7.1 的 T2 与 7.5 的比较用 `Qwen/Qwen3-1.7B-Base`（1,720,574,976；隐藏大小 2,048，SwiGLU 6,144，绑定）；QLoRA 的头条在 15 GiB 之内用 `Qwen/Qwen3-8B-Base`（8,190,735,360；36 层，隐藏大小 4,096，未绑定）；7.6 的节点规模目标是 `Qwen/Qwen3.8-27B`（Apache-2.0；Gated DeltaNet 与注意力（attention）的混合模型，与本部分评判模型同一套权重），若混合模型的计算核在 FSDP2 下失败，则回退到 `Qwen/Qwen3-32B`（32,762,123,264，稠密）。后训练（post-training）过的 `Qwen/Qwen3-0.6B`、`Qwen3-1.7B` 与 `Qwen3-8B` 是上限；`Qwen3-1.7B` 也是 7.3 的 Magpie 生成器。7.3 的打分器是 `Qwen/Qwen3.5-2B`；各处的评判模型都是 1.5 之后本部分的评判模型，即 RedHat 的 W4A16 构建里的 Qwen3.8-27B（`RedHatAI/Qwen3.8-27B-INT4`），仅文本、非思考、由 vLLM 在一整张 24 GB 卡上服务，内存更少的读者则以 OpenRouter 上的 bf16 权重（`qwen/qwen3.8-27b`）为回退。本书自己的检查点（checkpoint）（`d2l.load_qwen3`，1.2）是读者亲手搭的模型上 LoRA 与 QLoRA 的对等预言机；参考模型（`d2l.load_reference_model`，4.2）是 7.2 跨分词器（tokenizer）边缘情形以及 7.7 不兼容合并例子里的非 Qwen 模型；本书语料与 `d2l.book_qa`（2.4、2.5）是 7.7 练习的新知识任务。保持套件是第 1 章的（`d2l.EvalSuite(['arc_challenge', 'gsm8k', 'mmlu_pro'], n=500, seed=0)`）。
- *对话模板。* 7.2 定义本部分的模板 `d2l_chatml_v1`（2026-10-29 决定，蓝图 ch07 §7.2 风险）：ChatML 如 Qwen 所用，每条消息渲染为 `<|im_start|>{role}\n{content}<|im_end|>\n`，生成提示恰好是 `<|im_start|>assistant\n`，没有 `<think>` 块，没有默认系统提示；`<|im_end|>`（id 151645）是回合结束与停止，`<|endoftext|>`（151643）是填充与打包分隔符，`<|im_start|>` 是 151644；`generation_config.json` 携带 `eos_token_id=[151645, 151643]` 与 `pad_token_id=151643`。损失掩码（mask）只监督助手内容加上收尾的 `<|im_end|>`，别的都不监督（不监督角色头，不监督 `<|im_end|>` 之后的换行，不监督任何用户或系统词元）。同一份 Jinja 对参考模型也成立，那里两个角色词元的 id 是 2 和 3。第 8 章用它渲染每一对与每一次推演（rollout）；一次运行从不混用模板。
- *库导出（`#@save`，仅 PyTorch）。* 7.1：`d2l.ft_memory`（内存账本；7.4、7.5 与 7.6 增加参数，从不改默认值）、`d2l.freeze_until`、`d2l.layerwise_lr_groups`、`d2l.LastTokenClassifier`。7.2：`d2l.CHATML_V1`、`d2l.render_chat`、`d2l.sft_loss`、`d2l.pack_examples`、`d2l.block_causal_mask`、`d2l.completion_logprobs`、`d2l.sft_collate`、`d2l.sft_train`（没有训练器类；一个 `loss_fn(model, batch, num_items)` 钩子（hook），9.1 用蒸馏损失填它）。7.3：`d2l.ngram_contamination`、`d2l.llm_rating`、`d2l.select_diverse`、`d2l.budget_subset`、`d2l.length_matched_sample`、`d2l.magpie_sample`。7.4：`d2l.LoRALinear`（保留名）、`d2l.add_lora`（别名 `d2l.apply_lora`）、`d2l.LORA_TARGETS`、`d2l.lora_param_groups`、`d2l.merge_lora`、`d2l.unmerge_lora`、`d2l.lora_state_dict`、`d2l.load_lora_state_dict`、`d2l.lora_disabled`，以及来自合并变体的 `d2l.pissa_init`、`d2l.DoRALinear`、`d2l.peft_param_table`。7.5：`d2l.quantize_blockwise`、`d2l.quantize_nf4`、`d2l.dequantize`（保留名）、`d2l.QTensor`、`d2l.NF4_CODEBOOK`、`d2l.quantize_codebook`、`d2l.QuantLinear`、`d2l.quantize_model`、`d2l.loftq_init`、`d2l.quant_error_report`。7.6：`d2l.fixed_batches`、`d2l.copy_lora_weights`、`d2l.compare_loss_traces`、`d2l.defaults_table`、`d2l.throughput`、`d2l.min_gpus`、`d2l.train_flops`、`d2l.fsdp_comm_time`、`d2l.parse_launch_logs`。7.7：`d2l.task_vector`、`d2l.merge_task_arithmetic`、`d2l.merge_ties`、`d2l.dare`、`d2l.slerp`、`d2l.merge_slerp`、`d2l.compose_lora`、`d2l.interference_stats`。导入：`d2l.chunked_lm_loss`（4.1）、`d2l.flops_per_token` 与 `d2l.mfu`（4.2）、`d2l.fake_quant_fp4`（4.3）、`d2l.near_dedup`（3.3）、`d2l.launch`（6.1）、`d2l.fsdp_wrap` 与 `d2l.fsdp_train_step`（6.2）、`d2l.chip_specs`（5.1）、`d2l.safetensors_header`（1.1）。
- *已提交工件（`DATA_HUB`）。* `lm-ch07-banking77-runs`（7.1）；`lm-ch07-sft-fixtures`、`lm-sft-mix-v0`、`lm-sft-qwen3-0p6b`（7.2；第 8 章与 A7 消费的检查点）；`lm-ch07-instr-pool`、`lm-ch07-decontam-report`、`lm-ch07-magpie-qwen3-1p7b`、`lm-sft-mix-v1`、`lm-sft-qwen3-0p6b-v1`（7.3）；`lm-ch07-lora-sweeps`、`lm-lora-r1-demo`（7.4；后者是 13.9（服务多个适配器）的输入）；`lm-ch07-quant-errors`、`lm-ch07-qlora-runs`（7.5）；`lm-ch07-toolchain-configs`、`lm-ch07-toolchain-logs`、`lm-ch07-fsdp-27b-logs`、`lm-ch07-fsdp-ledger`（7.6，后两项来自 T3 作业）；`lm-ch07-merge-adapters`、`lm-ch07-merge-evals`（7.7）。交给第 8 章的契约（蓝图 ch07 “Contract”）有约束力：模板、特殊词元（special token）、掩码、带 `train`、`val`（2,000 段对话）以及至少 20,000 条互不相交的首轮提示（带参考答案）的 `prompt_pool` 的 `lm-sft-mix-v1` JSONL、检查点布局（`Qwen3ForCausalLM` 布局的 bf16 safetensors，若用了 LoRA 则已合并，并带模板、`train_config.yaml`、`train_log.jsonl` 以及携带逐项保持数组的 `eval.json`），以及第 8 章导入的六个工具。第 8 章不得假定推理、工具使用、打包或 LoRA。
- *作业。* 本章在 7.2 末尾托管 A7 第 1 部分（`sec_lm_a7_sft`，T1，8 到 12 学生小时）：`render_chat` 对照 14 个黄金夹具，200 段验证对话上的前缀不变量，按计数的掩码覆盖，累积下的损失归一化在 `1e-6` 之内，打包等价在 `1e-4` 之内且未掩码泄漏在 `1e-2` 以上被检出，围绕三次教员运行中位数的验证损失带（从不窄于 0.05 奈特（nat）），500 次贪心补全上至少 98% 的回合结束率，保持落在配对自助法半宽之内，以及能用 `d2l.load_hf` 加载的检查点。词元预算（默认 800 万监督词元，校准到 15 分钟）是杠杆；允许一条 200 万词元的快速路径，带宽更宽。
- *计算。* T1 是一块 16 GB GPU、15 GiB：0.6B 模型按每参数 16 字节是 9.5 GB，尚未计入激活，因此 T1 的全量微调使用序列 512、微批量 4、fp32 主权重（master weight）与激活检查点（activation checkpointing），或 8 位 AdamW 臂；LoRA 笔记本在 bf16 基座与 fp32 适配器下能放下。T2（7.1）是一块 A100 40 GB（约 38 GiB 可用）：1.7B 全量微调需要 27.5 GB 静态内存，剩下 13.3 GB，因此损失分块，微批量为 32 行、每行 128 词元。T3（7.6）是一个 8× A100 40 GB 节点，每次发布跑一次。本书环境是 Python 3.12 上的 `torch==2.15.0`，PEFT 与 TRL 一起钉住（2026-10-29 决定）；Unsloth 与 Axolotl 把 `torch` 上限压在 2.15 以下，torchtune 钉住 `torchdata`，因此那些工具链从已提交脚本在各自环境里运行，并从日志读取。`flash-attn` 轮子可能对不上钉住的版本；带显式掩码的 SDPA，然后是 FlexAttention，是回退。
- *跨章一致性。* `d2l.chunked_lm_loss` 属于 4.1，只导入、从不重定义；`d2l.sft_loss` 除以整个有效批量的监督词元计数，在第一次反向传播之前算好，并在 DDP 下全归约（allreduce）；LoRA 默认缩放是 $\alpha / r$（PEFT 的；2026-10-29 决定），`rslora=True` 作为选项；`QTensor` 布局（码沿 `in_features` 打包，偶数元素在高半字节，沿最后一轴每 64 个一块一个缩放）是第 11 章与第 12 章读取的契约；保持套件的任务 id 来自 `d2l.EVAL_TASKS`；`d2l.paired_bootstrap` 返回一个 `BootstrapResult`（`.mean`、`.ci`）。
**教学来源：**
- [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)（Thinking Machines）：LoRA 对照全量微调的实验协议（含 MLP 的全部层、学习率比、大数据集上的容量限制、低秩对强化学习足够）；7.4 的扫描设计把它的数字当作本书模型与数据上的假设。
- [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)（Sebastian Raschka）：秩与 alpha 实验，带随机种子方差的告诫；7.4 的练习。
- [Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1)：TRL 里最温和的 SFT 与 LoRA 路径，给需要库优先上手的读者（7.2、7.6）。
- [PEFT documentation](https://huggingface.co/docs/peft/index)、其 [LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora) 与 [quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)：7.4 到 7.6 的配置参考与预言机。
- [FSDP-QLoRA](https://www.answer.ai/posts/2024-03-06-fsdp-qlora.html)（Answer.AI）：让量化冻结权重能够分片的工程记述；7.6 以及 7.5 的内存故事。
- [Hugging Face chat templating](https://huggingface.co/docs/transformers/chat_templating) 与 [alignment handbook](https://github.com/huggingface/alignment-handbook)：7.2 的序列化契约，以及 7.6 作为配置文件的配方。
- [Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes)：7.5 的 NF4 与双重量化的实践者记述。
- [torchtune](https://github.com/pytorch/torchtune)：可读的单设备与分布式配方；其 README 写明已不再积极维护（2026-10-28 核对），因此作为冻结、钉住的参考来引用。
- [Tinker](https://thinkingmachines.ai/tinker/)（Thinking Machines）：面向大于一个节点的模型的托管训练器，在 7.6 引用、不运行。
- [Stanford CS336](https://cs336.stanford.edu/) 及 [assignment 5](https://github.com/stanford-cs336/assignment5-alignment)、[CS224N Winter 2026](https://web.stanford.edu/class/cs224n/) 与 [CMU 11-711 Spring 2026](https://cmu-l3.github.io/anlp-spring2026)：本章所服务的 SFT 作业模式，以及微调与 PEFT 讲义。
**延伸阅读：** 无。
-->

```toc
:maxdepth: 2

full-finetuning
sft
instruction-data
lora
qlora
ft-multi-gpu
merging
```
