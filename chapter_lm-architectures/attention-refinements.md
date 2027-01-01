# Softmax 注意力细化（Softmax Attention Refinements）
:label:`sec_lm_attention_refinements`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“14.4 Softmax Attention Refinements · T2”）。
蓝图：docs/llm/blueprints/ch14_architectures.md section 14.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 一个 softmax 头必须把质量放到某处，而对它不需要的质量的每一种修补（一个注意力汇聚（attention sink）、一个门、一个窗口、部分或缺失的位置）都交换某种可在小规模上测量的东西。
**开篇：** Qwen3-0.6B 的大多数头把三分之一到一半的质量倒在第一个词元（token）上；Gemma 4 E2B 在其大多数层只看见 512 个词元，却在 128K 上下文（context）上工作。具体例子是开篇探针：在同一段 2K 词元段落上，Qwen3-1.7B、Qwen3.5-2B 与 Gemma 4 E2B 的首词元质量、最大相对中位数残差幅度以及近零门值的占比，并声明已发布模型之间的差异是指针，不是消融（ablation）。开放问题：一旦模型从一开始就带着某种修补训练，这些修补中哪些仍然要紧？
**要教的内容：**
- 汇聚：一个没有可注意对象的头不能输出零，因为输出落在值（value）的凸包（convex hull）中，因此它把质量停在一个值几乎为零的词元上；巨大激活（massive activations）是机制；一个学到的汇聚 logit（sink logit）（gpt-oss）恰好是一个额外的键（key），logit 为 s、值为零，输出是标准输出乘以 sigma(LSE 减 s)。
- 门：注意力（attention）输出上的逐元素 sigmoid 门（Qwen3.5 加倍的 `q_proj`，8 个宽度 256 的头）让一个头无需汇聚就能发出零，并每层增加 H d_h d 个参数（parameter）；T0 玩具展示基线（baseline）在集中、门在铺开、汇聚在使用其列。
- 位置：部分旋转位置编码（partial rotary position embedding, partial RoPE）（旋转头通道的前一部分；静态对是那些波长超过上下文的对，Qwen3.5-2B 在 theta 1e7 与 262,144 下 32 对中的 10 对）以及交错的 NoPE 层（SmolLM3-3B 在每第四层去掉旋转），超出训练长度，用不带缩放的纯外推测量（从而使测量针对架构（architecture），而不是针对 YaRN，后者属于 4.5）。
- 作为键值旋钮的局部–全局布局：全局层占比 f_g 与窗口 w 下，缓存为 2 H_kv d_h b L (f_g n 加 (1 减 f_g) min(n, w))；Gemma 4 的窗口 512（E2B、E4B）与 1,024（12B、26B-A4B、31B），比率从 `layer_types` 读取；gpt-oss 交替的 128 词元窗口（每词元 36,864 增长字节对照 4.7 MB 有界）。逐层嵌入（per-layer embeddings）（Gemma 4 E 模型）用一段：一张逐层输入表，用内存而不是浮点运算（FLOP）买容量。差分注意力（differential attention）用一句。
**推导：** 一个学到的汇聚 logit s 等于一个 logit 为 s、值为零的额外键（`eq_lm_sink_equiv`）；汇聚裕度：一个值为零的键，其 logit 至少超过其余 ln(nV 除以 epsilon)，把输出范数（norm）界在 epsilon（`eq_lm_sink_margin`），而无汇聚时的最小输出范数是原点到值的凸包的距离（`eq_lm_sink_hull`）。最小情形：logit (2, 1, 0) 且汇聚在 3，三个标准权重（weight）被 sigma(LSE 减 3) 缩放。核对单元：`d2l.attention_with_sink` 对照拼接 softmax（精确）以及对照 sigma(LSE 减 s) 乘 SDPA（1e-6）；对 n 等于 2^k、k 从 1 到 14 二分裕度，在 ln n 上斜率为 1；五种已发布配置上部分旋转静态对计数对照穷举（精确整数）。
**笔记本：**
1. 问题：当模型从一开始就带着它们训练时，学到的汇聚、门控输出以及带 NoPE 层的部分 RoPE，各自在损失（loss）、首词元质量、最大激活与长度泛化上改变什么？
2. 模型与数据：参考模型规模（138M）上的四个实验臂（arm）：基线（分组查询注意力（grouped-query attention, GQA）、完整 RoPE、查询–键归一化（query–key normalization, QK-norm））、汇聚、sigmoid 门、0.25 的部分 RoPE 且每第四层为 NoPE；相同词元，四个臂都用种子 0，基线再用种子 1 与 2 测量 sigma；一块 A100 上每次运行约 30 分钟（约 3.5 小时）。
3. 度量：`lm-fwedu-val` 上的验证损失；从查询 64 看位置 0 上的注意力质量；最大相对中位数残差幅度；在 `d2l.repeat_copy_task` 上对照回看 {L/4, L/2, L, 2L, 4L} 的复制准确率（accuracy）；超出 L 的位置上的损失对照 L 之内；吞吐；参数。
4. 核对：小配置上 `RefinedAttention(sink=True)` 对照 Transformers 的 `GptOssAttention`（1e-5）；`RefinedAttention(gate='sigmoid')` 对照 `Qwen3_5Attention` 的字面转录（1e-5）；部分 RoPE 对照 `modeling_qwen3_5.py` 的 `apply_rotary_pos_emb`（1e-6）；交错对照对半分布局在一次置换之内精确；窗口掩码（mask）对照 `sec_windowed-linear-attention` 的带状掩码；参数计数对照 `config_stats`。
5. 能经受噪声的主张：汇聚臂与门臂中首词元质量下降超出噪声；两个 sigma 之内的损失打平是预期结果，并连同其诊断报告为打平；超出 L 的复制准确率按臂报告，并对 64 条评估序列做自助法；用 L 处的损失换来的 4L 处增益被点名为权衡。
6. 复用部件：`d2l.train_lm_steps`（14.2）、`d2l.load_reference_model`、`d2l.load_hf`、`d2l.GQAAttention`、`d2l.rope`、`d2l.config_stats`、`d2l.paired_bootstrap`。
7. T1 缩减：宽度 256、6 块、上下文 256 的 `d2l.GPT`，每个变体三个种子（12 次约一分钟的运行），外推到 1,024；已发布模型探针在 2K 即时注意力下放入 12 GiB。工件 `lm-arch-refine-logs`。
**图：** `fig_lm_sink_gate`（带汇聚词元对照输出门的一个头的质量，以及裕度背后的凸包图景）；`fig_lm_attn_variants`（按臂的损失、汇聚质量、残差幅度与复制准确率）（图）；`fig_lm_attn_layouts`（局部–全局比率与窗口下缓存字节对照上下文，标出 Gemma 4 与 gpt-oss）（图）。表 `tab_lm_attn_released`、`tab_lm_attn_positions`（Qwen3-8B、Qwen3.5-2B、GLM-4.5、gpt-oss-120b、K3 的 theta、旋转通道与静态对）。
**重述 / 前向：** `sec_what-attention-computes` 与 `subsec_kv-cache-sinks`（汇聚现象与 GPT-2 的首词元质量，带 0、1 或 4 个汇聚的滑动窗口（sliding window）；各用一句话重述，不重复）；Transformer 延伸阅读中学到的汇聚与门控注意力段落（点名）；`sec_positional-information`（RoPE、线性偏置注意力（Attention with Linear Biases, ALiBi）、NoPE 以及在 L 训练、在 4L 测试的协议；YaRN 属于 4.5）；`sec_windowed-linear-attention`（`subsec_attn-receptive-field`，窗口掩码）；`sec_transformer-block`（QK-norm）；4.2 的 logit 增长。前向：无。
**练习：** 8。推导：比率 r 与窗口 w 的每词元缓存字节，以及 gpt-oss-120b 在 n 131,072 处（4.83 GB 增长对照 9.66 GB 全全局；4.72 MB 有界）；作为门 sigma(LSE 减 s) 的汇聚；2^20 个键处的裕度（18.5 对照 2^14 处的 12.9）；r 64 与 theta 1e7 的静态对（10）以及低于它就没有静态对的 theta（约 5.9e4）。测量：T1 上窗口大小对照损失；门臂的稳定学习率（learning rate）范围。核对：带与不带汇聚的窗口。开放：逐层嵌入作为第五个实验臂（小宽度上词表大小的逐层表），T1 上三个种子。
**作者笔记：**
- 与蓝图的差异：Gemma 4 取代 Gemma 3 作为局部–全局范例（窗口 512 与 1,024，128K 与 256K 上下文，Apache-2.0；比率来自 `layer_types`，因为模型卡不给出）；逐层嵌入得到一段与开放练习；差分注意力是带引用的一句；gpt-oss-20b 可选（A100 上反量化后约 42 GB，那里没有 MXFP4 计算核（kernel）；一对 T2 或跳过）。
- 汇聚不一定是第一个词元（`sink_metrics` 只测量位置 0），去掉第一个词元会把质量移到被拒绝的词元上。“门控注意力”（本节的输出门）与“门控 DeltaNet”（14.6 的衰减门与写入门）是不同机制；二者都要点名。部分 RoPE 的未旋转通道不是 NoPE 头；一层 NoPE 对整层去掉旋转。本书的 `_rope` 旋转相邻对，而 Transformers 旋转对半分；1.2 的加载器做置换，`RefinedAttention` 携带标志与一次置换测试，部分旋转作用于前 `rope_frac` 乘 `head_dim` 个通道。不带缩放的外推测量的是架构，不是 YaRN。
- 回退：参考配方与论文不同，因此只在笔记本内比较；低于噪声的效应给出打平加诊断加 T0 玩具；A100 与 Ada 上的融合汇聚计算核未经确认（使用 LSE 门恒等式或显式 fp32 softmax）；若复制准确率接近零，对第二份副本的损失打分或训练更久。
- 库新增：`d2l.RefinedAttention(d, num_heads, num_kv_heads, head_dim, *, rope=True, rope_frac=1.0, rope_base=10000.0, window=None, qk_norm=True, sink=False, gate=None)`（门取 `sigmoid`，来自如 Qwen3.5 的加倍查询投影，或 `swish`，或无；14.6 复用于 Qwen3.5 的全注意力层）；`d2l.attention_with_sink(q, k, v, sink, mask)`；`d2l.refined_gpt(...)` 带 `nope_every`、`window_every`；`d2l.sink_metrics(model, batch)`；`d2l.repeat_copy_task`、`d2l.eval_copy`；`d2l.diff_attention(q1, k1, q2, k2, v, lam)`（正文一句，仅核对单元）。细节：蓝图 ch14 §14.4。
**来源：**
- 论文：[Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)（StreamingLLM；汇聚被点名并保留）；[Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762)（机制）；[Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708)（输出门；15B 混合专家（mixture of experts, MoE）与 1.7B 稠密（dense）上的 30 个变体）；[Why do LLMs attend to the first token?](https://arxiv.org/abs/2504.02732)（作为过度混合控制的汇聚）；[Rope to Nope and Back Again](https://arxiv.org/abs/2501.18795)（交错 NoPE 与 RoPE 层以做长度泛化）；[Gemma 3](https://arxiv.org/abs/2503.19786)（上一代局部–全局，为比率论证引用）；[gpt-oss-120b and gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)（学到的汇聚、128 词元窗口）；[Mistral 7B](https://arxiv.org/abs/2310.06825)（滑动窗口基线）；[Differential Transformer](https://arxiv.org/abs/2410.05258)（一句）。
- 代码与文档：[Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)（窗口大小、逐层嵌入）与 [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)（配置；1.1 钉住的变体）；[SmolLM3 blog](https://huggingface.co/blog/smollm3)（每第四层 NoPE）与 [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)；[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 与 [Qwen/Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)（门控注意力、部分 RoPE）；[`modeling_gpt_oss.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py) 与 [`modeling_qwen3_5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)（预言机）；[openai/gpt-oss](https://github.com/openai/gpt-oss)。
- 课程、教程与博客：Sebastian Raschka，[From GPT-2 to gpt-oss](https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the)；[Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)（消融纪律）；[CMU 11-868, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/)（注意力汇聚（attention sink））。
-->
