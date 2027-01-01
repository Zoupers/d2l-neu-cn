# 键值缓存量化（KV-Cache Quantization）
:label:`sec_lm_kv_quantization`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.6 KV-Cache Quantization · T1”）。
蓝图：docs/llm/blueprints/ch12_inference.md section 12.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 键（key）有少数对每一个词元（token）都很大的通道（channel），值（value）没有，因此键用一组词元上每通道一个缩放（scale）来量化（quantization），值用每词元一个缩放，并且键在旋转位置编码（rotary position embedding, RoPE）的旋转混合其通道之前量化得更好。
**开篇：** 读者有 12.1 的 int4 解码器，其权重（weight）是 0.55 GB，以及一份账本，表明 Qwen3-4B 在 32,768 词元处的缓存是 8 GB 权重上的 4.8 GB。开篇单元从账本打印缓存超过权重的上下文（context）（对 int4 的 Qwen3-0.6B 约 4,800 词元），以及 8,192 词元处理想的小五倍缓存的预测带宽受限加速。问题是每个存储的数需要多少比特；收尾问题是某些条目能否干脆丢掉。
**要教的内容：**
- 训练之后的两个杠杆，这里是每元素比特，12.7 是条目，以及各自在存储字节与每步读取字节上节省什么（量化仅在带融合计算核（kernel）时两者都节省）。
- 键的误差从哪里来：跨 32 词元组的每通道范围表明少数通道幅度过大；键的每词元对照每通道缩放，以及对值相反；在 {键方案} 乘 {值方案}、2 与 4 比特的网格上测得的注意力（attention）输出误差。
- KIVI 缓存：键沿词元分组、每块一个按通道缩放，值沿通道分组，最近词元的全精度残差窗口，一条冲刷规则，打包码；诚实的字节核算，计入缩放、零点（zero-point）、残差与填充（padding）（组 32 的二比特是有效 3 比特）。
- 在旋转之前量化：为何旋转后的键失去其通道结构、范围公式及其在 `G θ_i ≈ π` 处的拐点，以及代价（读取时旋转整块反量化的键）。
- 作为生产点的 FP8 键与值（Ada 与 Hopper 上原生；A100 上仅存储），带每张量或校准缩放以及可以跳过的层；离群通道保持稠密（KVQuant）作为只差一处的近亲。
**推导：** 旋转下键通道对的量化误差。对 `|x| ≫ |y|` 的一对 `(x, y)` 按 `θ_i · pos` 旋转，一组 `G` 个词元上小通道的每通道范围从约 `|y|` 长到约 `|x| sin(G θ_i)`，因此频率满足 `G θ_i ≥ π` 的对在一组内失去每通道结构（对 `G = 32` 与基 `1e6`，对索引约为 64 中的 11）。最小情形：`(10, 0.1)` 旋转 45 度变成 `(7.0, 7.1)`，第二个通道上的二比特每通道网格从步长 0.07 变成步长 4.7。
**笔记本：**
1. 问题：在哪一种比特宽度与方案下，缓存在检索与问答任务上不丢掉任何可测之物，那又节省多少字节？Qwen3-4B（RULER 分数从 4B 起发表；Qwen3-0.6B 是 T0 规模的试运行）在现场 4,096 词元，8,192 与 2,048 来自已提交网格；8k 下批量 4 放进 15 GiB（12.0 GiB 加一次预填充（prefill）的 1.2 GB 快照；若测得峰值超过它则批量 2）。
2. 旋转前后真实键的通道范围（热图，以及按对索引的旋转后对照旋转前范围比，对照预测的拐点）。
3. 作为经由 `KVPolicy.make_cache` 安装的 `KVCache` 后端的 `d2l.QuantKVCache`：在 200 个抽样的层–头切片上、注意力输出误差的 2 乘 2 方案网格，2 与 4 比特；然后扫描：全 BF16；每词元 8 比特；4 与 2 比特的朴素每词元、KIVI，以及带旋转前键的 KIVI；原生之处的 FP8。
4. 来自 `d2l.ruler_task`、以书语料为草堆（haystack）的任务：单针（needle）、多键针、变量跟踪、常见词抽取、从 id 重新生成的 SQuAD 与 HotpotQA 问题、书问答；每任务现场 30 个实例（已提交网格中 100 个）；`d2l.kv_sweep` 对每个实例预填充一次、给缓存做快照，并分支出每一个配置。
5. 来自 `nbytes` 的字节，计入缩放、零点与残差；量化缓存的解码（decode）速度是账本预测，除非运行 12.2 的 int8 计算核练习，表如此标明。
6. 能经受噪声的主张：每一项主张是带实例上簇自助区间的配对相对准确率（accuracy）差；四比特 KIVI 在每一项任务上不丢掉区间能分辨的任何东西（待测；方向来自 KIVI）；在二比特，KIVI 远高于朴素每词元，旋转前键进一步有帮助（方向；待测）；未压缩准确率低于 0.3 的任务由预先登记的规则排除并列出。
7. 复用部件：`FastGenerator`、带 `stores_pre_rope` 的 `KVCache` 协议、`KVPolicy`、`d2l.decode_ledger(..., kv_bits=)`（12.1）；7.5 的分组量化词汇；`d2l.book_corpus` 与 `d2l.book_qa`（2.4、2.5）；`d2l.EvalSuite`、`d2l.paired_bootstrap`（1.5）。
**图：** `fig_lm_kvq_channels`（两层上 32 词元组的每通道键范围热图，旋转之前与之后）；`fig_lm_kvq_layout`（一块 KIVI：键沿词元分组带通道缩放，值沿通道分组带词元缩放，残差窗口）；（图）每种方案与比特宽度的相对准确率对照键值字节比例，三个任务面板。
**重述 / 前向：** `sec_kv-cache`（缓存缩减表的量化行：键按通道、值按词元，引自 KIVI；本节测量它）；`sec_positional-information`（通道对按位置的旋转）；7.5（均匀量化器及其 `Δ²/12` 误差，使用而不重新推导）；`sec_attention-at-scale`（FlashAttention 从不物化概率，这就是误差测量需要显式路径的原因）。前向：12.7。
**练习：** 6 到 8。核对：Qwen3-0.6B 在批量 4 与 8,192 词元下 BF16 以及组 32、128 词元残差的二比特 KIVI 的键值字节，计入元数据（五倍缩减，有效三比特）。核对：为何分组查询注意力（grouped-query attention, GQA）下得分（score）必须按键值头聚合（与 12.7 共享）。推导：旋转下的范围公式以及基 `1e6` 下拐点的对索引。推导：每个键值头 `g` 个查询（query）头时，16 比特以及有效 3 比特、每元素两次反量化运算下解码注意力的算术强度（arithmetic intensity），以及 CUDA 核是否成为瓶颈。测量：二比特缓存内保持 BF16 的汇聚（sink），对照针与多问题任务。测量：二比特下组大小 32、64、128 对照准确率与字节。开放：读取带每组缩放的打包四比特键与值的 Triton 解码计算核（完成 12.2 的练习），及其测得每秒词元对照账本的预测。
**作者笔记：** 报告每元素比特时计入缩放、零点与残差窗口；在二比特与组 32 下，元数据是每元素额外一比特。模拟反量化的 `view` 比 BF16 更慢；只有融合计算核才实现节省，笔记本把量化缓存速度标为预测。键保持其原始旋转；存储旋转前键的缓存设定 `stores_pre_rope = True`，生成器在 `view` 之后旋转，这增加笔记本测量的字节与运算。仅用困惑度（perplexity）评判二比特缓存会藏起检索失败；仅评判检索会藏起生成漂移；二者都报告。在相等键值字节下比较方法（前沿的横轴）。FP8 缓存行在 Ada 槽上运行，在 A100 上跳过并说明原因。SQuAD 与 HotpotQA 实例在构建时从 id 与随机种子重新生成，从不作为文本提交（相同方式共享许可证）。提示格式：关闭思考的对话模板，以普通补全格式为回退，并核对全缓存基线（baseline）不被模板伤害。代价控制：笔记本打印预计的预填充与分支次数，若超过 15 分钟预算则回退到 20 个实例。不要重教：缓存、旋转嵌入（embedding）、量化器。库新增：`d2l.quantize_groupwise`、`d2l.dequantize_groupwise`、`d2l.pack_bits`、`d2l.unpack_bits`、`d2l.QuantKVCache`、`d2l.ruler_task`、`d2l.ruler_score`、`d2l.kv_sweep`（与 12.7 共享，在此拥有）；工件：扩展扫描表（Parquet）、实例 id 与随机种子、通道范围。生产预言机是 `kvpress` 与 Transformers 量化缓存后端，二者都可选。蓝图 ch12 12.4 有推导 D1（键误差）、D2（旋转拐点）、D4（字节）、带各自所压之处的任务列表，以及 4B 回退的内存算术。
**来源：**
- 论文：[KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)（每通道键、每词元值、残差窗口）；[KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/abs/2401.18079)（旋转前键、非均匀网格、稠密离群通道）；[RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)（超出针的任务分类）；[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)（固定模型选择的已发表 RULER 分数）。
- 代码与文档：[KIVI](https://github.com/jy-yuan/KIVI) 与 [KVQuant](https://github.com/SqueezeAILab/KVQuant)（参考缓存）；[kvpress](https://github.com/NVIDIA/kvpress)（缓存方法的生产库，可选预言机）；vLLM，[Quantized KV Cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html)（带校准缩放与跳过层的 FP8 缓存）；[RULER repository](https://github.com/NVIDIA/RULER)（笔记本用书语料重新实现的任务生成器）。
- 课程、教程与博客：[EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/)（缓存方法分类）；[MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)（其长上下文讲义）；Lilian Weng，[Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)。
-->
