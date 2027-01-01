# 单块图形处理器上的快速解码器（A Fast Decoder on One GPU）
:label:`sec_lm_fast_decoder`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.1 A Fast Decoder on One GPU · T1”）。
蓝图：docs/llm/blueprints/ch12_inference.md section 12.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 解码（decode）一步是一叠小计算核（kernel），它相对带宽界的差距是计算核之间的启动开销、从未需要却被读取的字节，以及以计算核所需更多比特存储的权重（weight）。
**开篇：** 读者在 Qwen3-0.6B 上运行来自 `sec_kv-cache` 的 `generate_cached`，看到每秒几百个词元（token），对照由 1.19 GB BF16 权重在 1 TB/s 下算出的约 840 的界。开篇单元打印该比率，然后打印十步剖析中的两个数字：每步计算核启动次数，以及 GPU 在运行任何东西的墙钟时间比例。问题是其余时间去了哪里；收尾问题是第二个请求想要同一块 GPU 时会发生什么。
**要教的内容：**
- 一步的字节账本：每一个张量读一次（块、作为头读取的绑定矩阵、范数）加上 `L` 乘每词元键值字节；作为权重格式与上下文（context）长度上的表的账本，以及它隐含的上限；来自剖析器的计算核普查作为待办清单。
- 带位置张量的静态缓存：每槽一块连续板、作为设备张量的位置、掩码（mask）`j ≤ kv_len + t`、带逐行位置的填充预填充（prefill）；一个原语 `forward(tokens, pos)`，服务预填充（`T = n`）、解码（`T = 1`）以及后来的验证（`T = γ + 1`）。
- 解码循环的 CUDA 图：解码器给 `sec_compilation` 增加什么（全部状态静态、步内无主机同步、按批量与长度桶键控的图）；手工捕获对照 `torch.compile(mode='reduce-overhead')`；图外采样；每步一次主机读取的代价。
- 浪费的字节：读到最大长度的静态缓存为不含任何东西的列付钱；长度桶恢复 `W + L k_KV` 线，代价是每桶一张图。
- 更少的字节：经由在寄存器中反量化的计算核的仅权重 int8 与 int4（tinygemm；Marlin 作为只差一处、在更大批量仍接近其字节比的近亲）；为何只量化块会封顶增益（绑定头是 Qwen3-0.6B 字节的 26%），以及量化头在质量上花费什么。
- 从一流到多流：同一解码器的吞吐量对照批量大小，对照硬件章的步时模型，作为交给第 13 章的交接。
**推导：** 启动开销对照计算核时间。`n` 个 GPU 时长为 `g_i` 的计算核每 `c` 秒入队，步在 `T = max_i (i c + Σ_{j ≥ i} g_j) ≥ max(Σ g, n c + g_n)` 结束；在 `n c > Σ g` 的体制下步是 CPU 受限的，图回放去掉约 `n(c − c_g)`；在另一体制下图什么也不改变。最小情形：20 个各 10 µs 的计算核，`c = 8 µs`（GPU 受限），对照相同但 `c = 20 µs`（CPU 受限）。第二，短：字节的 Amdahl 定律，当比例 `f` 的字节被压缩 `r` 倍时加速为 `1/((1 − f) + f/r)`；对 Qwen3-0.6B，仅块上的 int4 在零上下文给出 2.19 倍，在 8,192 词元缓存给出 1.70 倍。
**笔记本：**
1. 问题：每一处改动把 Qwen3-0.6B 在批量 1 带到其自身字节账本界的多近？提示是书语料（`d2l.book_corpus`）的 16 个标题，256 个新词元并带最小长度使运行可比，贪心。
2. 速度之前的正确性：float32、关闭 TF32 的 `FastGenerator(mode='eager')` 对照十个提示长度（包括 1 与填满缓存的提示）的完整前向（相对误差低于 `1e-5`），对照 `forward_cached`，以及长度为 5、17、64 与 200 的四个提示的填充批量，其逐行 logit 等于单提示 logit；BF16 下图回放对照即时逐位相等（`torch.equal`）；float32 下端到端贪心在 20 个提示上与 `generate_cached` 相同。
3. 各阶段，每一处一改，每一处按交错顺序计时七次，并从其账本重算自身的界：带动态缓存的 Transformers `generate` 即时；本书的 `generate_cached`；带静态缓存的 `FastGenerator` 即时；融合 QKV 与 gate-up；无图的 `torch.compile`；手工 CUDA 图；长度桶；int8 块；头在 BF16 的 int4 块；int4 头；作为库参考的 Transformers 静态缓存加编译。每一行报告每秒词元（中位、最小、最大）、每步字节、其界的百分比、GPU 忙碌比例、每步计算核，以及对量化行，书语料固定 64k 词元切片上的负对数似然以及与 float32 参考的 top-1 一致。
4. 静态缓存税：最大长度 8,192 下解码时间对照真实上下文，带与不带桶，叠加账本的预测。
5. 批量单元：8 个提示上的 `generate`，每秒词元对照批量大小，对照 `d2l.ServingModel(...).decode_step(b, L)`。
6. 能经受噪声的主张：两个阶段仅当其最小–最大区间不重叠时才排序，否则标为打平；最大的单次跳跃是图（方向；待测）；分桶仅在上下文相对最大值仍短时有帮助；int8 与 int4 把每秒词元移动少于 1.59 与 2.19 倍，除非头被量化（算术，然后测量）；图之后解码器坐在其账本界的所述比例（待测）。
7. 复用部件：`d2l.load_qwen3`（1.2）；带 `block_size=128` 的 `d2l.quantize_blockwise` 与 `d2l.QTensor`（7.5）；11.1 的 int4 打包约定；`d2l.Benchmark`（`sec_perf_model`）；作为账本交叉核对的 `d2l.config_memory`（1.1）；`d2l.ServingModel` 与 `d2l.chip_specs`（硬件章）。
**图：** `fig_lm_fast_timeline`（三步解码的两条剖析时间线，即时与图化，作为 GPU 忙碌与空闲条）；（图）各阶段作为每秒词元的水平柱，每个阶段自身的界处有标记；（图）解码时间对照真实上下文，未分桶、分桶与预测。
**重述 / 前向：** `sec_kv-cache`（`eq_kv-cache-bytes`；预分配缓冲与 `subsec_kv-cache-cached-forward` 的位置偏移）；`subsec_comp-overhead`（小计算核叠的图捕获与回放；`sec_compilation` 拥有 CUDA 图是什么）；`eq_hw_decode_bound` 与 `tab_rules_of_thumb`（一次计算核启动花费 5 到 15 µs）；`subsec_perf-regimes`（三种体制）。前向：13.2。
**练习：** 6 到 8。核对：为何绑定矩阵每个解码词元花费 311 MB，尽管嵌入（embedding）查找只读一行，以及对头是字节 10% 的 Qwen3-4B 什么改变。核对：从 GPU 忙碌比例 0.97、每步 900 个计算核、`c = 8 µs` 的剖析，决定图是否有帮助。推导：比率 2 的几何长度桶下键值字节的期望浪费比例（25%），以及使浪费加池代价最小的比率。推导：带融合反量化的 W4A16 保持带宽受限的批量，CUDA 核上每权重约两次额外运算。测量：从一个桶到 32 的桶粒度，对照从 128 增长到 2,048 词元的请求的解码时间，以图池内存为代价。测量：`sync_every` 属于 {1, 4, 16, 64} 对照每秒词元，从一次回放后一次 `.item()` 的代价预测。开放：Triton 中融合的 RMSNorm 加 GEMV 计算核，在 logit 上对照分开的计算核匹配并计时。
**作者笔记：** “图使计算核更快”是错的；它们去掉间隙，若 GPU 忙碌比例接近 1 则什么也不变（推导的 GPU 受限体制）。捕获了 Python 整数（位置、长度）的图会永远回放陈旧值；位置必须是设备张量，测试在三次回放中推进位置并检查写入的缓存列。用 `torch.cuda.synchronize()` 计时；把首次请求延迟（编译加捕获）与稳态分开，二者都报告。切片缓存视图上漏掉的 `contiguous()` 每步拷贝缓存（`sec_kv-cache` 的泄漏，现在作为带宽）；剖析器核对抓住它。量化绑定模型（model）的 `lm_head` 会量化嵌入，除非绑定被打破；`quantize_head=True` 必须显式解绑，测试检查嵌入查找仍是 BF16。Transformers `generate` 每词元做的工作（处理器、EOS 检查、主机同步）多于裸图循环；第一阶段的行说明每个循环做什么。torchao 的 int4 布局 API 在发行版之间变化（`Int4WeightOnlyConfig` 或其继任；`_weight_int4pack_mm`）：撰写时检查，为正确性回退到参考的先反量化再矩阵乘路径，为速度回退到 Marlin 重打包，若二者都不在 Ada 上运行则只报告 int8，int4 作为账本预测并标明。一到三分钟的编译时间可能打破 12 分钟预算：经由 `d2l.DATA_HUB` 缓存 inductor 工件，或从已提交表取编译行并说明。每一个变体的参考实现是 float32 即时 `FastGenerator`；容差如步骤 2；BF16 变体的 98% top-1 一致线是筛查阈值，不是结果，int4 可能失败（表说明这一点）。解码形状的注意力（attention）在这里除指向 12.2 的一句之外不处理；`FastGenerator` 的 `attn` 后端选项（`'einsum'`、`'sdpa'`、`'flash_kvcache'`、`'split_kv'`、`'flashinfer'`）在此声明，在 12.2 填充。不要重教：缓存、GQA、CUDA 图是什么、在线 softmax。库新增：`d2l.FastGenerator`、`d2l.StaticKVCache`、`d2l.KVCache`（协议）、`d2l.KVPolicy`、`d2l.rope_tables`、`d2l.WeightOnlyLinear`、`d2l.quantize_model_`、`d2l.decode_ledger`、`d2l.bench_decode`；工件 `lm-inference-fast-ladder.csv`（把键改名为 `lm-inference-fast-stages` 以避免自造词）、计算核普查 JSON 与捕获日志。蓝图 ch12 12.1 有完整的规范性类 API（精确实现它）、带编号步骤的推导 D1 到 D3、七个数值测试、设计规则表与练习草图；其要教的内容第 5 项（split-KV 比较）与 `tab_lm_fast_attn` 表移到 12.2。
**来源：**
- 论文：[Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)（账本所遵循的解析解码屋顶线（roofline））；[MARLIN](https://arxiv.org/abs/2408.11743)（为何四比特计算核能在批量 16 到 32 之前保持接近其字节比）。
- 代码与文档：[gpt-fast](https://github.com/pytorch-labs/gpt-fast)（参考设计：静态缓存、编译、int8 与 int4、推测路径；本节对照该类比较其选择）；[torchao](https://github.com/pytorch/ao)（int4 仅权重计算核）；[Marlin](https://github.com/IST-DASLab/marlin)（可选的融合 int4 行）；[Transformers KV cache documentation](https://huggingface.co/docs/transformers/en/kv_cache)（库的静态缓存，最后阶段）。
- 课程、教程与博客：PyTorch，[GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/)（模板）；Horace He，[Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html)（分类）；PyTorch，[Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)（捕获、回放与内存池）；[CS336](https://cs336.stanford.edu/)（其推理讲义）。
-->
