# 高效推理（Efficient Inference）
:label:`chap_lm_inference`

读者有来自 :numref:`chap_lm_compression` 的压缩模型（model），以及来自 :numref:`sec_kv-cache` 与 :numref:`sec_hardware` 的一块图形处理器（graphics processing unit, GPU）能多快解码（decode）它的界；朴素生成循环只达到该界的一小部分。本章把一个请求，或一小把请求，从即时循环带到该界，然后越过其每词元（token）形式：以满带宽读取权重（weight）与缓存的计算核（kernel）、使输出可复现的归约顺序、每次权重读取核对若干词元的验证技巧，以及已训练模型能容忍的缓存压缩。它在一台笔记本上结束，那里同一条界成立，带宽只有十分之一。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 12 Efficient Inference”）。
蓝图：docs/llm/blueprints/ch12_inference.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_inference`（8 节；T0 到 T2，每一节 T2 都有缩减的 T1 配置）。
**钩子：** 读者有来自第 11 章的压缩模型，以及来自 `sec_kv-cache` 与 `sec_hardware` 的一块 GPU 能多快解码它的界；朴素生成循环只达到该界的一小部分。本章把一个请求，或一小把请求，从即时循环带到该界，然后越过其每词元形式：以满带宽读取权重与缓存的计算核、使输出可复现的归约顺序、每次权重读取核对若干词元的验证技巧，以及已训练模型能容忍的缓存压缩。它在一台笔记本上结束，那里同一条界成立，带宽只有十分之一。
**路线：** 解码一步的毫秒去了哪里，什么去掉每一项代价（12.1）？为何长缓存上的注意力（attention）让 GPU 的大部分闲着，缓存又如何并行读取（12.2）？为何同一请求在不同批量中返回不同词元，什么固定归约顺序（12.3）？便宜的模型能否提出由目标验证、而不改变其输出的词元（12.4）？什么使草稿模型（drafter）好，与模型一起训练的预测头又增加什么（12.5）？键与值需要多少比特，为何它们不同（12.6）？哪些缓存条目可以丢掉或跳过，如何在一根针之外评判（12.7）？当内存系统是笔记本的时，什么改变（12.8）？
**范围之外：** 跨许多请求的调度、分页内存、前缀缓存以及两个引擎步之间发生的一切属于第 13 章。需要预训练（pretraining）的架构改动（潜在注意力、学到的稀疏注意力、混合模型）是第 14 章；本章在训练之前什么也不改，12.5 的多词元头只被使用，不从零训练。权重量化（quantization）是第 11 章。作为用户如何运行 vLLM、SGLang、llama.cpp 或 Ollama，以及选哪一个，留在 `sec_model_serving` 与 `subsec_model-serving-local`，本章链接它们。
**作者笔记：** 运行模型是加载进本书自己代码的 Qwen3-0.6B 检查点（checkpoint）（`d2l.load_qwen3`，带 QK-norm 的 `d2l.Qwen3GPT`，显式 `head_dim` 128，RoPE 基 `1e6`，1.2 的加载时置换之后的交错 RoPE；模块名来自 `01_interfaces.md`：`token_emb`、带 `W_q, W_k, W_v, W_o, q_norm, k_norm` 的 `blks[i].attention`、带 `W_g, W_1, W_2` 的 `blks[i].ffn`、`norm1`、`norm2`）；Qwen3-4B 是 12.4 的目标以及 12.6 与 12.7 的长上下文模型（BF16 下 8.05 GB，每词元 144 KiB 的键值）；Qwen3.5-2B 只为其在 12.5 交付的预测头出现。本章共享代码是 `d2l.FastGenerator`（12.1），其规范性 API（`alloc/free/reset`、`forward/advance/rollback`、`prefill/decode_step/verify/commit`、`generate(prompts, max_new_tokens, *, sampling, eos_id, speculator, sync_every, return_stats)`、`warmup`、每槽 `pos` 与 `kv_len`、带 `append/view/copy_slot/copy_cols/reset/nbytes` 的 `KVCache` 协议，以及 `KVPolicy.make_cache`）由之后每一节与第 13 章在不碰模型代码的情况下构建；12.2 供给其解码注意力计算核，12.3 供给其确定性模式（`d2l.det_mode`，在此拥有并由 13.2 导入），12.4 供给 `Speculator` 协议，12.6 与 12.7 供给缓存后端与策略。本章的字节核算是 `d2l.decode_ledger(config, weights, group_size, quantize_head, kv_len, batch, kv_bits)`（12.1），对照 `d2l.config_memory`（1.1）在 1% 之内交叉核对；每一个速度都对照从该账本重算的界来画，因此剩余差距始终可归因。解码步时模型是硬件章（5.3）的 `d2l.ServingModel(cfg, chip).decode_step(b, L)`，`d2l.chip_specs()` 供给 `mem_bw_tbs` 与 `p16_tflops`；没有 `d2l.decode_step_time`。计时遵循 `sec_perf_model`：`d2l.Benchmark`、预热、同步、交错重复并报告最小与最大，以及丢弃 `nvidia-smi` 显示共享构建盒 GPU 上有另一个进程的那一次重复的规则。作业 A10（推理（inference）引擎，由 13.3 托管）从本章取其钩子：带逐行位置的 `FastGenerator.forward`（12.1）、分页解码计算核的参考（12.2）、用于批量不变核对的 `det_mode`（12.3），以及 `Speculator` 与 `d2l.spec_greedy_check`（12.4）；12.1 的单流数字是 A10 报告的基线（baseline）行。仅 PyTorch，在 12.1 说一次；12.2 与 12.3 的 Triton 计算核是唯一允许超过 30 行的单元，因为计算核是一个对象。本章正文只在带其所测模型、硬件与批量时引用已发表加速，并把自身数字陈述为测得。
**教学来源：**
- PyTorch，[Accelerating Generative AI with PyTorch II: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/)：12.1 优化序列（即时、编译、int8、int4、推测）及其带宽利用率论证的模板；其推测一节在 12.4 定性复现。
- Horace He，[Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html)：12.1 施加到解码一步的计算、带宽与开销分类。
- PyTorch，[Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/)：12.2 的 split-KV 想法及其组件级测量。
- Thinking Machines，[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)：12.3 的批量不变论证与计算核，以及其关于同策略强化学习（reinforcement learning）的一节。
- Lilian Weng，[Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)：本章的地图（量化、推测、缓存技巧）。
- [ICML 2024 tutorial, Towards Efficient Generative LLM Serving](https://icml.cc/virtual/2024/tutorial/35229) 与 [EMNLP 2025 tutorial on efficient inference](https://aclanthology.org/2025.emnlp-tutorials.1/)：从算法到系统的框定，以及草稿模型与缓存方法的分类（12.4 到 12.7）。
- [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/)（其推理讲义及其系统作业的 Triton 计算核）与 [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/)（生成与推测解码、GPU 加速、注意力汇聚（attention sink））：本章以书的深度覆盖其推理材料的两门课。
- [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)：在笔记本上部署量化模型的实验，12.8 的模型。
- Alex Smola，[Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)：权重对照缓存的核算，以及推测采样的最大耦合图景（12.4）。
**延伸阅读：** 无。
-->

```toc
:maxdepth: 2

fast-decoder
decode-kernels
deterministic-inference
speculative
drafters
kv-quantization
kv-eviction
on-device
```
