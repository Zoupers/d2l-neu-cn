# 进阶架构（Advanced Architectures）
:label:`chap_lm_architectures`

读者已经有进阶部分的 Transformer（旋转位置编码（rotary position embedding, RoPE）、分组查询注意力（grouped-query attention, GQA）、均方根归一化（root mean square normalization, RMSNorm）、SwiGLU、混合专家（mixture of experts）、滑动窗口（sliding window）与汇聚（sink）、DeltaNet 与混合栈），以及来自 :numref:`sec_lm_hf_models` 的一份配置文件，其中的字段与上述无一匹配：一个潜在秩（latent rank）、一个从一百万个键（key）中留下 512 个的索引器（indexer）、一种叫作 `linear_attention` 的层类型、值为 4 的 `hc_mult`、一张有 384 million 行的嵌入（embedding）表。本章讲解这些字段，每节一条设计轴（design axis），并对每一处改动追问它节省什么、付出什么，以及何种训练与对外服务（serving）设定使这笔权衡值得。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 14 Advanced Architectures”）。
蓝图：docs/llm/blueprints/ch14_architectures.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_architectures`（7 节加一个延伸阅读笔记本，T0 到 T3）。
**钩子：** 读者已经有进阶部分的 Transformer（RoPE、GQA、RMSNorm、SwiGLU、混合专家、滑动窗口与汇聚、DeltaNet 与混合栈），以及来自 1.1 的一份配置文件，其中的字段与上述无一匹配：一个潜在秩、一个从一百万个键中留下 512 个的索引器、一种叫作 `linear_attention` 的层类型、值为 4 的 `hc_mult`、一张有 384 million 行的嵌入表。本章讲解这些字段，每节一条设计轴，并对每一处改动追问它节省什么、付出什么，以及何种训练与对外服务设定使这笔权衡值得。
**路线：** 一份配置文件决定什么，技术报告（technical report）又如何对照它来读（14.1）？一个模型应当稀疏（sparse）到何种程度，路由器（router）又如何与网络共同设计（14.2）？缓存如何在训练中缩小，而不是在训练之后（14.3）？一个 softmax 头把不需要的质量放到哪里，汇聚、门、窗口与部分位置各自权衡了什么（14.4）？模型能否学会该读上下文（context）的哪些块（14.5）？一个已发布的混合模型对外服务要付什么代价（14.6）？为何深度会稀释一层的贡献，什么又把它恢复回来（14.7）？
**范围之外：** Transformer 块（Transformer block）、混合专家基础（路由、带损失与不带损失的均衡、细粒度专家与共享专家）、带窗口与汇聚的键值缓存（key–value cache, KV cache）、RoPE 及其扩展，以及状态空间模型（state space model, SSM）、DeltaNet 与混合层，都属于进阶部分（`sec_transformer-block`、`sec_moe`、`sec_kv-cache`、`sec_positional-information`、`chap_modern_rnn`）；本章各用一句话连同其标签重述，从不重新推导。多模态编码器（encoder）与视觉塔属于图像模型部分（这里的加载器按名称前缀跳过它们）。发布日历、字节级补丁、扩散语言模型（diffusion language model）、深度聚合变体、零计算专家、测试时训练与综合项目清单放在延伸阅读笔记本，每一版刷新。推理时的键值压缩是 12.6 与 12.7；草稿头是 12.5；专家并行（expert parallelism）是 6.6；解码步模型是 5.3。
**作者笔记：**
- *唯一一章深入阅读技术报告。* 本章每一项模型事实都从 `config.json`、safetensors 头、Hub API 或报告读出，并点名字段或章节；来源有争议的数字（Kimi K3 的激活参数（active parameters））从不写进正文，只作为由配置导出的表项出现。新鲜度放在两处：14.1 表格背后的数据文件（`lm-arch-registry`、`lm-arch-configs`、`lm-arch-expected`）以及延伸阅读笔记本。维护手册（行流程、新节的四条件规则、每版刷新清单）是蓝图 ch14 “How to extend this chapter”，并在 14.1 末尾用一段概括。
- *运行模型与工件。* 本书代码中的 Qwen3-0.6B 检查点（checkpoint）（1.2，`d2l.load_qwen3`；稠密（dense）行以及 14.6 注意力（attention）层的预言机）；参考模型（4.2，`d2l.load_reference_model`；14.2、14.4 与 14.7 每一项训练实验的基座，用 `d2l.train_lm_steps` 再训练为变体）；本书语料（2.4；14.5 的检索文档）；Qwen3.5-2B（14.6 加载进本书代码的混合模型、14.4 的探针、14.1 的注释例子）；Gemma 4 E2B（第二个家族：14.1 的行以及 14.4 的局部–全局与逐层嵌入范例；`google/gemma-4-E2B-it`，即 1.1 钉住的变体以及本部分唯一的 Gemma 4 模型，Apache-2.0，未设门控）；Qwen3-30B-A3B（14.2 的路由分析、14.6 的仅注意力混合专家对照）；Qwen3.6-35B-A3B（14.6 在 T3 对外服务的已发布混合模型；Apache-2.0）；SmolLM3-3B（NoPE 行）；gpt-oss-20b（学到的汇聚，14.4 的指针；bf16 下对一块 A100 过大，因此可选）。仅表行、从不加载：DeepSeek V3、V3.2、V4-Flash、V4-Pro、V4.1-Flash、Kimi K2、K3、Kimi Linear、GLM-5 与 5.3、MiniMax M1 到 M3、Qwen3-Next、Qwen3.8-2.4T-A95B 与 Qwen3.8-Flash-Next、Nemotron 3。`d2l.chip_specs()`（5.1）与 `d2l.ServingModel`（5.3）供给硬件一侧；`d2l.paired_bootstrap`（1.5）供给每一个区间。
- *此处引入的库导出*（全部 `#@save`）：14.1 `d2l.config_stats`（接口文件的保留名）、`d2l.ConfigStats`、`d2l.LayerSpec`、`d2l.register_arch`、`d2l.load_config`、`d2l.safetensors_census`、`d2l.design_table`、`d2l.ReportSchema`、`d2l.check_report`；14.2 `d2l.MoEFFN`、`d2l.moe_dispatch_bytes`、`d2l.expert_stats`、`d2l.fit_sparsity_law`、`d2l.optimal_sparsity`、`d2l.train_lm_steps`（4.2 的 `d2l.pretrain` 上的薄包装，由 14.4 与 14.7 复用）；14.3 `d2l.MLAAttention`、`d2l.MLACache`、`d2l.mla_decode_cost`、`d2l.CrossLayerKV`、`d2l.cla_gpt`、`d2l.joint_svd_kv`、`d2l.mha_to_mla`；14.4 `d2l.RefinedAttention`、`d2l.attention_with_sink`、`d2l.refined_gpt`、`d2l.sink_metrics`、`d2l.repeat_copy_task`、`d2l.eval_copy`、`d2l.diff_attention`；14.5 `d2l.block_gate_scores`、`d2l.page_bound_scores`、`d2l.block_topk_attention`、`d2l.LightningIndexer`、`d2l.token_topk_attention`、`d2l.indexer_kl_loss`、`d2l.mass_recall`、`d2l.recall_task`；14.6 `d2l.Qwen35Hybrid`（见 14.6）、`d2l.gated_delta_recurrent`、`d2l.gated_delta_chunked`、`d2l.HybridCache`、`d2l.load_qwen35`、`d2l.measure_serving`；14.7 `d2l.sinkhorn`、`d2l.HyperConnection`、`d2l.AttnRes`、`d2l.ResidualGPT`、`d2l.depth_diagnostics`、`d2l.stable_lr_range`。消费：`d2l.config_params`、`d2l.config_memory`、`d2l.load_hf`（1.1），`d2l.Qwen3Attention`、`d2l.SwiGLU`、`d2l.Qwen3GPT`、`d2l.load_qwen3`（1.2），`d2l.load_reference_model`、`d2l.pretrain`、`d2l.PretrainConfig`、`d2l.wsd_lr`（4.2），`d2l.PackedStream`（4.1），`d2l.r2_tokenizer`、`d2l.TokenShards`（3.6），`d2l.chip_specs`（5.1），`d2l.ServingModel`（5.3），`d2l.a2a_bytes`（6.6），本书的 `d2l.GPT`、`d2l.GQAAttention`、`d2l.TransformerBlock`（带其 `attn_factory` 与 `ffn_factory` 接缝）、`d2l.FeedForward`、`d2l.GatedDeltaNet` 与 `chunked_delta_rule`（`sec_deltanet`）、`d2l.rope`。本书的类从不修改；新行为是子类或工厂。
- *已提交工件*（`DATA_HUB` 键，数据在 `data/arch/` 下）：`lm-arch-configs`（约 40 份钉住的 `config.json` 快照，带 `revisions.json`）、`lm-arch-registry`（`models.yaml`：id、提交 SHA、作为发布日期的 Hub `createdAt`、报告、许可证、`core` 标志、`axis_notes`）、`lm-arch-expected`（报告与模型卡陈述的值，并引用页码）、`lm-arch-design-table`（CSV，生成，从不手改）、`lm-arch-headers`（仅 safetensors 头，约 1 MB）；`lm-arch-moe-sweep`、`lm-arch-routing-qwen3-30b`；`lm-arch-mla-conversion`；`lm-arch-refine-logs`；`lm-arch-sparse-profiles`；`lm-arch-hybrid-serving`；`lm-arch-residual-logs`。表格只读配置与头，因此不需要接受许可证；设门控或已移除的仓库保留其钉住快照，并标 `status: archived`。
- *作业。* 本章托管综合项目（capstone）（`sec_lm_capstone`，“预算约束下的设计”），由延伸阅读笔记本托管；它只依赖 14.1 的 `d2l.config_stats` 与 5.3 的解码模型：一份满足情景的参数、内存、延迟与训练浮点运算（FLOP）约束的设计，手推主张核对到 0.5%（对 GQA、MLA 与 GDN 层的缓存字节为精确），在一个已发布小模型上的一次测得基线（baseline）（峰值内存落在预测的 15% 之内，解码每秒词元（token）落在预测的 25% 之内，或一份定位差距的剖析），一份带预注册规则以及至少三个随机种子或一个配对区间的被拒设计，以及一份档案。情景 B（一块 16 GB GPU 上的小型私有助手，下限；本计划的 16 GB 覆盖蓝图的 24 GB）是 T1 路径；情景 A 与 C 使用 8× A100 80 GB 分析行。
- *计算笔记。* 14.1 为 T0（一次下载之后在 CPU 上约 5 分钟；此后离线）；14.3、14.5 以及 14.6 的加载一半为 T1（至多 12 GiB）；14.2 为 T2（17 次运行的扫描，每次由词元预算封顶在约 8 分钟，约 3 小时，外加在持有 Qwen3-30B-A3B、每 GPU 约 30.5 GB 的 T2 对上 20 分钟路由），14.4（6 次运行，每次约 30 分钟，约 3.5 小时）与 14.7（至多 16 次运行，每次约 8 分钟，2.5 到 3.5 小时），各自至多 34 GiB，并带宽度 256、6 或 12 块的 T1 缩减；14.6 每次发布跑一次 T3（约 16 GPU 小时，每 GPU 至多 36 GiB）。训练变体共享参考模型的配方与 WSD 调度（`subsec_scheduler-branching`），因此比较仅在笔记本内进行。
- *噪声纪律。* 低于基线随机种子散布两个标准差的差异视为打平，而打平是大多数小规模架构比较的预期结果（14.4 与 14.7 的笔记本如此说明）；在评估序列或文档上做配对自助法；稳定性主张需要预注册的发散判据（14.7）。不从 0.02 奈特（nat）的差异得出结论。
- *跨章一致性。* RoPE 布局：本书的 `d2l.rope` 旋转相邻对，Transformers 旋转对半分；1.2 的加载器在加载时置换行，14.4 的 `RefinedAttention` 携带一个标志加一次置换测试；与 1.2 作者协调。两件不同的事都叫“gated”：14.4 的注意力输出门（Qwen3.5 加倍的 `q_proj`）以及 14.6 中 DeltaNet 层的衰减门与写入门；每次都点名二者。`sec_scaling-laws` 中的 `tab_modern-recipe` 在本章落地后链接到这里，作为规范数据源（书侧编辑）。蓝图引用的标签 `tab_hy-recipe` 并不存在（`sec_hybrids` 只有注意力占比的缓存算术与 `fig_hy-cache`；已发布混合模型的综述在 `chap_modern_rnn` 的延伸阅读）；引用 `sec_hybrids` 与 `fig_hy-cache`。系统各节按其第二遍编号引用（5.3 解码模型、6.6 专家并行、12.5 草稿模型、12.6 与 12.7 键值压缩、13.4 前缀缓存）。
**教学来源：**
- Sebastian Raschka，[The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) 与 [From GPT-2 to gpt-oss](https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the)：14.1 的 `axis_notes` 背后的“相对上一模型改了什么”框定，以及在一个模型里走过滑动窗口、学到的汇聚、混合专家与 MXFP4（14.4）；这些页面早于 2026 年的发布，因此是行的模板，不是事实来源。
- [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)：小规模架构消融（ablation）以及如何决定跑哪些；14.4 与 14.7 的噪声核对纪律以及综合项目的实验矩阵。
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)：分析代价模型的先推导再测量风格；其注意力与混合专家算术被译入 `config_stats` 以及 14.3 与 14.5 的解码强度推导，不带其 JAX 代码。
- Hugging Face，[Mixture of Experts Explained](https://huggingface.co/blog/moe)：14.2 的词汇以及路由器与容量图景。
- Songlin Yang，[DeltaNet Explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/) 与 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)：14.6 分块形式背后的 WY 与 UT 推导以及 Triton 计算核（kernel）；`fla` 也是那里可选的快速路径。
- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) 与 Andrej Karpathy 的 [nanochat](https://github.com/karpathy/nanochat)：预算核算以及一份完整的小模型配方；综合项目的同伴。
- Transformers 建模文件作为每一行的可执行真值：[`modeling_qwen3_5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)、[`modeling_deepseek_v3.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py)、[`modeling_gpt_oss.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py)、[`modeling_qwen3_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)；14.2 到 14.6 的预言机。
- 课程：[Stanford CS336, Spring 2026](https://cs336.stanford.edu/)（架构与超参数（hyperparameter）、注意力替代与混合专家讲义；缩放作业作为 14.2 拟合与综合项目预注册的风格模型），[CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026)（混合专家与缩放序列长度讲义），[CMU 11-868, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/)（从系统一侧的混合专家与注意力汇聚讲义），[Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26)（进阶架构讲义）。
**延伸阅读：** `sec_lm_architectures_fr`：开放权重（open-weight）发布日历、字节级补丁、扩散语言模型、深度聚合、零计算专家、测试时训练与记忆层，以及托管综合项目的预算约束下设计清单（下面的条目）。
-->

```toc
:maxdepth: 2

reading-architectures
moe-design
mla
attention-refinements
sparse-attention
hybrids-at-scale
residual-stream
further-reading
```
