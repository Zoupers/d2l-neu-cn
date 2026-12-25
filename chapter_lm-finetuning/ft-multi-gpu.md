# 大规模微调与工具链（Fine-Tuning at Scale and Toolchains）
:label:`sec_lm_ft_multi_gpu`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“7.6 Fine-Tuning at Scale and Toolchains · T3 (T1 reduced)”）。
蓝图：docs/llm/blueprints/ch07_finetuning.md section 7.7；docs/llm/blueprints/ch07_finetuning.md section 7.8。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 同一套配方通过对冻结权重（weight）与适配器（adapter）分片（sharding），从一块图形处理器（graphics processing unit, GPU）扩展到一个节点，而工具链就是写成配置的这套配方，要对照从零预言机加以核对。
**开篇：** 一个 27B 模型（model）是 54 GB 的 bf16 权重；分到八张 40 GB 卡上，LoRA 还能放下且有余量，全量微调（full fine-tuning）完全放不下，账本在租任何 GPU 之前就这么说。读者在进阶部分推导过 ZeRO-3 每秩字节，并在 6.2 跑过 FSDP；这里被分片的状态是冻结权重、量化（quantization）码与适配器。收尾问题是模型放不进任何节点时会怎样，同一份账本对混合专家（mixture of experts, MoE）给出答案。
**要教的内容：**
- FSDP2 下的 LoRA 与 QLoRA：冻结权重像任何状态一样分片，每步按层全收集（all-gather）（LoRA 并不去掉这笔流量），fp32 适配器分片或复制，每 GPU 账本 $M = (b_w P_{\textrm{lin}} + 2P_{\textrm{rest}})/N + 16 P_a / N_a + k_g W_{\max} + W_{\textrm{emb}} + A + \Lambda$，带收集后的工作集与边界激活，以及由链路带宽得到的全收集与归约散射（reduce-scatter）时间；给定模型、方法与卡大小的 `min_gpus`。
- 分片下的 QLoRA 码：打包的 4 比特码被分片器看成 bf16，收集后再看成字节（`QuantLinear` 的分片安全模式；量化存储技巧），双重量化状态被复制，权重流量大约减到三分之一（不是四分之一，因为嵌入（embedding）与头仍是 bf16），这使 QLoRA 在仅 PCIe 的节点上变成速度论证。
- 作为算术的大规模全量微调：每参数 16 字节使 27B 需要 18 张 40 GB 卡或 7 张 80 GB 卡；带优化器（optimizer）状态 CPU 卸载的 ZeRO-3 在每块 GPU 上放每参数 4 字节、主机上 12 字节（27B 为 323 GB），只核算、不运行；8B 全量微调校准臂。
- 作为配置中配方的工具链：一套配方（全部线性层上 LoRA 秩 16、AdamW、线性预热与衰减、有效批量 8 行、每行 1,024 词元（token）、有效批量上的词元均值损失（loss））分别在 PEFT 加 TRL 与 torchtune 中表达，Unsloth、Axolotl 与 LLaMA-Factory 作为从已提交脚本运行的配置驱动包装被点名；库默认值的差异（裁剪、预热舍入、损失归一化）通过对预言机前 20 个损失做二分找出；配置文件作为实验记录；吞吐差异从何而来（融合交叉熵（cross-entropy）、注意力（attention）后端、打包、检查点（checkpoint）、编译）。
- 超出一个节点：从一份已发布配置读出的混合专家同一份账本（Qwen3.5-397B-A17B，仅头部）：哪些模块带适配器（注意力、共享专家（expert）、路由专家），为何路由专家上的适配器把适配器内存乘以专家数，而每个词元只训练它到达的专家，冻结的路由专家由专家并行（expert parallelism）（6.6）放置而不是由 FSDP 收集，QLoRA 的字节以及它们省下的节点数，以及核算过的优化器状态卸载；托管训练器跑的是同一套配方，用一句话说明。
**推导：** 除核算恒等式外没有别的（上面的每 GPU 账本是 6.2 的 FSDP 内存的特化；有效批量 $E = b \cdot k \cdot p$ 行，步数为 $\lfloor n / E \rfloor$，以及预热舍入的差一，$\eta / S$ 每步，在 $S = 20$ 时为 5%）。最小情形：Qwen3.8-27B 在 $N = 8$：bf16 权重分片 6.72 GB，NF4 分片 2.21 GB，分片适配器 0.23 GB，收集后工作集 4.84 GB（bf16）或 3.31 GB（NF4），边界激活 1.34 GB，合计 13.1 GB（LoRA）与 7.1 GB（QLoRA），尚未计入层内部与 NCCL；全量微调 60.7 GB。笔记本在 $N = 1$（T1）、$N = 2$（T2 对）与 $N = 8$（T3）上按组件组对照 `max_memory_allocated` 核对账本，在 15% 之内，残差加以解释。
**笔记本：**
1. 问题：一个节点上 Qwen3.8-27B 的 LoRA 是否跟随预言的内存与步时，QLoRA 是否如账本所说削减权重流量，两套工具链是否复现从零配方？
2. 模型与数据：T3 在 8× A100 40 GB 上用 FSDP2（每个解码器层然后根上 `fully_shard`，`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`，fp32 适配器，元设备初始化加秩 0 或分片加载，分布式检查点），`lm-sft-mix-v1`，全局批量 16 行、每行 1,024 词元，每 GPU 微批量 2，检查点，分块损失；臂 A1 为 bf16 LoRA 秩 16，A2 为分片安全模式下带双重量化的 QLoRA NF4，A3 为带 fp32 分片参数的 Qwen3-8B-Base 全量微调；各 40 步（10 步预热，30 步计时）；先记录 `nvidia-smi topo -m`、解析出的 Gated DeltaNet 计算核（kernel）档位，以及秩 0 内存快照。若混合模型的计算核在 FSDP2 下失败，回退到 `Qwen/Qwen3-32B`（蓝图 ch07 §7.8 风险），并带它自己的账本（$N = 8$ 时 bf16 LoRA 每 GPU 14.3 GB；全量微调 72.3 GB）。T1 缩减：在 `Qwen/Qwen3.5-0.8B-Base`（同一家族最小的混合模型）上单秩 FSDP2，LoRA 与 QLoRA 对照普通循环，以及工具链单元：7.4 配方在 PEFT 加 TRL（默认，然后对齐）与 torchtune（冻结，从其已提交日志）中各 20 步，加上 PEFT 加 TRL 上的消融（ablation）阶梯（SDPA 对照 flash attention、Liger 计算核、打包、检查点、`torch.compile`）；T2 对：两秩正确性与测得的分片因子。
3. 核对：账本的参数计数在元设备上等于 `sum(numel)`（Qwen3.8-27B 仅文本 26,895,998,464，蓝图的读数，在钉住修订上重读；Qwen3.5-0.8B-Base 的仅文本计数在撰写时从其头部读取；8B 为 8,190,735,360）；`train_flops` 在一层上复现 4:6:6:8 模式（LoRA、带检查点的 LoRA、全量、带检查点的全量），相对 `FlopCounterMode` 在 5% 之内；单秩 FSDP2 对照普通循环每步相对误差在 `1e-3` 之内，两秩对照一秩在 `1e-2` 之内（待校准）；从秩 0 保存的仅适配器检查点重新加载进单 GPU 模型，logit 在 bf16 之内；分片安全视图逐位精确往返，先收集再反量化等于单设备 `dequantize`；Gated DeltaNet 计算核对照纯 PyTorch 参考在一层上于 bf16 之内；`copy_lora_weights` 进入 PEFT 后第 0 步 logit 相对误差在 `1e-3` 之内；对齐后的 TRL 运行的 20 个损失每步相对预言机在 `rtol=1e-2` 之内，默认运行在二分点名的那一步发散。
4. 超出一个节点（T0）：从 safetensors 头部按模块分组得到的 Qwen3.5-397B-A17B 账本（`d2l.safetensors_header`，1.1；不下载权重），分别针对仅注意力、注意力加共享专家、以及每个专家上的 LoRA，各在 bf16 与 NF4 下；`d2l.min_gpus` 给出每种所需的 40 GB 卡数，`d2l.fsdp_comm_time` 加上 6.6 的派发模型给出每步通信；一张表，不是一次运行。
5. 能经受噪声的主张：A1 与 A2 的每 GPU 峰值内存在账本的 15% 之内；A2 的权重分片约为 A1 的三分之一，其步时落在 A1 的反量化开销之内（通信受限处更低）；A3 的峰值在其 19.8 GB 预言的 15% 之内，额外梯度（gradient）流量由模型预言；NVSwitch 节点上暴露的通信小，PCIe 对上大，以 `topo.txt` 所示为准；至少两个库默认值与配方不同，对齐后复现预言机轨迹；吞吐差异由点名的机制解释，五次重复的中位数与四分位距，区间重叠处不排名。
6. 复用：`d2l.launch`（6.1）、`d2l.fsdp_wrap`、`d2l.fsdp_train_step`（6.2）、`d2l.flops_per_token` 与 `d2l.mfu`（4.2；MFU 标为“仅矩阵乘”，因为 delta 规则计算核对 FLOP 计数器不可见）、`d2l.chip_specs`（5.1）、`d2l.safetensors_header`（1.1）。
**图：** `fig_lm_ft_fsdp_memory`（图：三臂与回退模型的每 GPU 预言对照测得峰值内存，带 40 GB 线）；`fig_lm_ft_fsdp_timeline`（来自剖析器的 A1 与 A2 一步计算与 NCCL 跨度）；`fig_lm_toolchain_traces`（图：预言机、默认与对齐库运行的损失对照步数，带相对差插图）。
**重述 / 前向：** 6.2 的 ZeRO-3 账本与 `fully_shard` 包装（每个状态在秩之间切开，使用前收集；阶段见 `tab_mgp-zero`）；`sec_training_systems`（链接工具链全景与 `tab_training_tools`）；`sec_software_ecosystem`（链接钉版本与许可证）。前向：无。
**练习：** 5 到 7。推导：27B 在每参数 16、10 与 6 字节、40 GB 与 80 GB 卡上全量微调所需的节点数；30% MFU 下 2 亿 LoRA 词元的 GPU 小时（$8PD = 4.1 \cdot 10^{19}$ FLOP，约 122 GPU 小时）。测量：匹配设置下两套工具链的吞吐差距；T2 卡上单 GPU 的 27B QLoRA 运行（账本为 24.2 GB）。开放：作为消融记录的配置差分（哪些旋钮改变前 20 个损失，哪些只改变速度）。
**作者笔记：**
- 模型选择（2026-11-24）：目标是 Qwen3.8-27B，与蓝图一致。其权重页写明 Apache-2.0（2026-11-24 核对），并且它是本部分的评判模型，因此本部分只点名一个 27B 模型。Qwen3-32B 保持为回退：Qwen3.8-27B 本身是 Gated DeltaNet 混合模型，因此 FSDP2 下的计算核失败需要一个同规模的稠密（dense）模型，而本部分没有别的。蓝图的逐层参数核算（64 层，隐藏大小 5,120，48 个 Gated DeltaNet 加 16 个全注意力层，词表 248,320）是从 Qwen3.8-27B 的配置读出的；作者在写下任何数字之前，在钉住修订上重读。
- 混合模型的计算核档位：Hub 计算核，然后 `flash-linear-attention`，然后纯 PyTorch 分块 delta 规则（正确、慢、吃内存、拒绝打包；日志里的警告意味着计算核未被使用）。按顺序核对：T1 上计算核对照参考，T1 上单秩 FSDP2，T2 对上两秩，然后 T3；任何失败、delta 规则层里的 NaN，或第一步远离账本，都触发回退。混合精度（mixed precision）策略不得转换 fp32 的 `A_log` 与门控归一化参数。
- 静默损坏：每个秩加载完整检查点（8 乘 54 GB）；`reshard_after_forward=False` 留下一份完整额外副本；词表 248,320 下的嵌入与头（各 2.5 GB），以及若损失不分块则 logit 回来；一个 FSDP 单元里的混合数据类型（分片安全视图为此存在）；在掩码（mask）或批量不同的臂之间比较损失；用一次 `nvidia-smi` 读数代替 `max_memory_allocated`、快照与拓扑；合并一个 27B LoRA 需要约 54 GB 主机内存，超出带内。
- 工具链：本书环境运行预言机以及 PEFT 加 TRL；Unsloth 与 Axolotl 把 `torch` 上限压在本书钉住版本以下，torchtune 已不再维护（README 横幅），因此那些臂从已提交脚本在各自环境里运行，并从日志读取（2026-10-29 决定）；正文比较限于 PEFT 加 TRL 与 torchtune，Axolotl 0.21 作为活跃替代点名，留给编辑决定；LLaMA-Factory 等处的 `template: qwen3` 必须对照 `render_chat` 逐词元核对；Unsloth 的补丁改变数值，因此容差带从三个适配器种子测出，从不逐位。
- 超出一个节点：混合专家账本是对一份已发布配置的算术（Qwen3.5-397B-A17B，Apache-2.0，约 403B 参数；头部由范围请求读取），通过对头部每组元素计数求和来核对；报告路由专家的参数份额，并说明专家并行放置属于 6.6、不再推导。不教托管微调：一句话说明托管训练器（引用 Tinker）跑这套配方，并把数据、掩码、秩与学习率（learning rate）留给用户。
- 不要重教：ZeRO 阶段与 FSDP 生命周期（`sec_sharding`、6.2）、内存账本（7.1）、量化器（7.5）、全景（`sec_training_systems`）。此处新的：分片冻结与量化状态、带通信的每 GPU 账本、分片安全码、预言机对照库的协议、混合专家的超节点账本。
- 蓝图：ch07 §7.7（配方 R7、对照本书 torch 解析的钉版本、二分协议、消融阶梯、`tab_lm_toolchain_defaults`）以及 §7.8（带数字的 D1 到 D3、FSDP2 配方、回退账本、`tab_lm_ft_fsdp_fits`、`tab_lm_ft_fsdp_comm`）。本节合并它们，分片为核心，工具链为 T1 一半；没有丢掉系统内容（卸载已核算，分片适配器与量化存储技巧保留）。
**来源：**
- 论文：[ZeRO-Infinity](https://arxiv.org/abs/2104.07857)（把优化器状态与参数卸载到 GPU 内存之外，此处核算）；[PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)（笔记本所跑的分片设计）；[QLoRA](https://arxiv.org/abs/2305.14314)（被分片的量化基座）；[LlamaFactory](https://arxiv.org/abs/2403.13372)（配置驱动的工具链）。
- 代码与文档：[`torch.distributed.fsdp.fully_shard`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)（FSDP2 API：混合精度与卸载策略）；[PEFT documentation](https://huggingface.co/docs/peft/index) 与 [TRL documentation](https://huggingface.co/docs/trl/index)（第一套工具链）；[torchtune](https://github.com/pytorch/torchtune)（第二套，冻结）；[Unsloth](https://github.com/unslothai/unsloth) 与 [Axolotl](https://github.com/axolotl-ai-cloud/axolotl)（从已提交脚本运行的包装）；[Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)（超节点账本的配置）；[Tinker](https://thinkingmachines.ai/tinker/)（跑这套配方的托管训练器；引用，不运行）。
- 课程、教程与博客：[FSDP-QLoRA](https://www.answer.ai/posts/2024-03-06-fsdp-qlora.html)（量化存储技巧以及两张卡上 70B 的记述）；[alignment handbook](https://github.com/huggingface/alignment-handbook)（作为配置文件的配方）；[Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1)。
-->
