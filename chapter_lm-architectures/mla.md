# 潜在注意力与跨层键值共享（Latent Attention and Cross-Layer KV Sharing）
:label:`sec_lm_mla`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“14.3 Latent Attention and Cross-Layer KV Sharing · T1”）。
蓝图：docs/llm/blueprints/ch14_architectures.md section 14.3。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 键（key）与值（value）的低秩（low-rank）潜在量可以在解码（decode）时吸收进查询（query）与输出投影，因此缓存为每个词元（token）持有一个小向量（vector），当且仅当旋转位置被留在吸收路径之外。
**开篇：** Qwen3-8B 的分组查询注意力（grouped-query attention, GQA）缓存仍按层存储八个头的键与值，每词元 147,456 字节；每词元一个宽度 512 的潜在量会把它降到 1,152 字节，但似乎每一步都要付一次再展开。具体例子是开篇算术：DeepSeek-V3 展开后的键与值在 61 层上会是每词元 4,997,120 字节；其潜在量是 70,272，少 71 倍，并且比 Qwen3-8B 的 GQA 少 2.1 倍。开放问题：一个已有的 GQA 模型（model）能否被转换？
**要教的内容：**
- 多头潜在注意力（multi-head latent attention, MLA）：一次下投影到秩为 r 的潜在量 c，带宽度 d_r 的解耦旋转切片，键与值的上投影，以及把键上投影吸收进查询、把值上投影吸收进输出投影，从而把解码变成宽度为 r 加 d_r 的单头多查询注意力（multi-query attention, MQA）；吸收是重排，从不是预先合并（把 W_O 与 W_UV 合并大 3.7 倍）。
- 为何旋转位置编码（rotary position embedding, RoPE）挡住吸收：上投影之后，旋转坐在两个因子之间并依赖位置差，因此吸收后的查询会依赖位置；解耦切片单独携带旋转，代价为 d_r 除以 r 加 d_r（576 中的 64，约 11%）。
- 三种策略下每上下文（context）词元每层的解码代价与算术强度（arithmetic intensity）（展开缓存、每步再展开潜在量约 120 倍浮点运算（FLOP）、吸收）；预填充（prefill）是另一种权衡（吸收花费展开的约 3.4 倍注意力（attention）浮点运算，因此预填充按展开运行）。
- 跨层共享（一份缓存由相邻层读取；借用者对照所有者的键旋转其查询）以及用键与值投影的联合、可选激活感知的奇异值分解（singular value decomposition, SVD）加一段短恢复，转换已训练的 GQA 检查点（checkpoint）。
**推导：** 吸收恒等式（`eq_lm_mla_absorb`）以及为何因子之间的旋转打破它（`eq_lm_mla_rope`）；激活感知的联合低秩分解（`eq_lm_mla_awsvd`，用 X 转置乘 X 的 Cholesky 因子做白化，在 X 等于 I 时退化为无数据的联合 SVD）。最小情形：正文中两个维度 8 的头、潜在量 4；代码中 d 256、H 8、d_n 32、d_r 16、d_v 32、r 64、r_q 96，带随机种子，显式与吸收在 fp64 下一致到 1e-10、在 fp32 下相对误差 1e-5，三种策略一致，`MLACache.bytes()` 等于 L(r plus d_r) 乘字节乘 n，上投影之后的 RoPE 对照忽略位置的吸收相差一阶相对误差，并且 `config_stats(DeepSeek-V3).cache_bytes_per_token` 精确为 70,272。
**笔记本：**
1. 问题：显式路径与吸收路径在 bf16 下是否一致，吸收 MLA 解码在何种上下文与批量下胜过相同查询宽度的 8 键值头 GQA 层？
2. 模型与数据：DeepSeek-V3 维度上的一层（d 7,168、H 128、r 512、r_q 1,536、d_n 128、d_r 64、d_v 128），随机 bf16 权重（weight）；实验臂（arm）为 GQA 128:8（`d2l.GQAAttention`）、MLA 展开缓存、潜在再展开、吸收；n 取 {1K, ..., 32K}，批量取 {1, 4, 16}；50 步预热与 200 步计时，用 CUDA 事件与图，五次重复；把步时拟合为 tau0 加 tau1 n b，以及由 `d2l.chip_specs()` 给出的 5.3 解码模型预测（A100 行预测 MLA 每上下文词元约快 2 倍；重算）。
3. 转换：Qwen3-0.6B 由联合 SVD 在秩 r 取 {32, 64, 128, 256, 512} 转换，对照其原来的每词元 1,536 个数，带预言机 SVD、无数据联合 SVD 以及在 64K 词元校准切片上的激活感知 SVD，保留顶部 rope 对（MHA2MLA 的发现，未核实），并以 GPT-2 124M（无 RoPE）作为转换干净的对照；0 与 200 步恢复（参考数据上 AdamW 2e-5），八段 1,024 词元段落，r 128 处三个恢复种子。可选的第三次测量：MLA、GQA 与两层共享在宽度 256 从零训练，两个种子。
4. 核对：预填充展开然后解码吸收等于一次完整前向（fp32 下 1e-5）；`d2l.MLAAttention` 对照 Transformers 的 `DeepseekV3Attention` 且 `rope_scaling=None`（1e-5，交错 RoPE 标志匹配）；吸收链的 bf16 偏差连同其测得容差一并报告；`CrossLayerKV(share=2)` 把字节减半，`share=1` 复现输出（1e-6）；满秩 `joint_svd_kv` 相对误差在 1e-5 之内；满秩 `mha_to_mla` 在 1e-4 之内复现 GPT-2 的 logit。
5. 能经受噪声的主张：路径在 bf16 下于测得地板之内相等；延迟交叉出现在各臂最小–最大范围不重叠之处，并对 tau1 做自助法；转换曲线带段落上的配对区间，激活感知方法可能打平（报告为打平）。
6. 复用部件：`d2l.GQAAttention`、`d2l.rope`、`d2l.load_qwen3`、`d2l.config_stats`、`d2l.chip_specs`、`d2l.ServingModel`、`d2l.paired_bootstrap`、`attn_factory` 接缝。
7. 全程 T1（至多 10 GiB）；工件 `lm-arch-mla-conversion`（JSON：秩、每词元每层缓存元素、方法、带与不带恢复的损失（loss）、种子）。
**图：** `fig_lm_mla_absorb`（显式路径与吸收路径的数据流，带解耦旋转切片）；`fig_lm_mla_latency`（三种批量下四个实验臂的解码步时对照上下文，带 5.3 预测）（图）；`fig_lm_mla_conversion`（按转换方法的损失对照秩，带与不带恢复）（图）。表 `tab_lm_mla_strategies`（V3 与 Kimi K2 维度）、`tab_lm_mla_cache_released`。
**重述 / 前向：** `subsec_kv-cache-low-rank`（低秩前提以及 GPT-2 键与值的预言机 SVD；那里点名 MLA 及其秩，点名解耦 RoPE 但不推导）；`sec_mdl-svd-low-rank`（Eckart–Young，最优秩 r 误差）；`sec_positional-information`（旋转恒等式 R_t 转置乘 R_s 等于 R_(s minus t)）；5.3 的解码模型；12.6 与 12.7 作为对照（训练之后的压缩）。前向：无。
**练习：** 7。推导：两条路径的每词元浮点运算；MLA 模型的缓存字节（V2 为 69,120，V3 为 70,272，GLM-5 为 89,856）；吸收强度越过 A100 脊点（ridge point）的头数（约 90 个头）；GQA 到 MLA 的秩论证（r 等于 2 H_kv d_h）；解耦代价 11.1% 以及为何 NoPE MLA（Kimi Linear）避开它。测量：转换曲线上潜在维度对照损失；交叉预测对照测量。开放：从零实验臂中两层共享一个潜在量；Qwen3-0.6B 上的部分 RoPE（保留 32 对中的 8 对）。
**作者笔记：**
- 三个陷阱按顺序：带再展开的潜在缓存花费吸收浮点运算的约 120 倍（V3 维度下每上下文词元每层 33.6M 对照 278,528）；吸收是重排，不是预先合并；128 头时吸收强度约每字节 242 浮点运算，使解码在带宽充裕的芯片上变为计算受限（64 头的 K2 坐得更低）。在 bf16 之前先在 fp32 与 fp64 验证，那里吸收链更长、误差更大。
- 字段语义：`num_key_value_heads` 对 MLA 是兼容字段；`mla_use_nope` 保留 rope 槽（即使在 Kimi K3 中每词元仍是 576 个数），读形状；不带恢复的转换是能力探针，不是结果；跨层借用者必须与所有者的键一致地旋转查询。
- 硬件：SDPA 在 Ada 上没有 576 宽头的融合计算核（kernel），因此测量使用 math 或 efficient 后端并写明“未融合”；FlashMLA 的 2026-09-30 发布去掉了 Hopper，目标是 Blackwell 与昇腾，因此测得延迟是上界；若缺少 `chip_specs()` 行，用一次大拷贝测带宽、用一次大矩阵乘测浮点运算；批量 16 与 n 32K 的展开臂可能放不下（丢掉该单元）；Transformers 的 `DeepseekV3Attention` 签名可能变化（小配置、钉住版本）。
- 与蓝图的差异：转换目标是 Qwen3-0.6B（本书自己的检查点），并以 GPT-2 作为无 RoPE 对照，而不是只用 GPT-2；部分 RoPE 的处理在撰写时决定（按 MHA2MLA 保留顶部对，或以 NoPE 形式转换再恢复）。
- 库新增：`d2l.MLAAttention(d, num_heads, dn, dr, dv, r, rq=None, *, rope_base=10000.0, nope=False)`，带 `forward(x, cache=None, mode='expanded'|'absorbed', pos=0)`；`d2l.MLACache`（`append`、`bytes()`）；`d2l.mla_decode_cost(H, dn, dr, dv, r, n, *, strategy, bytes_per=2) -> dict(flops, bytes, intensity)`；`d2l.CrossLayerKV(share)` 与 `d2l.cla_gpt(vocab, d, H, Hkv, L, share)`；`d2l.joint_svd_kv(W_k, W_v, r, *, calib=None)`；`d2l.mha_to_mla(attn, r, *, calib=None)`。细节：蓝图 ch14 §14.3。
**来源：**
- 论文：[DeepSeek-V2](https://arxiv.org/abs/2405.04434)（MLA 与解耦 RoPE）；[DeepSeek-V3](https://arxiv.org/abs/2412.19437)（规模上的 MLA，所用维度）；[Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981)（跨层共享）；[MHA2MLA](https://arxiv.org/abs/2502.14837)（带部分 RoPE 与联合 SVD 的转换；其报告的节省按论文引用）；[TransMLA](https://arxiv.org/abs/2502.07864)（GQA 到 MLA 转换，秩论证）；[You Only Cache Once](https://arxiv.org/abs/2405.05254)（解码器–解码器缓存共享，一句）；[Kimi K3](https://arxiv.org/html/2607.24653v1)（带输出门的 NoPE MLA；形状 576 乘 7,168 的 `kv_a_proj_with_mqa`）。
- 代码与文档：[`modeling_deepseek_v3.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py)（预言机）；[FlashMLA](https://github.com/deepseek-ai/FlashMLA)（生产计算核及其硬件目标）。
- 课程、教程与博客：[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)（解码强度）；Alex Smola，[MLSS efficiency lecture](https://alex.smola.org/posts/45-mlss-efficiency/)（矩阵吸收与字节预算）；[CMU 11-868, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/)（键值缓存讲义）。
-->
