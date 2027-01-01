# 跨深度的残差流（The Residual Stream across Depth）
:label:`sec_lm_residual_stream`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“14.7 The Residual Stream across Depth · T2”）。
蓝图：docs/llm/blueprints/ch14_architectures.md section 14.7。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 前置归一化（pre-norm）在残差流（residual stream）随深度增长时稀释每一层的贡献，跨若干条流或在更早层上的学到混合，只有当混合被约束以保全恒等路径（identity path）时才把它恢复回来。
**开篇：** Qwen3-0.6B 的隐藏状态（hidden state）范数（norm）逐层增长，而每一层的更新大小大致不变，因此靠后的层以更小的比例改变这条流。具体例子是开篇单元：加载的 Qwen3-0.6B 每层的残差均方根与更新均方根，比率随深度下降。开放问题：深度是否在被浪费，宽度会不会是更好的购买？
**要教的内容：**
- 前置归一化下的范数增长：L 层之后的期望平方范数，对独立更新像 L 增长，对对齐更新像 L 的平方增长，因此均方根在 L 的平方根与 L 之间增长，一层的贡献被其倒数稀释；后置归一化（post-norm）与流外变体（`tab_modern-recipe` 的 OLMo 行）作为放弃恒等路径的替代。
- 超连接（hyper-connections）：n 条并行残差流，由按词元（token）学到的矩阵（matrix）混合（扩展、混合、写回）；无约束混合矩阵跨深度的乘积按几何增长或消失；流形约束版本（mHC）用几次 Sinkhorn 迭代把混合矩阵投影到双随机集合上，使乘积的谱范数（spectral norm）至多为 1 并保全流均值；访存代价（n 为 4 时每词元约 20d 对照普通残差的 3d）以及把它藏起来的计算核（kernel）。
- 注意力残差（Attention Residuals）：每一层的输入是全部更早输出的凸组合（convex combination），权重（weight）来自伪查询对照归一化键（key），取分块形式（Kimi K3 的 8 块各 12 层加嵌入（embedding）源），存储 N d 而不是 L d；输入是凸组合，因此除非注意力（attention）把权重放在上一输出上，否则没有恒等路径。
- DenseFormer 的深度加权平均与值残差（value residuals）作为指针（各一处差异；延伸阅读笔记本有其来源）。
**推导：** 双随机矩阵在乘积下封闭，谱范数至多为 1，并固定均匀向量（vector）（`eq_lm_res_ds`）；无约束乘积由谱半径（spectral radius）的 L 次幂从下界住（范数的 `eq_lm_res_growth`）。最小情形：L 96 层上 n 4 条流，种子 0：无约束 B_l 等于 I 加 0.1 乘高斯噪声（打印乘积范数对 L 的对数，展示奇异值（singular value））；对取指数的高斯 logit 做 20 次 Sinkhorn 迭代（列和在 1e-6 之内，行残差 r_20 对照迭代次数），乘积谱范数至多 1 加 L r_20，均值漂移至多 L r_20 乘范数；受约束乘积的第二奇异值衰减。Sinkhorn 本身是一道练习。
**笔记本：**
1. 问题：约束是否在相等词元下加宽稳定学习率（learning rate）范围并压平范数剖面，它在访存上花费什么？
2. 模型（model）与数据：参考模型在 138M 的配方；两个实验臂（arm），前置归一化以及带四条流与 20 次 Sinkhorn 迭代的 mHC，无约束超连接与分块注意力残差（N 约 L 除以 8，至少 4 块）作为已提交日志上可选的第三与第四臂；三个峰值学习率（配方的 {1, 2, 4} 倍；若预算允许则用蓝图的 {0.5, 1, 2, 4}），相同词元（每次运行约 8 分钟），处处种子 0，基线（baseline）在配方速率上再用种子 1 与 2；不稳定性预注册为非有限损失（loss），或在第 100 步之后损失超过其更早最小值超过 0.5 奈特（nat）（4.2 的判据）。
3. 度量：最终损失对照速率；每层残差均方根与梯度（gradient）范数；相对前置归一化的每秒词元与峰值内存；`d2l.stable_lr_range`（最终损失落在该变体最佳的两个 sigma 之内且稳定的速率）。
4. 核对：带恒等映射的 `HyperConnection(n=1)` 等于前置归一化的 `d2l.TransformerBlock`（1e-6）；带类恒等初始化的 n 份复制扩展复现基线（1e-5）；mHC 列和（1e-6）、非负性、在 1,000 个随机词元上报告的行残差；乘积封闭；`AttnRes` 凸性、块大小 1 等于完整形式、在线 softmax（online softmax）合并等于直接计算（1e-6）；参数计数对照带 `hc_mult` 与 `attn_res` 扩展的 `config_stats`。
5. 能经受噪声的主张：mHC 下更平的范数剖面；稳定范围仅在超出两倍因子被分辨时才不同；两个 sigma 之内的损失打平就是打平；无约束混合仅当预注册判据触发时才在更高速率上不稳定。
6. 复用部件：`d2l.train_lm_steps`（14.2）、`d2l.load_reference_model`、`d2l.load_qwen3`（开篇探针）、`d2l.TransformerBlock`、`d2l.GPT`、`d2l.config_stats`、`d2l.paired_bootstrap`。
7. T1 缩减：宽度 256、12 块，在 20M 词元切片上，每个变体两个速率以及两个基线种子（约 15 分钟）；T2 上的超连接臂以一半微批量、加倍累积运行（四条流把残差激活大约乘四）。工件 `lm-arch-residual-logs`。
**图：** `fig_lm_residual_mixing`（一条流对照若干条带混合矩阵，以及对更早输出的分块注意力）；`fig_lm_res_variants`（损失对照速率、残差均方根对照层、梯度范数对照层、吞吐与内存）（图）；`fig_lm_res_product`（跨深度的乘积范数，无约束对照双随机）（图）。表 `tab_lm_res_cost`、`tab_lm_res_released`（按模型的 `hc_mult`、`hc_sinkhorn_iters`、`mhc`、`hc_count`、`attn_res_block_size`）。
**重述 / 前向：** `sec_transformer-block`（前置归一化对照后置归一化以及信号传播论证，一句）；`sec_init_param` 与 `subsec_variance_across_depth`（方差增长以及 1 除以 2L 平方根的残差缩放，当作给定）；1.6 的残差流作为工作空间；`tab_modern-recipe`（OLMo 行）；4.2 的不稳定性判据。前向：无。
**练习：** 8。推导：独立对照对齐更新的范数增长以及第 64 层的稀释因子（约第 2 层的 0.18）；多遍对照单遍混合的每词元访存（20d、10d、3d）；封闭与谱范数证明；分块注意力残差代价对照块数；Sinkhorn 在两次或五次迭代中的收敛。测量：T1 上流数取 {2, 4, 8} 对照访存；乘积的第二奇异值。开放：mHC 下相等参数时深度对照宽度；一份比较深度加权平均、值残差与注意力残差的备忘录。
**作者笔记：**
- 与蓝图的差异：两个臂加可选第三臂（蓝图在四个速率上跑四个变体，16 次运行）；三个速率；DenseFormer 与值残差是指针，来源在延伸阅读笔记本。已交付证据只从配置读取：DeepSeek V4-Flash、V4-Pro 与 V4.1-Flash 中 `hc_mult` 4 带 20 次 Sinkhorn 迭代，GLM-5.3-Flash 中的 `mhc`，Qwen3.8-Flash-Next 中的 `hc_count` 4，Kimi K3 中的 `attn_res_block_size` 12；mHC 论文早于 V4 发布。
- 更多流不是免费容量（激活随 n 缩放）。有限 Sinkhorn 只是近似双随机，残差随深度复合；约束保全的是流均值，不是每一条流。残差均方根在 n 流变体之间不可比；比较均值读出。注意力残差的粒度（层对照子层）以及零伪查询初始化（均匀权重）是建模选择；实现前读 arXiv 2603.15031 §2，因为没有找到公开参考实现（K3 仓库可能带建模代码）。
- 回退：若无法匹配精确的 mHC 参数化，测试性质并记录偏差（论文 §3）；若超连接臂超过 38 GiB，把微批量改为四分之一，然后 n 2，然后更少层或 `torch.compile`；若稳定性事件稀少，只为基线把速率网格按 8 扩展，或在 T1 使用 24 块；若 16 次运行超出预算，除基线外丢掉最低速率。
- 库新增：`d2l.sinkhorn(logits, iters=20, eps=1e-6)`；`d2l.HyperConnection(n, d, mode='hc'|'mhc', sinkhorn_iters=20)`（形状 B 乘 T 乘 n 乘 d 的 X；按词元扩展、混合与写回，如 V4.1 的方程 2；断言性质，不断言常数）；`d2l.AttnRes(num_layers, d, block=None)`；`d2l.ResidualGPT(variant, vocab, d, H, Hkv, L, ...)`，变体 `prenorm`、`hc`、`mhc`、`attnres`、`attnres_block`、`dwa`、`value_residual`；`d2l.depth_diagnostics(model, batch)`；`d2l.stable_lr_range(runs, tol)`。细节：蓝图 ch14 §14.7。
**来源：**
- 论文：[Hyper-Connections](https://arxiv.org/abs/2409.19606)（带学到混合的若干条残差流）；[mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)（由 Sinkhorn 施加的双随机约束；§3 为参数化）；[Attention Residuals](https://arxiv.org/abs/2603.15031)（对更早层输出的注意力，分块形式；§2 为粒度与初始化）；[Value Residual Learning](https://arxiv.org/abs/2410.17897) 与 [DenseFormer](https://arxiv.org/abs/2402.02622)（指针）；[Kimi K3](https://arxiv.org/html/2607.24653v1)（§2.2、§5.2.2：93 层上的分块注意力残差）；[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)（交付带四条流的 mHC）与 [DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1)（§2.4.1，单遍形式与方程 2）。
- 代码与文档：[Kimi-K3 repository](https://github.com/MoonshotAI/Kimi-K3)（工件；检查是否有建模代码）；[moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) 与 [deepseek-ai/DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)（配置字段）。
- 课程、教程与博客：[Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)（稳定性消融（ablation）与学习率扫描）；[Stanford CS336, Spring 2026](https://cs336.stanford.edu/)（架构与超参数（hyperparameter）讲义）；Sebastian Raschka，[The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)（各次发布中的归一化放置）。
-->
