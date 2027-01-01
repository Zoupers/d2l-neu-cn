# 草稿模型与多词元预测（Drafters and Multi-Token Prediction）
:label:`sec_lm_drafters`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“12.5 Drafters and Multi-Token Prediction · T2 (T1 reduced)”）。
蓝图：docs/llm/blueprints/ch12_inference.md section 12.3；docs/llm/blueprints/ch14_architectures.md section 14.8。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 读取目标自身隐藏状态（hidden state）的草稿模型（drafter）比对齐更好的独立模型（model），与模型一起训练的预测头是随模型交付的这样的草稿模型。
**开篇：** 读者有 12.4 的草稿模型，代价比接近 0.15，并知道没有更小的 Qwen3 兄弟可以为 Qwen3-0.6B 起草。开篇单元打印 Qwen3-0.6B 的字节账本，拆成块（881 MB）与绑定头（311 MB），任何带全词表头的草稿模型都要付，然后打印免费 n 元草稿模型在对话上对照引用段落提示的接受。问题是草稿模型应当读什么、它可以花费多少；收尾问题是与模型一起训练的头改变什么。
**要教的内容：**
- 用一个验证器（verifier）起草的三种方式：独立模型；目标最后特征上独立预测位置 `t + k` 的头（Medusa）；读取目标特征加采样词元（token）的小型自回归头（EAGLE），带 EAGLE-3 的多层特征融合、直接词元预测与训练时测试，以及缩小的草稿词表，因为对小目标头主导代价。
- 树验证：带祖先掩码（mask）与位置 id 的草稿树，经由 12.1 的原语一遍验证；作为行走的贪心接受；保持精确性的多孩子采样规则（12.4 的练习）；来自测得准确率（accuracy）的静态树与来自草稿模型置信度的动态树；为何正确的树随批量缩小。
- 在目标自身生成上训练草稿模型（重新生成的文本、在线特征、对目标的 KL）、它所需的数据缩放，以及 2000 万词元预算能与不能展示什么。
- 作为预训练（pretraining）目标的多词元预测：训练期间预测接下来 `k` 个词元、部署时作为草稿模型复用的头（DeepSeek-V3 的模块；Qwen3.5 交付一个头）；按深度的教师强制接受；2026 变体（P-EAGLE 的单遍多词元草稿模型、DFlash）作为只差一处的指针。
- 混合目标不能回滚：Gated DeltaNet 层把每一个词元折进固定状态（state），因此被拒绝的后缀不能靠递减位置撤销；快照与重算选项及其字节。
**推导：** 无（重述 12.4 的接受统计；树的期望接受长度是节点匹配概率之和，因此最佳 `N` 节点树取 `N` 个最可能的节点）。
**笔记本：**
1. 问题：特征级草稿模型是否在相等代价下比在相同词元上训练的独立草稿模型接受更多词元，Qwen3.5-2B 交付的多词元头按深度如何比较？12.1 解码器中的目标 Qwen3-0.6B，在三层暴露隐藏状态。
2. T2（一块 A100 40 GB）：用目标重新生成 2000 万词元的回答（非思考，模型卡的采样），训练 EAGLE 风格草稿模型（`n_unroll` 1 与 3）、四个 Medusa 头，以及用词元级（token-level）蒸馏（distillation）训练的 1.03 亿参数独立草稿模型，三轮（epoch），带预热与余弦的 AdamW；T1：已提交 200 万词元分片上一轮。
3. 在批量 1 评估 n 元、独立草稿模型、Medusa 链与树、EAGLE 链与树在 `N` 属于 {8, 16, 32, 64} 的 `τ`、`α_i` 与 `S`，贪心与采样；然后树大小规则的 `S` 对照批量属于 {1, 4, 16, 32}。
4. B 部分（T1）：Qwen3.5-2B 头（`mtp_num_hidden_layers = 1`，从 safetensors 头读取的 15 个张量），约 45 行实现；三项任务上深度 1 到 3 的教师强制接受；若钉住版本加载 Qwen3.5，对照 vLLM 报告的接受验证。
5. 能经受噪声的主张：`τ` 排序为 n 元 < Medusa < 独立草稿模型 ≤ EAGLE（方向；EAGLE 胜过独立的主张需要配对区间在两个训练种子下都排除零）；批量 1 下树高于链，墙钟收益如预测随批量缩小；交付头的接受随深度下降，第一个位置远高于其余（待测）。
6. 复用部件：带 `hidden_layers`、`verify(tree=...)`、`commit(path=...)` 的 `FastGenerator`（12.1）；`d2l.sd_accept`、`d2l.speculative_generate`、`d2l.spec_speedup_model`（12.4）；用于 Qwen3.5-2B 的 `d2l.load_hf`（1.1）；`d2l.paired_bootstrap`（1.5）；训练循环的 `sec_adamw` 与 `sec_scheduler`，不回顾。
**图：** `fig_lm_draft_heads`（一个目标上的三个草稿模型：各自读什么、其头坐在哪里）；`fig_lm_draft_tree`（六节点树、其祖先掩码与位置 id）；（图）按草稿模型、任务与采样器的接受长度带区间，以及每个草稿模型在其最佳树下 `S` 对照批量。
**重述 / 前向：** 12.4 的接受模型；`sec_language-model`（多词元头所推广的下一词元目标）；`sec_transformer-block`（草稿模型复用的块）；`chap_modern_rnn`（为何循环状态不能被截断，一句）。前向：14.1（作为配置字段的多词元头）。
**练习：** 6 到 8。核对：Qwen3-0.6B 上词表 32,000 与 151,936 的 EAGLE 风格头的每草稿步字节与 `c`，以及 Qwen3-4B 上。核对：`parents = [−1, 0, 0, 1, 1, 2]` 的祖先掩码与位置偏移。推导：期望接受计数是节点匹配概率之和，无需独立，以及独立性把两个节点排错的两头例子。推导：`K` 个未绑定 Medusa 头的代价，以及四个头花费一次 EAGLE 步的词表大小。测量：从 50 万到 2000 万词元的数据缩放，从前两点做对数线性预测（T1：前两点）。测量：展开深度 1、2、3 对照深度 3 接受，符号从训练–推理（inference）不匹配预测。开放：对 Qwen3.5-0.8B 做教师强制评估的草稿模型，或其 Gated DeltaNet 层的状态快照变体，带每起草词元的字节；或 Qwen3.5-0.8B 为 Qwen3.5-4B 起草，二者状态都回滚（一个分词器（tokenizer）；两个模型在 bf16 下都放进一个 15 GiB 槽）。
**作者笔记：** 在目标自身对留出提示的贪心或采样续写上评估草稿模型，从不在训练文本或教师强制的人工文本上；在重新生成的文本上训练，这就是 EAGLE-3 重新生成的原因。拒绝之后草稿模型从已验证的目标特征重启（提交不变量被测试）。树掩码或位置差一会让节点注意到兄弟；掩码测试抓住它。始终在 `τ` 旁边报告 `N` 与验证代价。混合模型的多词元头给出教师强制接受，不是端到端加速；Qwen3.5 头的最终范数前或后输入没有文档，对照 vLLM 经验确定，两种选择的深度 1 接受差距被展示。EAGLE-3 的损失（loss）、掩码布局与特征输入必须与其论文第 3 节及 EAGLE 训练器对齐；笔记本说明其简化在何处不同，不主张复现已发表加速（Medusa、EAGLE-3 与 DeepSeek-V3 的数字带其模型与硬件引用，仅供定向）。可选参考草稿模型 `AngelSlim/Qwen3-4B_eagle3` 在运行时下载，从不提交（按其许可证文件为 Apache-2.0，无 Hub 标签）。重新生成主导 T2 预算；把词元减到放得下，并把数据缩放练习移到已提交日志。独立草稿模型在这里训练，不发布；凡与已发布头比较之处都说明。T1 缩减标志 `TIER='t1'`：已提交 200 万词元分片、一轮、每任务 16 个提示、`n_unroll = 3`、`N` 属于 {8, 16} 的树，以及打印在现场行旁边的已提交 T2 表。不要重教：12.4 的规则、Transformer 块、AdamW。库新增：`d2l.DraftTree`、`d2l.build_static_tree`、`d2l.expand_dynamic_tree`、`d2l.tree_accept_greedy`、`d2l.tree_accept_sampling`、`d2l.MedusaHeads`、`d2l.MedusaSpeculator`、`d2l.EagleDrafter`、`d2l.EagleSpeculator`、`d2l.build_draft_vocab`、`d2l.MTPHead.from_qwen35`、`d2l.MTPSpeculator`、`d2l.regenerate_corpus`、`d2l.train_drafter`；工件：重新生成的分片（`lm-inference-regen-r1-2m`）、三个检查点（checkpoint）、接受轨迹、Qwen3.5 头轨迹。蓝图 ch12 12.3 有分类表、推导 D1 到 D3、训练设定细节（微批量 8,192 词元，因为 65,536 词元批量的全词表 logit 需要 20 GB）与练习草图。
**来源：**
- 论文：[Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)（独立头、树注意力（attention）、典型接受）；[EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)（特征级起草以及为何采样词元必须是输入）；[EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858)（置信度驱动的树）；[EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)（多层特征、直接词元预测、训练时测试）；[Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)（作为自推测复用的预训练目标）；[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（多词元预测模块及其报告的接受）；[SpecInfer](https://arxiv.org/abs/2305.09781)（带多步推测采样的树验证）；[Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding](https://arxiv.org/abs/2402.12374)（硬件感知的树构造）；[P-EAGLE](https://arxiv.org/abs/2602.01469) 与 [DFlash](https://arxiv.org/abs/2602.06036)（2026 草稿模型，作为只差一处的指针引用；标题在摘要页确认）。
- 代码与文档：[EAGLE](https://github.com/SafeAILab/EAGLE)（草稿模型及其训练器）；[SpecForge](https://github.com/sgl-project/SpecForge)（为服务引擎训练 EAGLE-3 草稿模型）；[Qwen3.5 vLLM recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)（交付头如何打开）。
- 课程、教程与博客：vLLM，[EAGLE-3 speculative decoding on AMD Instinct](https://vllm.ai/blog/2026-07-13-eagle-3-amd-instinct)（一种配置中的 2026 草稿模型景观）；[EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/)（草稿模型分类）。
-->
