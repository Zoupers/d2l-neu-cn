# 自然语言预训练术语（本批）

本文件只记这一批（GloVe、子词、相似度与类比、BERT，以及仅构建的旧版 Transformer 库）第一次敲定、且 `i18n/zh-glossary.md` 里还没有的译法。不要并回主术语表。模型名与数据集名不译：GloVe、word2vec、fastText、BERT、GPT、ELMo、WordPiece、WikiText-2、PTB、BookCorpus、RoBERTa、ELECTRA、DeBERTa。

## 词嵌入与 GloVe

| 英文 | 中文 |
|---|---|
| word embedding | 词嵌入（word embedding） |
| word vector | 词向量（word vector） |
| skip-gram | 跳元模型（skip-gram）；不要写成「跳字模型」 |
| continuous bag of words, CBOW | 连续词袋（continuous bag of words, CBOW） |
| center word | 中心词（center word） |
| context word | 上下文词（context word） |
| context window | 上下文窗口（context window） |
| negative sampling | 负采样（negative sampling） |
| global vectors for word representation, GloVe | 全局向量（global vectors for word representation, GloVe）；后文写 GloVe |
| co-occurrence | 共现（co-occurrence） |
| multiset | 多重集（multiset） |
| multiplicity | 重数（multiplicity） |
| squared loss | 平方损失（squared loss） |
| pointwise mutual information, PMI | 点互信息（pointwise mutual information, PMI） |
| noise word | 噪声词（noise word） |
| asymmetric / symmetric | 非对称（asymmetric）/ 对称（symmetric） |

## 子词

| 英文 | 中文 |
|---|---|
| subword embedding | 子词嵌入（subword embedding） |
| fastText | fastText（不译） |
| WordPiece | WordPiece（不译） |
| character $n$-gram | 字符 $n$ 元语法（character $n$-gram） |
| inflected form | 屈折形式（inflected form） |
| morphology | 形态学（morphology） |
| case（语言学的格） | 格（case）；字母大小写仍写「大小写（case）」 |
| out of vocabulary, OOV | 词表外（out of vocabulary, OOV） |
| end-of-word symbol | 词尾符号（end-of-word symbol） |
| morpheme | 语素（morpheme） |
| in-vocabulary | 词表内（in-vocabulary） |
| SentencePiece | SentencePiece（不译） |

## 相似度与类比

| 英文 | 中文 |
|---|---|
| analogy | 类比（analogy） |
| cosine similarity | 余弦相似度（cosine similarity） |
| $k$-nearest neighbors | $k$ 近邻（$k$-nearest neighbors） |
| distributional similarity | 分布相似度（distributional similarity） |
| polysemous / polysemy | 多义词（polysemous word）/ 一词多义（polysemy） |
| sense | 义项（sense） |
| social stereotype | 社会刻板印象（social stereotype） |
| static embedding | 静态嵌入（static embedding） |
| contextual embedding | 上下文嵌入（contextual embedding） |
| vector arithmetic | 向量算术（vector arithmetic） |
| named entity | 命名实体（named entity） |

## BERT

| 英文 | 中文 |
|---|---|
| next sentence prediction, NSP | 下一句预测（next sentence prediction, NSP） |
| segment embedding | 片段嵌入（segment embedding） |
| sentence pair | 句对（sentence pair） |
| sentiment analysis | 情感分析（sentiment analysis） |
| natural language inference, NLI | 自然语言推断（natural language inference, NLI）；不要写成「自然语言推理」 |
| bidirectional | 双向（bidirectional） |
| context-independent | 与上下文无关（context-independent） |
| context-sensitive | 对上下文敏感（context-sensitive） |
| task-specific | 针对任务（task-specific） |
| task-agnostic | 与任务无关（task-agnostic） |
| BERT input sequence | BERT 输入序列（BERT input sequence） |
| token embedding | 词元嵌入（token embedding） |
| semantic role labeling | 语义角色标注（semantic role labeling） |
| coreference resolution | 共指消解（coreference resolution） |
| named entity recognition | 命名实体识别（named entity recognition） |
| question answering | 问答（question answering） |
| state of the art | 最高水平（state of the art） |
| text tagging | 文本标注（text tagging） |
| binary classification | 二分类（binary classification） |
| self-attention head | 自注意力头（self-attention head） |
| dynamic masking | 动态掩盖（dynamic masking） |
| replaced-token detection | 被替换词元检测（replaced-token detection） |
| disentangled attention | 解耦注意力（disentangled attention） |
| smoke test | 冒烟测试（smoke test） |
| underrepresented | 代表性不足（underrepresented） |

## 仅构建的旧版库

| 英文 | 中文 |
|---|---|
| post-LN | 后置层归一化（post-LN） |
| primitive | 原语（primitive） |
| histogram | 直方图（histogram） |
| signature | 函数签名（signature） |
| name collision | 同名冲突（name collision） |
| release（发布版图书） | 发布版（release） |
