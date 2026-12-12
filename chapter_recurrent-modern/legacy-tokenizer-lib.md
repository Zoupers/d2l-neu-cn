# 旧版分词器垫片（仅构建，不列入目录）（Legacy Tokenizer Shims (build-only, unlisted)）

<!--
本文件没有列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为
笔记本（notebook）来渲染或执行。`make lib`（`tools/build_lib.py`）
只扫描它里面的 `#@save` 代码块，`gen_notebooks.py` 则经由
`LIB_ONLY_FILES` 把它排除在外。

它保留两个方法（method）。`seq2seq.md` 里已经退役的英法翻译器
把它们挂在 `d2l.BPETokenizer` 上（2026-11-19；2026-11 那一轮删掉了
这个翻译器）：`tok['<pad>']` 把一个特殊词元（special token）映到
它的编号，`to_tokens` 把编号映到词元（token）字符串。书中没有任何
地方调用它们。它们被并进 `BPETokenizer` 的类（class）代码块
（`d2l/_blocks/<fw>/BPETokenizer.py`）。每一个使用分词器（tokenizer）
或共享测试模型的笔记本都依赖这个代码块，因此删掉它们会在没有任何
代码改动的情况下，把大约 50 个笔记本（PyTorch 与 JAX，2026-11）
标成过期（stale）（docs/build-system.md §3.4）。这个单元格与它原先
所在处的单元格逐字节相同，并且仍像原来那样追加在每一章之后，所以
代码块保持不变。到全书下一次完整重新执行时再删掉本文件。
-->

```{.python .input #seq2seq-vocab-shims}
%%tab pytorch, jax
@d2l.add_to_class(d2l.BPETokenizer)  #@save
def __getitem__(self, token):
    return self.specials[token]

@d2l.add_to_class(d2l.BPETokenizer)  #@save
def to_tokens(self, ids):
    return [self.decode([int(i)]) for i in ids]
```
