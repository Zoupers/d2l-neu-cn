# HyperParameters 基类（仅构建，不列入目录）（HyperParameters Base Class (build-only, unlisted)）

<!--
本文件没有列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为笔记本（notebook）来渲染或执行：`make lib`（`tools/build_lib.py`）只扫描它里面的 `#@save` 代码块，`gen_notebooks.py` 则经由
`LIB_ONLY_FILES` 把它排除在外。它在 `LIB_ONLY_EARLY_FILES` 里，因此这个类会在带编号的各章之前发出：`Module`、`DataModule`、`Trainer` 和 `SGD`
在 :numref:`sec_oo-design` 里于导入时继承 `d2l.HyperParameters`。本书并不展示这个类（审稿发现 OO-2：不要只为随后被替换而展示一个桩）。它唯一的方法 `save_hyperparameters`，
在 `chapter_appendix-tools-for-deep-learning/utils.md` 里讲授并保存，
带有 `@d2l.add_to_class(d2l.HyperParameters)`，`build_lib.py` 会把它合并进这个类体。
-->

<!-- 不渲染；它设定类文档字符串（docstring）里 “Defined in” 的后缀。 -->
:label:`sec_utils`

```{.python .input}
class HyperParameters:  #@save
    """The base class of hyperparameters."""
```
