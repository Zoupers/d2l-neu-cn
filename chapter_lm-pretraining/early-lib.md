# 预训练：导入时的库代码（仅构建，不列入目录）（Pretraining: Import-Time Library Code (build-only, unlisted)）

<!--
本文件没有列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为笔记本（notebook）来渲染或执行：`make lib`（`tools/build_lib.py`）只扫描它里面的 `#@save` 代码块，`gen_notebooks.py` 则经由 `LIB_ONLY_FILES` 把它排除在外。它位于 `LIB_ONLY_EARLY_FILES`，因此它的代码块会在编号章节之前发出：`d2l.PretrainConfig`（:numref:`sec_lm_reference_model`）是一个 `dataclasses.dataclass`，所以库必须在定义该类之前导入 `dataclasses`。页面在自己的导入单元格里导入该模块，不带 `#@save`：一个不定义任何名字的已保存导入会落入 `_preamble` 新鲜度分片（freshness shard），而全书每一个笔记本都依赖它，从而把它们全部标成过期（stale）。
-->

<!-- 不渲染；它设定文档字符串（docstring）的 "Defined in" 后缀。 -->
:label:`sec_lm_data_path`

## 普通 JSON 值（Plain JSON Values）

`_jsonable` 把一份配置（一个 dataclass 或 namedtuple，里面可以有元组）变成普通的 JSON 值；本章用这种方式存放每一份结果的配置，并在加载时比较它。

```{.python .input #early-lib-plain-json-values}
%%tab pytorch
import dataclasses  #@save

def _jsonable(x):
    """x as plain JSON values (tuples become lists, namedtuples dicts)."""
    if hasattr(x, '_asdict'):
        x = x._asdict()
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x
```
