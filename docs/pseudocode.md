# 书中算法的伪代码格式

以 `docs-book/05-lazy.qmd` 中的 `alg-forward` 和 `alg-backward` 为准。修订算法时保留伪代码、原有锚点和双语排版。可运行的例子另放在算法外。

## 可复制的 Quarto 模板

```markdown
::: {#alg-sum}
### [顺序求和]{.lang-zh-i}[Sequential Sum]{.lang-en-i}

::: {.lang-zh}
输入　数列 $A$。\
输出　所有元素之和。
:::

::: {.lang-en}
**Input** a sequence $A$.\
**Output** the sum of its elements.
:::

::: {.lang-zh}
$$
\begin{array}{rll}
1 & s \leftarrow 0 & \textcolor{#8a8f98}{//\; \text{空序列的和为零}} \\
2 & \mathbf{for}\; a \in A \;\mathbf{do} & \\
3 & \quad s \leftarrow s + a & \\
4 & \mathbf{return}\; s &
\end{array}
$$
:::

::: {.lang-en}
$$
\begin{array}{rll}
1 & s \leftarrow 0 & \textcolor{#8a8f98}{//\; \text{Empty sum is zero}} \\
2 & \mathbf{for}\; a \in A \;\mathbf{do} & \\
3 & \quad s \leftarrow s + a & \\
4 & \mathbf{return}\; s &
\end{array}
$$
:::
:::
```

## 约定

- 每个算法使用唯一的 `#alg-` 标识。标题、输入输出和算法体分别提供中英文。原地更新的算法将输出改写为副作用。
- 在 `$$` 内用 `array` 的 `rll` 三列排版。行号从 1 连续递增并右对齐，语句与注释左对齐。每行保留两个 `&`，末行省略 `\\`。
- 控制词用 `\mathbf`，函数和字段名用 `\mathrm`，赋值用 `\leftarrow`。每深入一层增加一个 `\quad`。缩进表示作用域。
- 第三列用 `\textcolor{#8a8f98}{//\; \text{短注释}}`。只解释容易误读的细节，长推导移到正文。
- 两种语言的行号、语句、缩进逐行一致。修改后同步检查正文引用的行号。区分有序输入和集合，尤其要核对重复输入、空输入及提前退出时的状态更新。

在仓库根目录运行 `uv run --frozen pytest -q tests/test_book.py` 和 `FORCE=1 uv run --frozen bash scripts/build-docs.sh`。检查生成页的算法标题、双语切换和注释对齐。
