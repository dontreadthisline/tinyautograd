# tinyautograd

MLX 之上的极简函数式 autograd 框架。只在 `mx.array` 上做薄封装:
**自己实现计算图与反向传播**, 每个算子只复用 MLX 的单算子前向与
`mx.vjp` 局部反传。

配套有一本自包含的设计之书 (Quarto, 见下方"构建本书"), 从链式法则的
数学一路讲到 Python 接口与类型系统。

## 快速上手

```python
from tinyautograd import Tensor, ops, random, value_and_grad, no_grad

def loss_fn(params: dict[str, Tensor], x: Tensor, y: Tensor) -> Tensor:
    h = ops.relu(x @ params["W1"] + params["b1"])
    o = h @ params["W2"] + params["b2"]
    return ops.mean((o - y) ** 2)

random.seed(0)
params = {
    "W1": random.normal((6, 32)) * 0.1, "b1": ops.zeros((32,)),
    "W2": random.normal((32, 3)) * 0.1, "b2": ops.zeros((3,)),
}
x, y = random.normal((8, 6)), random.normal((8, 3))
loss_and_grad = value_and_grad(loss_fn)
loss, grads = loss_and_grad(params, x, y)
with no_grad():
    params = {k: v - 0.1 * grads[k] for k, v in params.items()}
print(loss.item())
```

## API 一览

| 层 | 接口 | 说明 |
|---|---|---|
| 张量与算子 | `Tensor` + `tensor()` + `ops.*` + `random.*` | 构造张量、调用算子和抽样。随机样本是叶子，可以作为求导目标 |
| 求导 | `vjp` / `value_and_grad` / `grad` | `vjp` 直接返回结果，后两者返回可调用函数 |
| 运行时 | `eval` / `no_grad` / `detach` | 求值、暂停记录和切断依赖 |
| 扩展 | `lift` / `lift_multi` | 包装 MLX 支持局部求导的单输出或多输出函数 |

算子词汇表静态定义于 `tinyautograd/ops.py` (一行一个, 全部可见、
可补全、可跳转), 不经过任何动态代理。

## 结构

```
tinyautograd/
  tensor.py      # 张量、输入引用和操作记录
  ops.py         # 算子定义、lift 与 lift_multi
  autograd.py    # 反向剪枝与余切累加，vjp、grad、value_and_grad
  runtime.py     # 前向求值、no_grad 和 detach
  pytree.py      # Tensor 树摊平 / 同构还原
  random.py      # 随机源 (叶子, per-call 采样)
tests/           # 前向对拍 mx + 反向对拍 mx.value_and_grad + 端到端收敛
examples/demo.py # 两层 MLP 训练
docs-book/       # 设计之书 (Quarto, 自包含离线构建)
```

## 使用

```bash
uv sync                        # 或: uv run pytest tests/ -q
uv run pytest tests/ -q       # 测试
uv run python examples/demo.py
```

## 构建本书

```bash
just all    # test + 构建书 + 固定端口预览 (http://localhost:4866)
just serve  # 仅预览;  just docs 仅构建;  just stop 停止
```

书依赖 Quarto (`brew install quarto`); 数学渲染使用本地打包的 KaTeX
(取自本机 slidev 的 node_modules, 全程离线, 首次构建自动同步)。

## 设计决策速览

- 反向为函数式变换, Tensor 上无 `.backward()`/`.grad`/`requires_grad`
- 算子全部为模块函数, 无方法链 (仅中缀记法 + 元数据 property + DSL 出口)
- 图随 Python 引用存活, `no_grad` 控制建边, `detach` 返回同值的新叶子
- 后端绑定集中在 `ops.py` 和 `tensor.py`
- 类型: `PyTree[T]` 递归泛型, `grad` 和 `value_and_grad` 保留输入参数规格，返回的梯度树可能含 `None`
- 不做: module 层、优化器、vmap/compile、多设备、高阶导
