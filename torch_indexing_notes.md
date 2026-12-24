# PyTorch 索引与维度知识点复盘（data.py）

围绕 `get_batch` 实现过程中的困惑整理，聚焦以下几块。

主要问题在于对语法知识不熟悉，在之后的学习中让gpt注重逻辑和知识点的任务布置，在做的过程中配合cluade讲一些语法知识就好了。

## 1. `torch.randint` 的参数与合法起点

- 签名：`torch.randint(low, high, size)`，区间左闭右开 `[low, high)`，默认 dtype 为 `torch.long`。
- `size` 必须是 **tuple**，1D 要写 `(batch_size,)`，写成 int 会报 `TypeError: randint() received an invalid combination of arguments`。
- 默认**有放回**采样，允许重复起点（边界测试里 batch=2、合法起点只有 1 个就依赖这一点）。
- 获取长度的写法：`len(tokens)`、`tokens.shape[0]`、`tokens.size(0)`、`tokens.numel()`。

## 2. 张量形状的基础认知

- `(N,)` 是一维张量：一根轴，长度 N。元素是 0 维标量（如 `tensor(0)`），但共同存在一块连续内存里。
- 维度数：`(N,)` 1 维；`(行, 列)` 2 维；`tokens[0]` 是 0 维，`tokens[0].item()` 才是 Python int。

## 3. 切片 vs 高级索引（advanced indexing）

- Python 切片 `a[i:j]` 只能表示**一个连续区间**，得到一维结果；`start`/`stop` 只能是整数或 `None`，1D tensor 不能当切片边界（会抛 `TypeError: only integer tensors of a single element can be converted to an index`），0 维标量才允许。
- 高级索引 `a[idx]`：`idx` 是整数张量（这里是 `torch.long`），语义是
  `a[idx][i, j] = a[idx[i, j]]`，**输出形状 = `idx.shape`**（被索引的那一维被 `idx` 的形状替换，源张量其余维度保留，例如 `(N, D)` 被 `(2, 4)` 索引后为 `(2, 4, D)`）。
- `tokens[starts]` 不加偏移只能取到每个起点的那一个 token，形状 `(batch,)`，要窗口必须给每个起点加上 `0..seq_len-1` 的偏移。
- 切片左闭右开：从 `start+1` 开始取 `seq_len` 个，终点是 `start+seq_len+1`；`y` 的索引是 `idx + 1`，与 `x` 满足 `x[:, 1:] == y[:, :-1]`。
- 等价写法：循环 + `torch.stack([tokens[s:s+seq_len] ...])`（需要把起点转成 Python int），逻辑正确但走 Python 循环；`torch.gather` / `torch.take` 也可以。

## 4. 广播机制（broadcasting）

- 逐元素运算（`+ - * /`）时形状自动对齐，规则从最右一维开始：
  1. 维数不同，在左边补 1（`(4,)` 视作 `(1, 4)`）；
  2. 每一维要么长度相等，要么其中一个是 1（长度 1 的会被拉伸复制）；
  3. 否则报错，如 `(2, 3) + (2, 4)`：`RuntimeError: The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 1`（non-singleton 即长度不为 1 的维）。
- `starts[:, None] + torch.arange(seq_len)`：
  - `None`（即 `torch.newaxis`）在指定位置插入长度 1 的新维：`starts[:, None]` 从 `(B,)` 变 `(B, 1)`；等价 `starts.unsqueeze(1)`，逆操作是 `squeeze(1)`；`starts[None, :]` 是 `(1, B)`。
  - `(B, 1) + (S,)` → `(B, 1) + (1, S)` → `(B, S)`，结果为 `result[b, t] = starts[b] + t`。
  - 口诀：`(batch, 1) + (seq_len,)` 是"每一行加同一个向量"的标准写法。
- 广播用于逐元素运算，与矩阵乘法 `@` / `torch.matmul` 的规则无关。
- 辅助函数：`torch.broadcast_shapes(...)` 可直接查看广播后的形状。

broadcasting这部分最难理解，有一些tensor形状变化的原因就是需要适配broadcasting，在本例中核心过程就是

```
starts[:,None]+torch.arrange(4)
```

结合tensor.py查看tensor形状变化，可以画个简单动画再丰富一下

## 5. 为什么用 `idx` 而不是循环取数

- 语义上结果相同；差别在执行方式。
- `tokens[idx]` 是一次张量算子调用：C++ 层一次性分配并 gather 全部元素；GPU 上对应一次 kernel launch，按 batch/seq 并行；CPU 上也省掉 Python 层每次循环的调用开销。
- 循环写法在 `batch_size` 大或张量在 GPU 上时，每次迭代都有 Python 开销、每次索引都触发一次算子调用/同步。
- 纯张量写法对 `torch.compile`、数据管道的追踪更友好。

## 6. "输出形状由 idx 决定"是框架规则

- 不是 Python 语法，也不是 PyTorch 独有。Python 里 `a[...]` 只是调用 `a.__getitem__(...)`，具体行为由类型实现决定；内置 `list` 只接受整数和 slice（`[1,2,3][[0,1]]` 直接 TypeError）。
- 这套"整数数组下标 + 输出形状随索引形状"的规则源自 **NumPy** 的 advanced indexing，PyTorch 为了兼容 NumPy 照搬；JAX、CuPy 同样遵循。
- 同一套 `__getitem__` 约定还包括：整数下标降维、slice 保维、`None` 加维、布尔掩码筛选、`x[:, 1:]` 混合索引。
