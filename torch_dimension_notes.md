传递

# PyTorch 维度与形状知识点复盘（data.py / embedding.py / qkv.py）

围绕三层实现中的维度含义与形状变化整理，聚焦以下几块。

## 1. 核心维度字母

- 贯穿三层的五个维度：`B`（batch，一次处理几个样本）、`T`（序列长度，每条样本的 token 数）、`C`（隐藏维度，代码里的 `n_embd`）、`H`（头数，`n_head`）、`D`（每个 head 的维度，`head_dim`）。
- data.py 里的 `seq_len` 就是后续的 `T`，只是取 batch 时叫序列长度；`batch_size` 就是 `B`。
- 张量之外的维度参数：
  - `N`：语料 token 总数，即 `tokens` 的长度（一维张量的第 0 维），不属于 batch 张量的形状；
  - `vocab_size`：词表大小，决定 token ID 的取值范围 `[0, vocab_size)`，也是 `wte` 的行数；
  - `max_seq_len`：模型支持的最大序列长度，是 `wpe` 的行数，约束 `T <= max_seq_len`。
- 关系：`C = H × D`；`__init__` 中 `assert n_embd % n_head == 0`，`head_dim = n_embd // n_head`；融合 QKV 投影的输出是 `3C`。
- 各处示例配置：
  - data.py：`tokens = torch.arange(64) % 16`，`N = 64`，`B = 2`，`T = 4`；
  - embedding.py：`vocab_size = 16, max_seq_len = 8, n_embd = 8`，输入 `(2, 4)`，输出 `(2, 4, 8)`；
  - qkv.py：`n_embd = 8, n_head = 2, head_dim = 4`，输入 `(2, 4, 8)`，输出 Q/K/V 各 `(2, 2, 4, 4)`。

| 字母            | 含义            | 代码参数 / 来源                | 示例值 |
| --------------- | --------------- | ------------------------------ | ------ |
| `B`           | batch 大小      | `batch_size`                 | 2      |
| `T`           | 序列长度        | `seq_len`                    | 4      |
| `C`           | 隐藏维度        | `n_embd` / `embedding_dim` | 8      |
| `H`           | head 数量       | `n_head`                     | 2      |
| `D`           | 每 head 维度    | `n_embd // n_head`           | 4      |
| `N`           | 语料 token 总数 | `len(tokens)`                | 64     |
| `vocab_size`  | 词表大小        | `wte` 行数                   | 16     |
| `max_seq_len` | 最大序列长度    | `wpe` 行数                   | 8      |

## 2. data.py：token 序列 → `(B, T)` 样本对

- `tokens` 形状 `(N,)`，一维整型张量（`torch.long`），每个元素是一个 token ID。
- 窗口起点：`starts = torch.randint(0, high, (batch_size,))`，`high = len(tokens) - seq_len`。
  - 区间左闭右开 `[0, N - T)`，最大起点 `N - T - 1`，保证 `start + T` 仍落在目标序列的合法下标内（目标是右移一位）。
  - `size` 必须是 tuple，`(batch_size,)` 表示一维、长度为 `B`；默认有放回采样，允许重复起点。
- 广播构造窗口：`idx = starts[:, None] + torch.arange(seq_len)`。
  - `starts[:, None]`（即 `unsqueeze(1)`）从 `(B,)` 变 `(B, 1)`；`torch.arange(T)` 形状 `(T,)`；右对齐后 `(B, 1) + (1, T)` → `(B, T)`，且 `idx[b, t] = starts[b] + t`。
- 用高级索引一次取完：`x = tokens[idx]`，输出形状由 `idx` 决定，为 `(B, T)`，等价于把每个窗口拼成一批。
- 目标：`y = tokens[idx + 1]`，形状同为 `(B, T)`；满足 `x[:, 1:] == y[:, :-1]`，即每个位置的预测目标就是下一个 token。
- 这一层的输出是整数 ID 张量 `(B, T)`，`T` 与 `B` 在这里确定，`C` 要到 embedding 才出现。

## 3. embedding.py：`(B, T)` → `(B, T, C)`

- `wte = nn.Embedding(vocab_size, n_embd)`，权重形状 `(vocab_size, C)`；输入 `input_ids (B, T)`，对每个 ID 查一行，输出 `tok (B, T, C)`。
- `wpe = nn.Embedding(max_seq_len, n_embd)`，权重形状 `(max_seq_len, C)`；位置索引 `positions = torch.arange(T, device=input_ids.device)`，形状 `(T,)`，输出 `pos (T, C)`。
- 位置索引长度是 `T` 而非 `B`，所有样本共用同一套位置 `0..T-1`；`device` 跟随 `input_ids`，避免与 `wpe.weight` 设备不一致。
- 相加：`out = tok + pos`；`(B, T, C) + (T, C)` 按右对齐补维成 `(B, T, C) + (1, T, C)`，位置维被广播复制到 `B` 个样本，结果 `(B, T, C)`。
- 相加生成新的连续张量，`out.stride()` 为 `(T*C, C, 1)`（示例 `(32, 8, 1)`）。
- 约束：`T <= max_seq_len`，否则位置索引越界；`wte` 与 `wpe` 的最后一维都必须是 `C` 才能相加。
- 参数总量 `vocab_size*C + max_seq_len*C`（示例 `16*8 + 8*8 = 192`）。
- 这一层输出的 `C` 就是 qkv 层线性投影的输入维度 `in_features`。

## 4. qkv.py：`(B, T, C)` → Q/K/V `(B, H, T, D)`

- 融合投影：`self.c_attn = nn.Linear(n_embd, 3 * n_embd)`，权重 `(3C, C)`；`nn.Linear` 只作用最后一维且逐 token 独立，`(B, T, C)` → `qkv (B, T, 3C)`（示例 `(2, 4, 24)`）。
- 最后一维 `3C` 按 `[Q(C) | K(C) | V(C)]` 排列。
- 拆分：`q, k, v = torch.chunk(qkv, 3, dim=-1)`，各自 `(B, T, C)`。`chunk` 第二个参数是块数；`torch.split` 第二个参数是每块大小（写 `3` 会切成 8 块）。`chunk`/`split`/切片返回的都是 view，不拷贝数据。
- 拆头：`view(B, T, H, D)`，把最后一维 `C` 拆成 `H × D`（示例 `(2, 4, 2, 4)`）。`view` 按行优先解释内存，`C` 拆成 `(H, D)` 时第 `h` 个 head 取 `[h*D : (h+1)*D]`。
- 换位：`transpose(1, 2)`，`(B, T, H, D)` → `(B, H, T, D)`（示例 `(2, 2, 4, 4)`）。
  - 目的：让 `T` 和 `D` 处在最后两维，下一步 `q @ k.transpose(-2, -1)` 对最后两维做矩阵乘得到 `[B, H, T, T]`，`B` 和 `H` 作为 batch 维并行处理各样本、各 head。
  - 若保持 `(B, T, H, D)`，最后两维是 `(H, D)`，矩阵乘得到的是 head 之间的乘积，语义错误。
- stride 与连续性：`q` 的 stride 为 `(96, 4, 24, 1)`，对应地址 `b*96 + h*4 + t*24 + d*1`。
  - `d` 连续（+1）；换 head 跳过 `D = 4`；换 token 跳过一个 token 的 `3C = 24`；换样本跳过 `T*3C = 96`。
  - 因为逻辑维度顺序里 `H` 在 `T` 前，但内存顺序里 `T` 跨度更大，`is_contiguous()` 为 `False`；`transpose` 只改形状和 stride，不搬数据。
  - 需要物理连续时用 `.contiguous()`（发生拷贝）或 `.reshape()`（必要时自动拷贝）；对普通非连续张量直接 `view` 可能报错。
- 可逆性：`t.transpose(1, 2).reshape(B, T, C)` 先换回 `(B, T, H, D)` 再把 `H × D` 合并回 `C`，三个结果 `cat(dim=-1)` 后应等于 `c_attn(x)`，验证拆头与重排没有丢失或错位。
- 之后 attention 的典型形状链：`q @ k.transpose(-2, -1)` → `(B, H, T, T)`；`softmax(dim=-1)` 在最后一个 `T`（key 维）上归一化；`attn @ v` → `(B, H, T, D)`；`transpose(1, 2).reshape(B, T, C)` 合并回 `(B, T, C)`。

## 5. 贯穿三层的形状表（示例 B=2, T=4, C=8, H=2, D=4）

| 阶段        | 代码                  | 形状                   | 说明                                    |
| ----------- | --------------------- | ---------------------- | --------------------------------------- |
| 语料        | `tokens`            | `(64,)`              | 一维 token ID，`torch.long`           |
| 起点        | `starts`            | `(2,)`               | `randint(0, 64-4, (2,))`              |
| 输入 / 目标 | `x`, `y`          | `(2, 4)`             | `y` 相对 `x` 右移一位               |
| token 向量  | `wte(input_ids)`    | `(2, 4, 8)`          | 输出形状 = 输入形状 + `(C,)`          |
| 位置向量    | `wpe(positions)`    | `(4, 8)`             | 行取 `0..T-1`                         |
| 输入表示    | `tok + pos`         | `(2, 4, 8)`          | 广播复制到 `B`，stride `(32, 8, 1)` |
| 融合 QKV    | `c_attn(x)`         | `(2, 4, 24)`         | 最后一维 `C → 3C`                    |
| 拆分        | `chunk(qkv, 3, -1)` | Q/K/V 各 `(2, 4, 8)` | 按最后一维三段切                        |
| 拆头        | `view(B, T, H, D)`  | `(2, 4, 2, 4)`       | `C` 拆成 `H × D`                   |
| 换位        | `transpose(1, 2)`   | `(2, 2, 4, 4)`       | stride `(96, 4, 24, 1)`，非连续       |

## 6. 形状变化的判断方式

- 先看操作作用在哪些维度上：
  - `nn.Linear`、`nn.Embedding` 的向量维都是最后一维（Linear 变换最后一维，Embedding 在末尾追加 `C`）；
  - 矩阵乘 `@` / `torch.matmul` 作用最后两维，其余维度作 batch 广播；
  - `softmax` / `mean` 等归约按 `dim` 参数指定的维度；
  - 高级索引 `a[idx]` 的输出形状由 `idx.shape` 决定。
- 再选形状操作：
  - `view` / `reshape`：只重新分组已有维度，不改变元素顺序（如把 `C` 拆成 `H, D`，或把 `H, D` 合并回 `C`）；
  - `transpose` / `permute`：重新排列维度的先后顺序，只改 stride、不搬数据；
  - `squeeze` / `unsqueeze` / `None`：增删长度为 1 的维度，常用于适配广播。
- 参数类型：`view` 等形状参数必须是 `int`；Python 的 `/` 结果恒为 `float`（`8 / 2 == 4.0`），整除用 `//`，或直接使用 `self.n_head`、`self.head_dim` 等已保存的整数。
