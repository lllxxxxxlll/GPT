# PyTorch Embedding 知识点复盘（embedding.py）

围绕 `GPTEmbedding` 实现过程中的困惑整理，聚焦以下几块。

## 1. Embedding 的核心作用

- 模型的输入是离散的整数 ID（如 `[[1, 3, 5, 7], ...]`），整数本身没有连续语义，不能直接送进线性层。Embedding 做的是**离散 ID → 稠密向量**的映射。
- 一张 embedding 表本质是一个形状为 `(num_embeddings, embedding_dim)` 的矩阵，**第 i 行就是 ID=i 对应的向量**。查表就是按 ID 取行：对每个位置取 `W[input_ids[b, t]]`。
- 数学上等价于 one-hot 向量乘 `W`（`one_hot(id) @ W` 恰好挑出一行）；实际实现直接按索引取行，O(1) 且不做 one-hot 乘法。
- 表里的每个数都是**可学习参数**（`nn.Parameter`），初始随机，没有语义；训练时梯度回传到被索引到的行，行向量才逐渐学出表示；训练充分后，语义相近的 token 对应的行向量会在空间中靠近。
- ID 与 token 的对应由 tokenizer 的词表决定，不是 PyTorch 定义的；训练与推理必须用同一个 tokenizer。具体哪个 token 分到哪个号是任意的，只要求"同一 token 固定同一号，且号在 `[0, vocab_size)` 内"。

## 2. `nn.Embedding` 的参数与调用

- 签名：`nn.Embedding(num_embeddings, embedding_dim, ...)`，参数位置对应 `(词表大小, 每行向量长度)`，即 `(vocab_size, n_embd)`。
- `num_embeddings` 必须是 **int**，且就是 `vocab_size` 本身，不需要再换算；写成除法得到的 float 会报 `TypeError: 'float' object cannot be interpreted as an integer`。
- `embedding_dim` 同时是整个模型的隐藏维度 `n_embd`。
- 调用：`emb(input_ids)`，输入是整型张量（通常 `torch.long`），**输出形状 = 输入形状 + `(embedding_dim,)`**：`(B, T)` → `(B, T, n_embd)`；`(T,)` → `(T, n_embd)`；单个整数 → `(n_embd,)`。
- embedding 内部会对输入张量的**每个元素**查表，不需要也不应该先对 `input_ids` 做切片/索引（`input_ids[]` 是语法错误）。
- 索引越界（存在 id ≥ `num_embeddings`）会报 `IndexError: index out of range in self`。

## 3. 为什么用 `nn.Embedding` 而不是普通张量

- 只有作为 `nn.Module` 子模块定义的 embedding，其 `weight` 才会注册进 `model.parameters()`，随 `.to(device)` 移动、能被优化器更新、`loss.backward()` 后会得到 `.grad`。
- 通过 `emb.weight` 访问权重，形状 `(num_embeddings, embedding_dim)`，是 `nn.Parameter`。
- `loss.backward()` 后 `.grad` 是与权重同形状的稠密张量，但**只有本次前向被索引到的行才有非零梯度**，没被用到的行梯度为 0（如测试中 token id 0 和位置 4~7 未出现）。

## 4. Token Embedding 与 Position Embedding 的分工

- 仅有 token embedding 没有顺序信息：attention 对位置是置换不变的，"猫追狗"和"狗追猫"会得到同样的输入向量集合。
- `wte`（word/token embedding）回答"这是什么词"；`wpe`（position embedding）回答"它在第几位"。两者逐元素相加得到"第 t 个位置上的这个 token"的表示。
- 两张表的形状：
  - `wte`: `(vocab_size, n_embd)` —— 行数对应词表容量，不等于输入里实际出现的 token 数；
  - `wpe`: `(max_seq_len, n_embd)` —— 行数是模型支持的**最大序列长度上限**，与 `vocab_size` 无关；列数必须同样是 `n_embd` 才能相加。
- 约束：输入序列长度 `T <= max_seq_len`，否则位置索引越界；位置编码是 GPT 式的可学习参数，不是 sin/cos 公式。
- 参数总数 = `vocab_size * n_embd + max_seq_len * n_embd`（本例 `16*8 + 8*8 = 192`）。

## 5. `torch.arange` 构造位置索引

- 签名：`torch.arange(start=0, end, step=1, *, dtype=None, device=None)`，区间**左闭右开**，返回 `[start, end)` 的等差序列；`start=0` 时可省略。
- 默认 dtype 为 `torch.long`（int64），正好满足 embedding 的整数索引要求，不用手动转换。
- 位置索引长度应为序列长度 **`T`**，不是 batch 大小 `B`：每个 batch 样本共用同一套位置 `[0, 1, ..., T-1]`。
- **device 必须与 `input_ids` 一致**：`torch.arange` 默认建在 CPU；`wpe.weight` 在 `.to(device)` 后位于目标设备，CPU 索引去索引 GPU 张量会报设备不一致错误。写成 `torch.arange(T, device=input_ids.device)`，用 `input_ids.device` 而不是硬编码设备。

## 6. 相加时的广播与 stride

- `tok` 形状 `(B, T, n_embd)`，`pos` 形状 `(T, n_embd)`；按右对齐补 1 规则：`(B, T, n_embd) + (1, T, n_embd)`，第 1 维被复制到 `B`，结果 `(B, T, n_embd)`。
- 广播只处理"缺维度或维度为 1"的情况，不处理"维度不同"——这也是 `wte` 与 `wpe` 的 `embedding_dim` 必须相同的原因。
- `+` 生成新的连续张量，`out.stride()` 为 `(T * n_embd, n_embd, 1)`（本例 `(32, 8, 1)`）；对比：用 `expand` 得到的张量在扩展维上 stride 为 0，不占新内存。用 `+` 无需手动 `repeat`/`expand`。
- 调试时可临时 `print` 各中间张量的 `.shape` 和 `.device` 核对对齐关系。
