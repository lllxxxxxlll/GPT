import torch
import torch.nn as nn


class GPTEmbedding(nn.Module):
    def __init__(self, vocab_size, max_seq_len, n_embd):
        super().__init__()

        # TODO 1：定义 Token Embedding
        # 形状 (vocab_size, n_embd)：行数是词表大小，一行对应一个 token 的可学习向量（初始随机，训练中更新）
        # 输入整数 ID（范围 [0, vocab_size)），查表返回对应的行向量
        self.wte = torch.nn.Embedding(vocab_size, n_embd)

        # TODO 2：定义 Position Embedding
        # 形状 (max_seq_len, n_embd)：行数是支持的最大序列长度，列数必须与 token embedding 一致才能相加
        # 输入序列长度 T 必须满足 T <= max_seq_len，否则索引越界
        self.wpe = torch.nn.Embedding(max_seq_len, n_embd)

    def forward(self, input_ids):
        #B，T获得输入tensor的维度
        B, T = input_ids.shape

        # TODO 3：
        # 位置索引 [0, 1, ..., T-1]，长度是序列长度 T（不是 batch 大小 B）
        # device 跟随 input_ids，否则与 wpe.weight 设备不一致会报错
        positions = torch.arange(0, T, device=input_ids.device)

        # TODO 4：
        # 分别得到 token 和 position embedding
        # input_ids 是 tokenizer 给出的整数索引 (B, T)，直接传入 embedding 即可查表
        # tok: (B, T, n_embd)；positions: (T,)，pos: (T, n_embd)
        tok = self.wte(input_ids)
        pos = self.wpe(positions)

        # TODO 5：通过 broadcasting 完成相加
        # (B, T, n_embd) + (T, n_embd) -> (B, T, n_embd)，位置向量自动广播到每个 batch
        out = tok + pos

        return out


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = GPTEmbedding(
        vocab_size=16,
        max_seq_len=8,
        n_embd=8,
    ).to(device)

    x = torch.tensor([
        [1, 3, 5, 7],
        [2, 3, 6, 7]
    ], device=device)

    out = model(x)

    print("Output shape:", out.shape)
    print("Output stride:", out.stride())
    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    assert out.shape == (2, 4, 8)
    assert out.device == x.device

    loss = out.square().mean()
    loss.backward()

    assert model.wte.weight.grad is not None
    assert model.wpe.weight.grad is not None

    print("PASS")