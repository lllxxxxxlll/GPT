import torch
import torch.nn as nn


class QKVProjection(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()

        assert n_embd % n_head == 0

        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # TODO 1：定义融合的 QKV 投影层
        self.c_attn = nn.Linear(n_embd,3*n_embd)

    def forward(self, x):
        B, T, C = x.shape

        # TODO 2：完成 QKV 投影
        qkv = self.c_attn(x)

        # TODO 3：拆分 Q、K、V
        q, k, v = torch.chunk(qkv,3,dim=-1)

        # TODO 4：转换为 [B,H,T,D]
        q = q.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        k = k.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        v = v.view(B,T,self.n_head,self.head_dim).transpose(1,2)

        return q, k, v


if __name__ == "__main__":
    model = QKVProjection(n_embd=8, n_head=2)
    x = torch.randn(2, 4, 8, requires_grad=True)

    q, k, v = model(x)

    for name, tensor in zip(
        ["Q", "K", "V"], [q, k, v]
    ):
        print(name, tensor.shape)
        print("stride:", tensor.stride())
        print("contiguous:", tensor.is_contiguous())

        assert tensor.shape == (2, 2, 4, 4)

    # 验证拆分及多头布局的正确性
    reconstructed = torch.cat([
        t.transpose(1, 2).reshape(2, 4, 8)
        for t in (q, k, v)
    ], dim=-1)

    assert torch.allclose(
        reconstructed, model.c_attn(x)
    )

    loss = sum(t.square().mean() for t in (q, k, v))
    loss.backward()

    assert x.grad is not None
    assert model.c_attn.weight.grad is not None

    print("PASS")