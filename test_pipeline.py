
import torch

from data import get_batch
from embedding import GPTEmbedding
from qkv import QKVProjection


def inspect(name, t):
    print(f"\n{name}")
    print("shape:", tuple(t.shape))
    print("stride:", t.stride())
    print("contiguous:", t.is_contiguous())
    print("storage_offset:", t.storage_offset())
    print("logical bytes:", t.numel() * t.element_size())
    print("storage bytes:", t.untyped_storage().nbytes())
    print("storage ptr:", t.untyped_storage().data_ptr())
    print("tensor ptr:", t.data_ptr())


def main():
    torch.manual_seed(42)

    B, T, C, H = 2, 4, 8, 2
    D = C // H

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokens = torch.arange(64) % 16

    embedding = GPTEmbedding(16, 8, C).to(device)
    projection = QKVProjection(C, H).to(device)

    # TODO 1:
    # 调用 get_batch 得到 x、y
    # 将数据移动到 device
    # 将 x 送入 embedding 得到 hidden
    # 将 hidden 送入 projection 得到 q、k、v

    # 1.先模拟从词表中找到需要训练的token的ID的过程
    x,y = get_batch(tokens,B,T)
    # 元组需要先解包得到每个元素才能进行数据传输
    x = x.to(device=device)
    y = y.to(device=device)
    # 2.根据token的ID到词表中找到每个token对应的连续向量，这个连续向量就是token的隐藏维度
    hidden = embedding(x)
    # 3.将获取到的隐藏维度通过线性层多头融合转换成kv
    q,k,v = projection(hidden)

    assert x.shape == (B, T)
    assert y.shape == (B, T)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert hidden.shape == (B, T, C)

    inspect("hidden", hidden)

    for name, t in zip(("Q", "K", "V"), (q, k, v)):
        assert t.shape == (B, H, T, D)
        inspect(name, t)

    # TODO 2:
    # 利用 assert 验证 Q、K、V 共享同一块 Storage
    # 验证三者的 storage_offset 符合预期
    # 验证逻辑大小与底层 Storage 大小
    assert q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
    assert k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
    assert q.storage_offset() == 0
    assert k.storage_offset() == C
    assert v.storage_offset() == 2*C
    assert q.numel()*q.element_size()*3 == q.untyped_storage().nbytes()
    assert k.numel()*k.element_size()*3 == k.untyped_storage().nbytes()
    assert v.numel()*v.element_size()*3 == v.untyped_storage().nbytes()


    # TODO 3:
    # 将 q 转换成连续张量 q_contiguous
    # 验证新旧张量数值完全一致
    # 验证新张量连续且使用独立 Storage
    q_contiguous = q.contiguous()
    assert not q.is_contiguous()
    assert torch.equal(q,q_contiguous)
    assert q.untyped_storage().data_ptr() != q_contiguous.untyped_storage().data_ptr()

    inspect("Q contiguous", q_contiguous)

    # TODO 4:
    # 利用 Q、K、V 构造一个标量 loss
    # 完成 backward
    # 验证以下参数都能够得到有限且非全零的梯度：
    # embedding.wte.weight
    # embedding.wpe.weight
    # projection.c_attn.weight
    loss = torch.nn.functional.scaled_dot_product_attention(q,k,v).mean()
    loss.backward()

    assert embedding.wte.weight is not None
    assert torch.isfinite(embedding.wte.weight.grad).all()
    assert embedding.wte.weight.grad.abs().sum()>0

    assert embedding.wpe.weight is not None
    assert torch.isfinite(embedding.wpe.weight.grad).all()
    assert embedding.wpe.weight.grad.abs().sum()>0

    assert projection.c_attn.weight is not None
    assert torch.isfinite(projection.c_attn.weight.grad).all()
    assert projection.c_attn.weight.grad.abs().sum()>0




    print("\nPIPELINE PASS")


if __name__ == "__main__":
    main()
