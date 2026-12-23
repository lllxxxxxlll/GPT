import torch


def get_batch(tokens, batch_size, seq_len):
    # TODO 1:
    # 随机生成 batch_size 个合法的起始位置
    l = len(tokens)
    high = l-seq_len
    starts = torch.randint(0,high,(batch_size,))

    # TODO 2:
    # 根据起始位置构造输入序列
    idx = starts[:,None]+torch.arange(seq_len)
    x = tokens[idx]

    # TODO 3:
    # 根据起始位置构造监督目标
    idx = starts[:,None]+torch.arange(seq_len)+1
    y = tokens[idx]

    return x, y


if __name__ == "__main__":
    torch.manual_seed(42)

    tokens = torch.arange(64) % 16
    x, y = get_batch(tokens, 2, 4)

    print("x:", x)
    print("y:", y)

    assert x.shape == (2, 4)
    assert y.shape == (2, 4)
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])

    # 边界测试：只存在一个合法起始位置
    x, y = get_batch(torch.arange(5), 2, 4)

    assert torch.equal(x[0], torch.arange(4))
    assert torch.equal(y[0], torch.arange(1, 5))

    print("PASS")