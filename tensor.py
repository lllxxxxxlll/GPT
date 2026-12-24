import torch
starts = torch.tensor([[3],
                       [4]])
B, T = starts.shape
print("this b, t: ",B," ",T)               # torch.Size([2])
print(starts[:, None].shape)      # torch.Size([2, 1])
print(torch.arange(4).shape)      # torch.Size([4])
idx = starts[:, None] + torch.arange(2)
print(idx)                        # 看矩阵内容
print(idx.shape)                  # torch.Size([2, 4])

# 对照反例：两个都不能对齐时
torch.zeros(2, 3) + torch.zeros(2, 4)   # RuntimeError: size mismatch
torch.broadcast_shapes((2, 1), (4,))    # 直接查广播后的形状 -> (2, 4)