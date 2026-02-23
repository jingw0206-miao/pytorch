import torch

t1 = torch.rand(1, 2)
t2 = torch.rand(2, 1)
t3 = torch.zeros(1, 1)
torch.matmul(t1, t2, out=t3)
print(t3.shape)
