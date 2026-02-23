import torch
x = torch.tensor([[1, 2, 3], [2, 3, 4]])
print(x.sum(0, keepdim=True))
print(x.sum(1, keepdim=True))
