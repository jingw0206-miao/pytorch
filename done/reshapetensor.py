import torch

tensor = torch.ones(2, 3)
t1 = tensor.reshape(-1, 1)
print(t1)
