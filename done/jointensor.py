import torch

tensor = torch.ones(1, 1)
t1 = torch.cat([tensor, tensor, tensor], dim=1)
print(f"{t1}\n{t1.dtype}")
