import torch

tensor = torch.ones(2, 3)
tensor_sum = tensor.sum()
summ = tensor_sum.item()
print(f"{summ}, {type(summ)}")
