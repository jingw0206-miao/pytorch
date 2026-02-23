import torch
from d2l import torch as d2l

X = torch.normal(0, 1, (3, 1))
W_xh = torch.normal(0, 1, (1, 4))
H = torch.normal(0, 1, (3, 4))
W_hh = torch.normal(0, 1, (4, 4))

H_next = X @ W_xh + H @ W_hh
print(H_next)

H_n = torch.cat((X, H), 1) @ torch.cat((W_xh, W_hh), 0)
print(H_n)
