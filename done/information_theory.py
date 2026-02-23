import torch
from torch.nn import NLLLoss

def nansum(x):
    return x[~torch.isnan(x)].sum()

def self_information(p):
    return -torch.log2(torch.tensor(p)).item()

def entropy(p):
    if isinstance(p, list):
        p = torch.tensor(p)
    entropy = - p * torch.log2(p)
    out = nansum(entropy)
    return out

print(entropy([0.1, 0.5, 0.1, 0.3]))
