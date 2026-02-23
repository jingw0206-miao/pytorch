import utils
import torch
from torch import nn
from d2l import torch as d2l

batch_size, num_steps = 32, 35
train_iter, vocab = utils.load_time_machine(batch_size, num_steps)

def get_params(num_hiddens, vocab_size, device):
    def normal(shape):
        return torch.randn(size=shape, device=device) * 0.01
    def three():
        return (normal((vocab_size, num_hiddens)), 
                normal((num_hiddens, num_hiddens)), 
                torch.zeros(num_hiddens, device=device))
    W_xz, W_hz, b_z = three()#更新门参数
    W_xr, W_hr, b_r = three()#重置门参数
    W_xh, W_hh, b_h = three()#候选隐藏层参数
    #输出层参数
    W_hq = normal((num_hiddens, vocab_size))
    b_q = torch.zeros(vocab_size, device=device)
    #附加梯度
    params = [W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q]
    for param in params:
        param.requires_grad_(True)
    return params

def init_gru_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device), )

def gru(inputs, state, params):
    print('gru:', len(params))
    W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q = params
    H,  = state
    outputs = []
    #inputs形状:num_steps * batch_size * num_hiddens
    for X in inputs:
        Z = torch.sigmoid((X @ W_xz) + (H @ W_hz) + b_z)
        R = torch.sigmoid((X @ W_xr) + (H @ W_hr) + b_r)
        H_tilda = torch.tanh((X @ W_xh) + ((R * H) @ W_hh) + b_h)
        H = Z * H + (1 - Z) * H_tilda
        Y = H @ W_hq + b_q
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H, )

net = utils.RNNModelScratch(len(vocab), 256, 'cpu', get_params, init_gru_state, gru)
lr, num_epochs = 0.01, 500
utils.train_ch8(net, train_iter, vocab, lr, num_epochs, 'cpu', use_random_iter=False)
