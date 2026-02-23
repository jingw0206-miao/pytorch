import torch
from torch import nn
from d2l import torch as d2l
import utils

batch_size, num_steps = 32, 35
train_iter, vocab = utils.load_time_machine(batch_size, num_steps)

def get_lstm_params(num_hiddens, vocab_size, device):
    def normal(shape):
        return torch.randn(size=shape, device=device) * 0.01

    def three():
        return (normal((vocab_size, num_hiddens)),
                normal((num_hiddens, num_hiddens)),
                torch.zeros(num_hiddens, device=device))
    
    W_xf, W_hf, b_f = three()
    W_xi, W_hi, b_i = three()
    W_xc, W_hc, b_c = three()
    W_xo, W_ho, b_o = three()
#输出层参数
    W_hq = normal((num_hiddens, vocab_size))
    b_q = torch.zeros(vocab_size, device=device)
#附加梯度
    params = [W_xf, W_hf, b_f, W_xi, W_hi, b_i, W_xc, W_hc, b_c, W_xo, W_ho, b_o, W_hq, b_q]
    for param in params:
        param.requires_grad_(True)
    return params

def init_lstm_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device),
            torch.zeros((batch_size, num_hiddens), device=device))

def lstm(inputs, state, params):
    W_xf, W_hf, b_f, W_xi, W_hi, b_i, W_xc, W_hc, b_c, W_xo, W_ho, b_o, W_hq, b_q = params
    H, C = state
    outputs = []
    for X in inputs:#遍历每个step
        F = torch.sigmoid((X @ W_xf) + (H @ W_hf) + b_f)
        O = torch.sigmoid((X @ W_xo) + (H @ W_ho) + b_o)
        I = torch.sigmoid((X @ W_xi) + (H @ W_hi) + b_i)
        C_tilda = torch.tanh((X @ W_xc) + (H @ W_hc) + b_c)
        C = F * C + I * C_tilda
        H = O * torch.tanh(C)
        Y = (H @ W_hq) + b_q
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H, C)

vocab_size = len(vocab)
num_hiddens = 256
device = d2l.try_gpu()
num_epochs = 500
lr = 0.01
model = utils.RNNModelScratch(vocab_size, num_hiddens, device, get_lstm_params, init_lstm_state, lstm)
utils.train_ch8(model, train_iter, vocab, lr, num_epochs, device, use_random_iter=False, is_slow=True)
