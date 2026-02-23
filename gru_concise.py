from d2l import torch as d2l
import torch
import utils
from torch import nn

batch_size, num_steps = 32, 35
train_iter, vocab = utils.load_time_machine(batch_size, num_steps)

vocab_size = len(vocab)
num_inputs = vocab_size
num_hiddens = 256
device = d2l.try_gpu()
lr = 0.01
num_epochs = 500
gru_layer = nn.GRU(num_inputs, num_hiddens)
model = utils.RNNModel(gru_layer, vocab_size)
model = model.to(device)
utils.train_ch8(model, train_iter, vocab, lr, num_epochs, device, is_slow=True)
