import torch
from torch import nn
import utils
from d2l import torch as d2l

batch_size, num_steps = 32, 35
train_iter, vocab = utils.load_time_machine(batch_size, num_steps)

vocab_size = len(vocab)
num_inputs = vocab_size
num_hiddens = 256
device = d2l.try_gpu()
lr = 0.01
num_layers = 2
num_epochs = 500
lstm_layer = nn.LSTM(num_inputs, num_hiddens, num_layers)
model = utils.RNNModel(lstm_layer, vocab_size)
model = model.to(device)
utils.train_ch8(model, train_iter, vocab, lr, num_epochs, device, is_slow=True)
