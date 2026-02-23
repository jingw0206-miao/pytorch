import torch
from d2l import torch as d2l
from torch import nn
import utils

batch_size = 256
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)

net = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))

def init_weight(m):
	if type(m) == nn.Linear:
		nn.init.normal_(m.weight, std=0.01)

net.apply(init_weight)
loss = nn.CrossEntropyLoss()
trainer = torch.optim.SGD(net.parameters(), lr=0.05)

num_epochs = 30
utils.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)
