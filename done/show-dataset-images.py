import torch
from d2l import torch as d2l
from torch.utils import data
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor

training_data = datasets.FashionMNIST(
	root="data",
	train=True,
	download=True,
	transform=ToTensor()
)

test_data = datasets.FashionMNIST(
	root="data",
	train=False,
	download=True,
	transform=ToTensor()
)

def get_fashion_mnist_labels(labels):
	"""返回Fashion-MNIST数据集的文本标签"""
	text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat', 'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
	return [text_labels[int(i)] for i in labels]

def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):
	"""Plot a list of images"""
	figsize = (num_cols * scale, num_rows * scale)
	_, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize)
	axes = axes.flatten()
	for i, (ax, img) in enumerate(zip(axes, imgs)):
		if torch.is_tensor(img):
			ax.imshow(img.numpy())
		else:
			ax.imshow(img)
		if titles is not None:
			ax.set_title(titles[i])

		ax.axis('off')

X, y = next(iter(data.DataLoader(training_data, batch_size=10)))
show_images(X.squeeze(1), 2, 5, titles=get_fashion_mnist_labels(y))

import matplotlib.pyplot as plt
plt.savefig("preview.png", dpi=200, bbox_inches="tight")
print("saved preview.png")
