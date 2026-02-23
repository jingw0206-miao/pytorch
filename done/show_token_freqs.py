import utils
from d2l import torch as d2l
import torch
import random
import matplotlib.pyplot as plt

tokens = utils.tokenize(utils.read_time_machine())
vocab = utils.Vocab(tokens)
corpus = [token for line in tokens for token in line]
freqs = [freq for token, freq in vocab.token_freqs]
#d2l.plot(freqs, xlabel='token', ylabel='frequency', xscale='linear', yscale='log')

bigram_tokens = [pair for pair in zip(corpus[:-1], corpus[1:])]
bigram_vocab = utils.Vocab(bigram_tokens)
bigram_freqs = [freq for token, freq in bigram_vocab.token_freqs]

trigram_tokens = [triple for triple in zip(corpus[:-2], corpus[1:-1], corpus[2:])]
trigram_vocab = utils.Vocab(trigram_tokens)
trigram_freqs = [freq for token, freq in trigram_vocab.token_freqs]
d2l.plot([freqs, bigram_freqs, trigram_freqs], xlabel='token', ylabel='frequency', xscale='log', yscale='log', legend=['unigram', 'bigram', 'trigram'])
plt.show()
