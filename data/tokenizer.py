# data/tokenizer.py

from collections import Counter

def simple_tokenizer(text):
    return text.lower().split()

def build_vocab(texts):
    counter = Counter()
    for text in texts:
        counter.update(simple_tokenizer(text))

    vocab = {"[PAD]":0, "[CLS]":1, "[UNK]":2}
    for word in counter:
        vocab[word] = len(vocab)
    return vocab
