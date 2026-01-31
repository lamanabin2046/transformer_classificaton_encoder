# data/dataset.py

import torch
from torch.utils.data import Dataset
from data.tokenizer import simple_tokenizer


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def encode(self, text):
        tokens = ["[CLS]"] + simple_tokenizer(text)
        ids = [self.vocab.get(tok, self.vocab["[UNK]"]) for tok in tokens]

        # padding / truncation
        if len(ids) < self.max_len:
            ids += [self.vocab["[PAD]"]] * (self.max_len - len(ids))
        else:
            ids = ids[:self.max_len]

        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.encode(self.texts[idx]), torch.tensor(self.labels[idx])
