# models/classifier.py

import torch.nn as nn
from models.embeddings import EmbeddingLayer
from models.encoder import TransformerEncoder


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        d_ff,
        num_layers,
        num_classes,
        max_len,
    ):
        super().__init__()

        self.embedding = EmbeddingLayer(vocab_size, d_model, max_len)
        self.encoder = TransformerEncoder(d_model, num_heads, d_ff, num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.encoder(x)
        cls_vector = x[:, 0, :]
        return self.classifier(cls_vector)
