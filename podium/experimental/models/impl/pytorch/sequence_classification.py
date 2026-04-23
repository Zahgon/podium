import math

import torch
import torch.nn as nn
import torch.nn.functional as F


RNNS = ["LSTM", "GRU"]


class RNNEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim,
        hidden_dim,
        nlayers=1,
        dropout=0.0,
        bidirectional=True,
        rnn_type="GRU",
    ):
        super(RNNEncoder, self).__init__()

        self.bidirectional = bidirectional
        assert rnn_type in RNNS, f"Use one of the following: {RNNS}"
        rnn_cell = getattr(nn, rnn_type)  # fetch constructor from torch.nn
        self.rnn = rnn_cell(
            embedding_dim,
            hidden_dim,
            nlayers,
            dropout=dropout,
            bidirectional=bidirectional,
        )

    def forward(self, input, hidden=None):
        pass


class Attention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim):
        super(Attention, self).__init__()
        self.scale = 1.0 / math.sqrt(query_dim)

    def forward(self, query, keys, values):
        # Query = [BxQ]
        # Keys = [TxBxK]
        # Values = [TxBxV]
        # Outputs = a:[TxB], lin_comb:[BxV]

        # Here we assume q_dim == k_dim (dot product attention)

        pass


class AttentionRNN(nn.Module):
    def __init__(self, pretrained_embedding=None, **config):
        super(AttentionRNN, self).__init__()
        self.config = config
        self.embedding = nn.Embedding(config["vocab_size"], config["embed_dim"])

        # Copy the pretrained embeddings if they exist
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))

        self.encoder = RNNEncoder(
            config["embed_dim"],
            config["hidden_dim"],
            config["nlayers"],
            config["dropout"],
            config["bidirectional"],
            config["rnn_type"],
        )

        dim_multiplier = 1 if not config["bidirectional"] else 2
        attention_dim = dim_multiplier * config["hidden_dim"]
        self.attention = Attention(attention_dim, attention_dim, attention_dim)
        self.decoder = nn.Linear(attention_dim, config["num_classes"])

        size = 0
        for p in self.parameters():
            size += p.nelement()
        print(f"Total parameter size: {size}")

    def forward(self, input):
        pass
