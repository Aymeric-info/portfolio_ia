import torch.nn as nn
import torch
import math
from transformer_block import TransformerBlock

class Encoder(nn.Module):
    def __init__(self,
                 emb_dim,
                 vocab_size,
                 num_transformers,
                 max_lenght):
        super().__init__()

        self.emb_dim = emb_dim
        self.vocab_size = vocab_size
        self.num_transformers = num_transformers
        self.max_lenght = max_lenght

        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.transformers = nn.ModuleList(
            [TransformerBlock(emb_dim) for _ in range(num_transformers)]
        )

        # positional embedding
        self.pos_emb = torch.zeros((max_lenght, emb_dim))
        positions = torch.arange(0, max_lenght).reshape((max_lenght, 1))
        self.pos_emb[:, 0::2] = torch.sin(positions * torch.exp(torch.arange(0, emb_dim, 2).float() * (-math.log(10000.0) / emb_dim)))
        self.pos_emb[:, 1::2] = torch.cos(positions * torch.exp(torch.arange(0, emb_dim, 2).float() * (-math.log(10000.0) / emb_dim)))
    
    def forward(self, input):
        out = self.embedding(input)
        out = out + self.pos_emb[:out.shape[1], :]
        
        for layer in self.transformers:
            out = layer(out, out, out)
        
        return out