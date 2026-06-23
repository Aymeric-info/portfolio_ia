import torch.nn as nn
import torch
import math
from selfattention import SelfAttention
from transformer_block import TransformerBlock

class DecoderBlock(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.masked_attention = SelfAttention(emb_dim, masked=True)
        self.norm = nn.LayerNorm(emb_dim)
        self.transformer = TransformerBlock(emb_dim)
    
    def forward(self, input, encoder_out):
        query = self.masked_attention(input, input, input)
        query = self.norm(query + input)
        out = self.transformer(query, encoder_out, encoder_out)
        return out


class Decoder(nn.Module):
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
        self.decoders = nn.ModuleList(
            [DecoderBlock(emb_dim) for _ in range(num_transformers)]
        )
        self.linear = nn.Linear(emb_dim, vocab_size)
        self.softmax = nn.Softmax(dim=2)

        # positional embedding
        self.pos_emb = torch.zeros((max_lenght, emb_dim))
        positions = torch.arange(0, max_lenght).reshape((max_lenght, 1))
        self.pos_emb[:, 0::2] = torch.sin(positions * torch.exp(torch.arange(0, emb_dim, 2).float() * (-math.log(10000.0) / emb_dim)))
        self.pos_emb[:, 1::2] = torch.cos(positions * torch.exp(torch.arange(0, emb_dim, 2).float() * (-math.log(10000.0) / emb_dim)))
    
    def forward(self, input, encoder_out):
        out = self.embedding(input)
        out = out + self.pos_emb[:out.shape[1], :]
        
        for layer in self.decoders:
            out = layer(out, encoder_out)
        
        out = self.linear(out)
        
        return self.softmax(out)