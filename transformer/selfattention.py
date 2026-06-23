import torch
import torch.nn as nn
import math

class SelfAttention(nn.Module):
    def __init__(self, emb_dim, heads=8, masked=False):
        super().__init__()

        self.emb_dim = emb_dim
        self.heads = heads
        self.masked = masked

        assert self.emb_dim % self.heads == 0
        self.heads_dim = self.emb_dim // self.heads

        self.toqueries = nn.Linear(self.emb_dim, self.emb_dim, bias=False)
        self.tokeys = nn.Linear(self.emb_dim, self.emb_dim, bias=False)
        self.tovalues = nn.Linear(self.emb_dim, self.emb_dim, bias=False)

        self.linear = nn.Linear(self.emb_dim, self.emb_dim, bias=False)

    def forward(self, queries, keys, values):
        batch_size = queries.shape[0]
        queries_len = queries.shape[1]  # can be different of keys_len but keys_len = values_len
        keys_len = keys.shape[1]

        queries = self.toqueries(queries)
        keys = self.tokeys(keys)
        values = self.tovalues(values)

        # for multi-head attention : (batch, num_tokens, emb_dim) --> (batch, num_tokens, heads, heads_dim)
        queries = queries.reshape(batch_size, queries_len, self.heads, self.heads_dim)
        keys = keys.reshape(batch_size, keys_len, self.heads, self.heads_dim)
        values = values.reshape(batch_size, keys_len, self.heads, self.heads_dim)

        # attention operation
        attention = torch.einsum('bqhd,bkhd->bhqk', queries, keys)
        
        if self.masked:
            causal_mask = torch.triu(torch.ones(queries_len, keys_len, dtype=torch.bool), diagonal=1)
            attention = attention.masked_fill(causal_mask, float('-inf'))

        attention = torch.softmax(attention / math.sqrt(self.heads_dim), dim=3)  
        # dim = 3 : a query "eat" gives 100% of its attention to the keys "mouse" (80%), "cat"(15%) etc
        attention = torch.einsum('bhqk,bkhd->bqhd', attention, values)
        
        # concatenation
        out = attention.reshape(batch_size, queries_len, self.emb_dim)
        out = self.linear(out)

        return out