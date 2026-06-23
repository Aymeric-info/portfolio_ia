import torch.nn as nn
from selfattention import SelfAttention

class TransformerBlock(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim

        self.attention = SelfAttention(self.emb_dim)
        self.norm1 = nn.LayerNorm(self.emb_dim)
        self.norm2 = nn.LayerNorm(self.emb_dim)

        self.forward_extension = 4*emb_dim
        self.feed_forward = nn.Sequential(
            nn.Linear(self.emb_dim, self.forward_extension),
            nn.ReLU(),
            nn.Linear(self.forward_extension, self.emb_dim)
        )
    
    def forward(self, queries, keys, values):
        out1 = self.attention(queries, keys, values)
        out1 = self.norm1(out1 + queries)
        out2 = self.feed_forward(out1)
        out2 = self.norm2(out2 + out1)
        return out2
