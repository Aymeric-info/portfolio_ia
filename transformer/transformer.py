import torch.nn as nn
from encoder import Encoder
from decoder import Decoder

class Transformer(nn.Module):
    def __init__(self,
                 vocab_size,
                 emb_dim=512,
                 num_transformers=6,
                 max_length=5000):
        
        super().__init__()

        self.encoder = Encoder(
            emb_dim=emb_dim,
            vocab_size=vocab_size,
            num_transformers=num_transformers,
            max_lenght=max_length
        )

        self.decoder = Decoder(
            emb_dim=emb_dim,
            vocab_size=vocab_size,
            num_transformers=num_transformers,
            max_lenght=max_length
        )

    def forward(self, src_input, trg_input):
        enc_out = self.encoder(src_input)
        dec_out = self.decoder(trg_input, enc_out)
        return dec_out