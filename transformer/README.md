# Transformer from Scratch

A PyTorch implementation of the original encoder-decoder Transformer architecture ("Attention Is All You Need", Vaswani et al. 2017).

## File structure

```
transformer/
├── selfattention.py      # Multi-head (self / cross) attention
├── transformer_block.py  # One encoder layer: Attention → Add & Norm → FFN → Add & Norm
├── encoder.py            # Token + positional embeddings, stack of TransformerBlocks
├── decoder.py            # Masked self-attention + cross-attention, stack of DecoderBlocks
└── transformer.py        # Top-level model combining Encoder and Decoder
```

## Architecture overview

```
src tokens ──► Encoder ──────────────────────────────────────┐
                │  Embedding + Positional encoding            │ encoder_out
                │  N × TransformerBlock (self-attention)      │
                                                              ▼
trg tokens ──► Decoder ──► linear ──► softmax ──► P(next token)
                │  Embedding + Positional encoding
                │  N × DecoderBlock:
                │    1. Masked self-attention  (causal)
                │    2. Cross-attention        (queries=decoder, keys/values=encoder_out)
                │    3. Feed-forward
```

### Key components

**`SelfAttention`** — standard scaled dot-product attention split across `h` heads:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Passing `masked=True` adds a causal upper-triangular mask (used in the decoder's first sub-layer).

**Positional encoding** — sinusoidal, injected before the first layer in both encoder and decoder:

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

## Quick usage

```python
import torch
from transformer import Transformer

model = Transformer(vocab_size=10_000, emb_dim=512, num_transformers=6, max_length=5000)

src = torch.randint(0, 10_000, (batch, src_len))
trg = torch.randint(0, 10_000, (batch, trg_len))

logits = model(src, trg)  # (batch, trg_len, vocab_size)
```

## Dependencies

```
torch>=2.0
```
