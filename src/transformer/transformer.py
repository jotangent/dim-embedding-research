import torch
import torch.nn as nn
import torch.nn.functional as F
from src.transformer.attention import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self,
                 d,
                 num_heads,
                 dropout=0.2):
        super().__init__()
        self.attention = MultiHeadAttention(num_heads, d)
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d * 4, d)
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, pad_mask):
        t1 = self.norm1(x)
        t2 = self.dropout(self.attention(t1, pad_mask=pad_mask, mask=None))  # ← apply it
        t3 = t2 + x
        t4 = self.norm2(t3)
        t5 = self.dropout(self.ffn(t4))                   # ← apply it
        return t5 + t3