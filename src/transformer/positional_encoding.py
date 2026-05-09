import torch
import torch.nn as nn
import torch.nn.functional as F

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_seq_len=512):
        #code here
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.pos_embedding = nn.Embedding(num_embeddings=max_seq_len, embedding_dim=embed_dim)

    def forward(self, x):
        #code here
        T = x.size(1)
        positions = torch.arange(T)
        return x+self.pos_embedding(positions).unsqueeze(0)