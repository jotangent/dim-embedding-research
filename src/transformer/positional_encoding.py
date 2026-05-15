import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_seq_len=512):
        #code here
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.pos_embedding = nn.Embedding(num_embeddings=max_seq_len, embedding_dim=embed_dim)

    def forward(self, x):
        #code here
        #only accepts embedded token tensors
        T = x.size(1)
        positions = torch.arange(T, device=x.device)
        return x + self.pos_embedding(positions).unsqueeze(0)
    
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_seq_len=512):
        super().__init__()
        pe=torch.zeros(max_seq_len, embed_dim)
        pos=torch.arange(0, max_seq_len).unsqueeze(1).float()
        div_term= 10000 ** (-torch.arange(0, embed_dim, 2).float() / embed_dim)

        pe[:, 0::2] = torch.sin(pos / div_term)
        pe[:, 1::2] = torch.cos(pos / div_term[:pe[:, 1::2].shape[1]])

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]