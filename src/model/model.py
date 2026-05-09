import torch
import torch.nn as nn
import torch.nn.functional as F
from src.transformer.transformer import TransformerBlock

class Model(nn.Module):
    def __init__(self, d, 
                 vocab_size, 
                 num_heads, 
                 num_transformer, 
                 embedding_matrix, 
                 output_size, 
                 max_seq_len,
                 dropout=0.3):
        super().__init__()
        self.d = d
        self.vocab_size = vocab_size
        self.num_heads = num_heads
        self.num_transformer = num_transformer
        self.output_size = output_size

        # Token embedding (frozen GloVe weights)
        self.embedding = nn.Embedding(vocab_size, d)
        self.embedding.weight = nn.Parameter(torch.tensor(embedding_matrix, dtype=torch.float32))
        self.embedding.weight.requires_grad = False

        # Learned positional embedding — moves with model.to(device) automatically
        self.pos_embedding = nn.Embedding(max_seq_len, d)

        self.blocks = nn.ModuleList([
            TransformerBlock(d=d, num_heads=num_heads) for _ in range(num_transformer)
        ])

        # Classifier: d -> 128 -> 64 -> output_size
        self.classifier = nn.Sequential(
            nn.Linear(d, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_size)
        )

    def forward(self, input):
        # input: [batch_size x n]
        # Position indices created on the same device as input — no explicit device passing needed
        pad_mask = (input != 0).unsqueeze(-1).float()  # [batch x n x 1]
        positions = torch.arange(input.shape[1], device=input.device).unsqueeze(0)  # [1 x n]

        x = self.embedding(input) + self.pos_embedding(positions)  # [batch_size x n x d]

        for block in self.blocks:
            x = block(x)  # [batch_size x n x d]

        x = (x * pad_mask).sum(dim=1) / pad_mask.sum(dim=1).clamp(min=1)  # [batch_size x d]

        return self.classifier(x)
    


        