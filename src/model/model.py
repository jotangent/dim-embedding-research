import torch
import torch.nn as nn
import torch.nn.functional as F
from src.transformer.transformer import TransformerBlock
from src.transformer.positional_encoding import LearnedPositionalEncoding, SinusoidalPositionalEncoding

class Model(nn.Module):
    def __init__(self, d, 
                 vocab_size, 
                 num_heads, 
                 num_transformer, 
                 embedding_matrix,  
                 output_size, 
                 max_seq_len,
                 dropout=0.3,
                 positional_encoding='Learned'):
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
        if positional_encoding == 'Learned':
            self.pos_embedding = LearnedPositionalEncoding(embed_dim=d,
                                                        max_seq_len=max_seq_len)
        else:
            self.pos_embedding = SinusoidalPositionalEncoding(embed_dim=d,
                                                              max_seq_len=max_seq_len)

        self.blocks = nn.ModuleList([
            TransformerBlock(d=d, num_heads=num_heads) for _ in range(num_transformer)
        ])

        # Classifier: d -> 128 -> 64 -> output_size
        self.classifier = nn.Sequential(
            nn.Linear(d, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size)
        )

    def forward(self, input):
        # input: [batch_size x n]
        # Position indices created on the same device as input — no explicit device passing needed

        x = self.pos_embedding(self.embedding(input))  # [batch_size x n x d]

        pad_mask = (input==0).unsqueeze(1).unsqueeze(2) # [batch x 1 x 1 x n]
        for block in self.blocks:
            x = block(x, pad_mask)  # [batch_size x n x d]

        pooling_mask = (input != 0).unsqueeze(-1).float()  # [batch x n x 1]
        x = (x * pooling_mask).sum(dim=1) / pooling_mask.sum(dim=1).clamp(min=1)

        return self.classifier(x)
    


        