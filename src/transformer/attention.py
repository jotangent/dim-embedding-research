import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, d: int, dropout=0.2):
        """
        d (int): model dimensionality / embedding dimensionality
        dv (int): dimension of VALUE matrix
        dk (int): dimension of KEY and QUERY matrix
        """
        super().__init__()
        # assert d % num_heads == 0
        self.d = d
        self.dropout = nn.Dropout(dropout)
        self.d_v = d // num_heads
        self.d_k = d // num_heads
        self.num_heads = num_heads
        self.w_k = nn.Linear(d, self.d_k * num_heads)              # [d x (num_heads * dk)]
        self.w_q = nn.Linear(d, self.d_k * num_heads)              # [d x (num_heads * dk)]
        self.w_v = nn.Linear(d, self.d_v * num_heads)              # [d x (num_heads * dv)]
        self.w_o = nn.Linear(num_heads * self.d_v, d)              # [(num_heads * dv) x d]

    def forward(self, x, pad_mask, mask=None):
        # Calculate Q, K, V
        # x dimension is [batch_size, n x d]
        batch_size = x.shape[0]
        Q = self.w_q(x)         # [batch_size x n x (num_heads * d_k)]
        K = self.w_k(x)         # [batch_size x n x (num_heads * d_k)]
        V = self.w_v(x)         # [batch_size x n x (num_heads * d_v)]

        # Split the Q K V based on the number of heads
        n = x.shape[1]
        Q = Q.view(batch_size, n, self.num_heads, self.d_k).transpose(1, 2)     # rearrange then transform the [batch_size, n x (num_heads * d_k)] -> [batch_size x num_heads x n x d_k]
        K = K.view(batch_size, n, self.num_heads, self.d_k).transpose(1, 2)     # rearrange then transform the [batch_size, n x (num_heads * d_k)] -> [batch_size x num_heads x n x d_k]
        V = V.view(batch_size, n, self.num_heads, self.d_v).transpose(1, 2)     # rearrange then transform the [batch_size, n x (num_heads * d_v)] -> [batch_size x num_heads x n x d_v]

        # calculate scores
        scores = torch.matmul(Q, K.transpose(-1, -2))/(self.d_k ** 0.5)
        
        if mask:
            # Set the future tokens as -inf
            _mask = torch.tril(torch.ones(n, n))
            scores = scores.masked_fill(_mask == 0, float('-inf'))
            
        # padding mask
        scores = scores.masked_fill(pad_mask, float('-inf'))

        # Softmax
        a = F.softmax(scores, dim=-1)
        a = self.dropout(a)

        # calculate head
        # dimension of V is [batch_size x num_heads x n x d_v]
        # dimension of a is [batch_size x num_heads x n x n]

        head = torch.matmul(a, V) # [batch_size x num_heads x n x d_v]

        # reshape using w_o
        # dimension of w_o is [(num_heads * d_v), d]
        head = head.transpose(-2, -3).contiguous().view(batch_size, n, self.num_heads * self.d_v) # [batch_size x n x (num_heads * d_v)]
        
        return self.w_o(head) # final dimension [num_batch x n x d]

    