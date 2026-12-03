import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.transformer import (
    MultiheadAttention, 
    Linear, 
    LayerNorm
)

# Constants for clipping Z-score normalized features
CLIP_MIN, CLIP_MAX = -100, 100

# Epsilon to prevent division by zero when dividing by STD in Z-score normalization
EPSILON = 1e-20


class FeatureEncoder(nn.Module):
    """Feature encoder used in NanoTabPFN.
    Uses a linear layer to embed the features.

    Adopted from:
    -------------
    nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN, Pfefferle et al., 2025
    https://arxiv.org/abs/2511.03634
    https://github.com/automl/nanoTabPFN 
    """ 
    def __init__(self, embedding_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_dim, bias)

    def forward(self, x: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        """
        Args:
            x: (torch.Tensor) a tensor of shape (batch_size, num_rows, num_features)
            train_test_split_index: (int) the number of datapoints in X_train.
        Returns:
            (torch.Tensor) a tensor of shape (batch_size, num_rows, num_features, embedding_dim), 
                representing the embeddings of the features.
        """
        x = self._normalize(x, train_test_split_index)  # [batch_dim, num_rows, num_features]
        x = x.unsqueeze(-1)                             # [batch_dim, num_rows, num_features, 1]
        return self.linear_layer(x)                     # [batch_dim, num_rows, num_features, embedding_dim]

    def _normalize(self, x: torch.Tensor, train_test_split: int) -> torch.Tensor:
        """
        Normalizes all the features based on the mean and std of the features of the training data.
        All normalized features are clipped between -100 and 100.
        
        Args:
            x: (torch.Tensor) a tensor of shape (batch_size, num_rows, num_features)
            train_test_split_index: (int) the number of datapoints in X_train 
        """
        # TODO: Maybe this method comes as a separate function into a utils file. 
        assert x.ndim == 3, f"x should have shape (batch_dim, num_rows, num_features), got shape: {x.shape}" 
        
        # Let B := batch_dim, D := feature_dim 
        mean = torch.mean(x[:, :train_test_split, :], dim=1, keepdim=True)  # [batch_dim, 1, num_features]
        std = torch.std(x[:, :train_test_split, :], dim=1, keepdim=True)    # [batch_dim, 1, num_features]
        
        # Z-score normalization 
        x = ( x - mean) / (std + EPSILON)           # [batch_dim, num_rows, num_features]
        x = torch.clip(x, CLIP_MIN, CLIP_MAX)       # [batch_dim, num_rows ,num_features]

        return x


class TransformerEncoderLayer(nn.Module):
    """Modified version of older version of:
    https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/transformer.py#L630
    """
    def __init__(
            self, 
            embedding_dim: int, 
            num_heads: int, 
            mlp_hidden_dim: int,
            device=None, 
            dtype=None
    ) -> None:
        super().__init__()
        self.self_attention_between_datapoints = MultiheadAttention(
            embedding_dim, num_heads, batch_first=True, device=device, dtype=dtype
        )
        self.self_attention_between_features = MultiheadAttention(
            embedding_dim, num_heads, batch_first=True, device=device, dtype=dtype
        )

        self.linear_1 = Linear(embedding_dim, mlp_hidden_dim, device=device, dtype=dtype)
        self.linear_2 = Linear(mlp_hidden_dim, embedding_dim, device=device, dtype=dtype)

        self.norm_1 = LayerNorm(embedding_dim, device=device, dtype=dtype)
        self.norm_2 = LayerNorm(embedding_dim, device=device, dtype=dtype)
        self.norm_3 = LayerNorm(embedding_dim, device=device, dtype=dtype)

    def forward(self, src: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        """
        Takes the embeddings of the table as input and applies self-attention 
        between features and self-attention between datapoints followed by a simple 2 layer MLP.

        Args:
            src: (torch.Tensor) a tensor of shape (batch_size, num_rows, num_features, embedding_size) 
                                that contains all the embeddings for all the cells in the table
            train_test_split_index: (int) the length of X_train
        Returns
            (torch.Tensor) a tensor of shape (batch_size, num_rows, num_features, embedding_size)
        """
        # NOTE: src shas shape [batch_size, num_rows, num_features, embedding_size]
        batch_size, rows_size, col_size, embedding_size = src.shape
        
        # Self-attention between features, skip-connection and layer norm
        src = src.reshape(batch_size * rows_size, col_size, embedding_size) # [batch_size * rows_size, col_size, embedding_size]
        src_attn, _ = self.self_attention_between_features(src, src, src, need_weights=False)
        src = src_attn + src
        src = src.reshape(batch_size, rows_size, col_size, embedding_size)  # [batch_size, num_rows, col_size, embedding_size]
        src = self.norm_1(src)
        
        # Prepare src for self-attention between datapoints
        src = src.transpose(1, 2)                                           # [batch_dim, col_size, num_rows, embedding_size]
        src = src.reshape(batch_size * col_size, rows_size, embedding_size) # [batch_dim col_size * num_rows, embedding_size]
        
        # Training data attends to itself
        src_left = src[:, :train_test_split_index]
        src_left_attn, _ = self.self_attention_between_datapoints(src_left, src_left, src_left, need_weights=False)
        
        # Test data attends to the training data
        src_right = src[:, train_test_split_index:]
        src_right_attn, _ = self.self_attention_between_datapoints(src_right, src_right, src_right, need_weights=False)

        # Skip-connection 
        src_attn = torch.cat([src_left_attn, src_right_attn], dim=1)
        src = src_attn + src

        src = src.reshape(batch_size, col_size, rows_size, embedding_size)
        src = src.transpose(2, 1)
        src = self.norm_2(src)
        
        # MLP after attention
        src = self.linear_2(F.gelu(self.linear_1(src))) + src
        src = self.norm_3(src)

        return src
