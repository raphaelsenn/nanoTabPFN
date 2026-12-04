import torch
import torch.nn as nn


class TabularBiAttention(nn.Module):
    """Applies attention on the embeddings between features followed by attention between datapoints."""
    def __init__(
            self, 
            embedding_dim: int, 
            num_heads: int, 
    ) -> None:
        super().__init__()
        self.feature_attention = nn.MultiheadAttention(embedding_dim, num_heads, batch_first=True)
        self.datapoint_attention = nn.MultiheadAttention(embedding_dim, num_heads, batch_first=True)

        self.feature_norm = nn.LayerNorm(embedding_dim)
        self.datapoint_norm = nn.LayerNorm(embedding_dim)

    def forward(self, src: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        """
        Takes the embeddings of the table as input and applies self-attention 
        between features and self-attention between datapoints.
        NOTE: In the attention between datapoints, the training data can only 
        attend to itself and not the test data, while the test data can only attend to the training data.

        Args:
        src: (torch.Tensor) a tensor of shape (batch_size, num_rows, num_features, embedding_size) 
                            that contains all the embeddings for all the cells in the table
        train_test_split_index: (int) the length of X_train
        Returns
        (torch.Tensor) a tensor of shape (batch_size, num_rows, num_features, embedding_size)
        """
        # Feature attention + skip-connection + norm
        feature_attention = self._attend_features(src)
        src = self.feature_norm(feature_attention + src)

        # Datapoint attention + skip-connection + norm
        data_attention = self._attend_datapoints(src, train_test_split_index)
        src = self.datapoint_norm(data_attention + src)

        return src

    def _attend_features(self, src: torch.Tensor) -> torch.Tensor:
        """Each cell attends to all cells in its row."""
        B, R, C, E = src.shape
        src = src.reshape(B * R, C, E)                          # [B * R, C, E]
        out, _ = self.feature_attention(src, src, src)          # [B * R, C, E]
        return out.reshape(B, R, C, E)                          # [B, R, C, E]
    
    def _attend_datapoints(self, src: torch.Tensor, split_index: int) -> torch.Tensor:
        """Each cell attends to the training cells in its column."""
        B, R, C, E = src.shape
        src = src.transpose(1, 2)                               # [B, C, R, E]
        src = src.reshape(B * C, R, E)                          # [B * C, R, E]
        train = src[:, split_index:, :]                         # [B * C, R_train, E]
        # Should be the same as in:
        # https://github.com/automl/nanoTabPFN/blob/main/model.py
        #   1. Train data only attends to itself and not test data
        #   2. Test data attends only to train data
        # But its written simpler and more efficent
        out, _ = self.datapoint_attention(src, train, train)    # [B * C, R, E]
        return out.transpose(1, 2).reshape(B, R, C, E)          # [B, R, C, E]


class FeedForwardNetwork(nn.Module):
    """Simple 1-hidden-layer feed-forward network."""
    def __init__(self, embedding_dim: int, mlp_hidden_dim: int) -> None:
        super().__init__() 
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, embedding_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, mlp_hidden_dim: int) -> None:
        super().__init__()
        self.tab_bi_attention = TabularBiAttention(embedding_dim, num_heads)
        self.ffn = FeedForwardNetwork(embedding_dim, mlp_hidden_dim)
        self.norm = nn.LayerNorm(embedding_dim)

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
        # NOTE: src has shape [B, R, C, E]
        src = self.tab_bi_attention(src, train_test_split_index)
        src = self.norm(self.ffn(src) + src)
        return src
