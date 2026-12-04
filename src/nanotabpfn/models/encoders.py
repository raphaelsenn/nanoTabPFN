import torch
import torch.nn as nn
import torch.nn.functional as F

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
        x = self._normalize_features(x, train_test_split_index)  # [B, R, C]
        x = x.unsqueeze(-1)                                      # [B, R, C, 1]
        return self.linear_layer(x)                              # [B, R, C, E]

    def _normalize_features(self, x: torch.Tensor, train_test_split: int) -> torch.Tensor:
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
        mean = torch.mean(x[:, :train_test_split, :], dim=1, keepdim=True)  # [B, 1, C]
        std = torch.std(x[:, :train_test_split, :], dim=1, keepdim=True)    # [B, 1, C]
        
        # Z-score normalization 
        x = ( x - mean) / (std + EPSILON)           # [B, R, C]
        x = torch.clip(x, CLIP_MIN, CLIP_MAX)       # [B, R, C]
        return x


class TargetEncoder(nn.Module):
    """Target encoder used in NanoTabPFN.
    Uses a linear layer to embed the features.
    
    Adopted from:
    -------------
    nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN, Pfefferle et al., 2025
    https://arxiv.org/abs/2511.03634
    https://github.com/automl/nanoTabPFN 
    """  
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_dim)

    def forward(self, y_train: torch.Tensor, num_rows: int) -> torch.Tensor:
        """
        Args:
            y_train: (torch.Tensor) a tensor of shape (batch_size, num_train_datapoints, 1)
            num_rows: (int) the full length of y
        Returns:
            (torch.Tensor) a tensor of shape (batch_size, num_rows, 1, embedding_dim), 
                representing the embeddings of the targets.
        """
        y = self._pad_targets(y_train, num_rows)            # [B, R, 1]
        y = y.unsqueeze(-1)                                 # [B, R, 1, 1]
        return self.linear_layer(y)                         # [B, R, 1, E]

    def _pad_targets(self, y_train: torch.Tensor, num_rows: int) -> torch.Tensor:
        """
        Padds up y_train to the full length of y using the mean per dataset.

        Args:
            y_train: (torch.Tensor) a tensor of shape (batch_size, num_train_datapoints, 1)
            num_rows: (int) the full length of y.
        Returns:
            (torch.Tensor) a tensor of shape (batch_size, num_rows, 1) (the padded targets).
        """
        train_size = y_train.shape[1]
        mean = torch.mean(y_train, dim=1, keepdim=True)     # [batch_dim, 1, 1 embedding_dim]
        padding = mean.repeat(1, num_rows - train_size, 1)  # [1, num_rows - train_size, 1]
        y = torch.cat([y_train, padding], dim=1)            # [batch_dim, num_rows, 1]
        return y
