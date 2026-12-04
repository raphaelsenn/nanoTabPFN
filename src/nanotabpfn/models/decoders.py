import torch
import torch.nn as nn


class Decoder(nn.Module):
    """Decoder used in NanoTabPFN.
    Uses a 1-hidden-layer MLP to project the embeddings to the unknown test targets.
    
    Adopted from:
    -------------
    nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN, Pfefferle et al., 2025
    https://arxiv.org/abs/2511.03634
    https://github.com/automl/nanoTabPFN
    """
    def __init__(self, embedding_size: int, mlp_hidden_size: int, num_outputs: int):
        """ Initializes the linear layers for use in the forward """
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(embedding_size, mlp_hidden_size),
            nn.GELU(),
            nn.Linear(mlp_hidden_size, num_outputs)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (torch.Tensor) a tensor of shape (batch_size, num_rows, embedding_size)
        Returns:
            (torch.Tensor) a tensor of shape (batch_size, num_rows, num_outputs)
        """
        return self.mlp(x)
