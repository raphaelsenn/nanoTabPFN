import torch
import torch.nn as nn
import torch.nn.functional as F

from src.nanotabpfn.models.backbone import (
    FeatureEncoder,
    TransformerEncoderLayer
)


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
        y = self._add_padding(y_train, num_rows)            # [batch_dim, num_rows, 1]
        y = y.unsqueeze(-1)                                 # [batch_dim, num_rows, 1, 1]
        return self.linear_layer(y)                         # [batch_dim, num_rows, 1, embedding_dim]

    def _add_padding(self, y_train: torch.Tensor, num_rows: int) -> torch.Tensor:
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


class Decoder(nn.Module):
    """Decoder used in NanoTabPFN.
    Uses a 2-layer MLP to project the embeddings to the unknown test targets.
    
    Adopted from:
    -------------
    nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN, Pfefferle et al., 2025
    https://arxiv.org/abs/2511.03634
    https://github.com/automl/nanoTabPFN
    """
    def __init__(self, embedding_size: int, mlp_hidden_size: int, num_outputs: int):
        """ Initializes the linear layers for use in the forward """
        super().__init__()
        self.linear_1 = nn.Linear(embedding_size, mlp_hidden_size)
        self.linear_2 = nn.Linear(mlp_hidden_size, num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (torch.Tensor) a tensor of shape (batch_size, num_rows, embedding_size)
        Returns:
            (torch.Tensor) a tensor of shape (batch_size, num_rows, num_outputs)
        """
        return self.linear_2(F.gelu(self.linear_1(x)))


class NanoTabPFNModel(nn.Module):
    def __init__(
            self, 
            embedding_size: int, 
            num_attention_heads: int, 
            mlp_hidden_size: int, 
            num_layers: int, 
            num_outputs: int
    ) -> None:
        """ Initializes the feature/target encoder, transformer stack and decoder """
        super().__init__()
        self.feature_encoder = FeatureEncoder(embedding_size)
        self.target_encoder = TargetEncoder(embedding_size)
        self.transformer_blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.transformer_blocks.append(TransformerEncoderLayer(embedding_size, num_attention_heads, mlp_hidden_size))
        self.decoder = Decoder(embedding_size, mlp_hidden_size, num_outputs)

    def forward(self, src: tuple[torch.Tensor, torch.Tensor], train_test_split_index: int) -> torch.Tensor:
        x_src, y_src = src
        # we expect the labels to look like (batches, num_train_datapoints, 1),
        # so we add the last dimension if it is missing
        if len(y_src.shape) < len(x_src.shape):
            y_src = y_src.unsqueeze(-1)
        # from here on B=Batches, R=Rows, C=Columns, E=embedding size
        # converts scalar values to embeddings, so (B,R,C-1) -> (B,R,C-1,E)
        x_src = self.feature_encoder(x_src, train_test_split_index)
        num_rows = x_src.shape[1]
        # padds the y_train up to y by using the mean,
        # then converts scalar values to embeddings (B,R,1,E)
        y_src = self.target_encoder(y_src, num_rows)
        # concatenates the feature embeddings with the target embeddings
        # to give us the full table of embeddings (B,R,C,E))
        src = torch.cat([x_src, y_src], 2)
        # repeatedly applies the transformer block on (B,R,C,E)
        for block in self.transformer_blocks:
            src = block(src, train_test_split_index=train_test_split_index)
        # selects the target embeddings (B,num_targets,1,E)
        output = src[:, train_test_split_index:, -1, :]
        # runs the embeddings through the decoder to get
        # the logits of our predictions (B,num_targets,num_classes)
        output = self.decoder(output)
        return output
