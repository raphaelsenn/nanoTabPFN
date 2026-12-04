import torch
import torch.nn as nn

from src.nanotabpfn.models.backbone import (
    TransformerEncoderLayer
)
from src.nanotabpfn.models.encoders import (
    FeatureEncoder,
    TargetEncoder
)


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


class NanoTabPFNModel(nn.Module):
    """Simplified nanoTabPFN classification model.""" 
    def __init__(
            self, 
            embedding_size: int, 
            num_attention_heads: int, 
            mlp_hidden_size: int, 
            num_layers: int, 
            num_outputs: int
    ) -> None:
        super().__init__()
        
        # Feature and target encoders (embedding layers)
        self.feature_encoder = FeatureEncoder(embedding_size)
        self.target_encoder = TargetEncoder(embedding_size)

        # Transformer-encoder layers 
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderLayer(embedding_size, num_attention_heads, mlp_hidden_size)
            for _ in range(num_layers)
        ])

        # Decoder layers (embeddings to predictions) 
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
        for layer in self.transformer_layers:
            src = layer(src, train_test_split_index=train_test_split_index)
        # selects the target embeddings (B,num_targets,1,E)
        output = src[:, train_test_split_index:, -1, :]
        # runs the embeddings through the decoder to get
        # the logits of our predictions (B,num_targets,num_classes)
        output = self.decoder(output)
        return output
