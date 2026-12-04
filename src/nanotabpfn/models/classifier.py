import torch
import torch.nn as nn

from src.nanotabpfn.models.backbone import (
    TransformerEncoderLayer
)
from src.nanotabpfn.models.encoders import (
    FeatureEncoder,
    TargetEncoder
)
from src.nanotabpfn.models.decoders import (
    Decoder
)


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

        # Decoder layer (embeddings to predictions) 
        self.decoder = Decoder(embedding_size, mlp_hidden_size, num_outputs)

    def forward(self, x_src: torch.Tensor, y_src: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        # NOTE: Let B=Batches, R=Rows (train + test), C=Columns (features + target), E=embedding size
        #   x_src has shape [B, R, C - 1] and covers ALL ROWS (indicated by the R)
        #   y_src has shape [B, R_train] and covers ALL TRAIN ROWS

        # Transform labels to look like (B, R_train, 1)
        if len(y_src.shape) < len(x_src.shape):
            y_src = y_src.unsqueeze(-1)                             # [B, R_train, 1]

        # Converts scalar values to embeddings, 
        # so [B, R, C - 1] -> [B, R, C - 1, E)
        x_src = self.feature_encoder(x_src, train_test_split_index) # [B, R, C - 1, E]

        # Pad y_train up to y by using the mean, then converts scalar 
        # values to embeddings, so [B, R_train, 1] -> [B, R, 1, E]
        num_rows = x_src.shape[1]
        y_src = self.target_encoder(y_src, num_rows)                # [B, R, 1, E]
        
        # Concatenate the feature embeddings with the target embeddings
        # to give us the full table of embeddings
        src = torch.cat([x_src, y_src], dim=2)                      # [B, R, C, E]

        # Repeatedly applies the transformer block
        for layer in self.transformer_layers:
            src = layer(src, train_test_split_index)                # [B, R, C, E]

        # Selects the target embeddings
        output = src[:, train_test_split_index:, -1, :]             # [B, R_test, 1, E]

        # Runs the embeddings through the decoder to 
        # get the logits of our predictions
        output = self.decoder(output)                               # [B, R_test, num_classes]

        return output                                               # [B, R_test, num_classes]
