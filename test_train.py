
from src.nanotabpfn.models.classifier import NanoTabPFNModel
from src.nanotabpfn.training.trainer import NanoTabPFNTrainer
from src.nanotabpfn.priors.dump_loader import PriorDumpDataLoader


if __name__ == "__main__":
    model = NanoTabPFNModel(
        embedding_size=96,
        num_attention_heads=4,
        mlp_hidden_size=192,
        num_layers=3,
        num_outputs=2
    )
    prior = PriorDumpDataLoader("300k_150x5_2.h5", num_steps=2500, batch_size=32)
    trainer = NanoTabPFNTrainer(model, 1, 1e-4, 1.0, "cuda")
    trainer.train(prior)
