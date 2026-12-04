
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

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
    datasets = {"breast_cancer": (train_test_split(*load_breast_cancer(return_X_y=True), test_size=0.5, random_state=0))} 
    prior = PriorDumpDataLoader("300k_150x5_2.h5", num_steps=2500, batch_size=32)
    trainer = NanoTabPFNTrainer(model, 1, 1e-4, 1.0, "cpu")
    trainer.train(prior, datasets)
    # scores = trainer.evaluate(datasets)
    # print(scores)