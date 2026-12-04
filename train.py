from sklearn.datasets import load_breast_cancer, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

from src.nanotabpfn.models.classifier import NanoTabPFNModel
from src.nanotabpfn.training.trainer import NanoTabPFNTrainer
from src.nanotabpfn.priors.dump_loader import PriorDumpDataLoader


def load_openml(data_id: int):
    X, y = fetch_openml(data_id=data_id, return_X_y=True, parser="liac-arff")
    
    # Encode categorical columns as integer codes, 
    # return plain float numpy arrays
    for col in X.select_dtypes(include="category").columns:
        X[col] = X[col].cat.codes
    
    X = X.to_numpy(dtype=np.float32)
    y = LabelEncoder().fit_transform(y)  # i.e. '1','2' -> 0,1

    return X, y


if __name__ == "__main__":
    model = NanoTabPFNModel(
        embedding_size=96,
        num_attention_heads=4,
        mlp_hidden_size=192,
        num_layers=3,
        num_outputs=2
    )
    datasets = {
        "breast-cancer": (train_test_split(*load_breast_cancer(return_X_y=True), test_size=0.5, random_state=0)),
        "blood-transfusion-service-center": (train_test_split(*load_openml(1464), test_size=0.5, random_state=0)),
        "diabetes": (train_test_split(*load_openml(37), test_size=0.5, random_state=0)),
    } 
    for dataset in datasets.values():
        X_train, X_test = dataset[0],dataset[1]
        print(X_train.shape)
    
    prior = PriorDumpDataLoader("300k_150x5_2.h5", num_steps=100, batch_size=32)
    trainer = NanoTabPFNTrainer(model, 5, 4e-3, 1.0, "cpu")
    trainer.train(prior, datasets)
    scores = trainer.evaluate(datasets)
    print(scores)
