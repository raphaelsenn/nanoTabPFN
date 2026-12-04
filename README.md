# nanoTabPFN

<p align="center">
  <img src="./assets/architecture.png" alt="nanoTabPFN architecture" width="80%">
  <br>
  <em>nanoTabPFN architecture. Figure taken from <a href="https://arxiv.org/abs/2511.03634">Pfefferle et al., 2025, "nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN"</a>.</em>
</p>

The purpose of this repository is to be a good starting point for students and researchers that are interested in learning about how TabPFN works under the hood.

## Install

Clone the repository, create a virtual environment using conda and afterwards install dependencies:

```bash
conda create -n nanotabpfn python=3.11 -y
conda activate nanotabpfn
pip install -r requirements.txt
```

## Usage

Before pretraining, please install the data dump:

```bash
curl -L -o 300k_150x5_2.h5 "https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63"
```

### 1. Pretraining

```python
from src import (
    NanoTabPFNModel, 
    NanoTabPFNTrainer, 
    PriorDumpDataLoader
)

model = NanoTabPFNModel(
    embedding_size=96,
    num_attention_heads=4,
    mlp_hidden_size=192,
    num_layers=3,
    num_outputs=2
)
prior = PriorDumpDataLoader("300k_150x5_2.h5", num_steps=100, batch_size=32)
trainer = NanoTabPFNTrainer(model, 5, 4e-3, 1.0, "cpu")
trainer.train(prior, datasets)
```

### 2. In-Context Learning (ICL)


```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split

from src import (
    NanoTabPFNModel, 
    NanoTabPFNClassifier, 
)

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

model = NanoTabPFNModel(
    embedding_size=96,
    num_attention_heads=4,
    mlp_hidden_size=192,
    num_layers=3,
    num_outputs=2
)
model.load_state_dict(torch.load(PATH, weights_only=True))

cls = NanoTabPFNClassifier(model, "cpu")
cls.fit(X_train, y_train)
y_probs = cls.predict_proba(X_test)
y_preds = cls.predict(X_test)

print('ROC AUC', roc_auc_score(y_test, prob))
print('Accuracy', accuracy_score(y_test, pred))
```

### Citations

```bibtex
@article{pfefferle2025nanotabpfn,
  title={nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN},
  author={Pfefferle, Alexander and Hog, Johannes and Purucker, Lennart and Hutter, Frank},
  journal={arXiv preprint arXiv:2511.03634},
  year={2025}
}
```
