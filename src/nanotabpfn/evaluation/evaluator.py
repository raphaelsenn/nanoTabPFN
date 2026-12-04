from typing import Dict, Tuple

import numpy as np

from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score, 
    balanced_accuracy_score, 
    roc_auc_score
)

import torch
import torch.nn as nn

from src.nanotabpfn.sklearn.classifier import NanoTabPFNClassifier

NAME_CHECKPOINTS_DIR = "ckpt"


def fit_and_evaluate(
        model: ClassifierMixin, 
        datasets: Dict[str, Tuple[np.ndarray, ...]]
) -> Dict[str, Dict[str, float]]:
    scores = {dataset: {"roc_auc": 0, "acc": 0, "balanced_acc": 0} for dataset in datasets}

    for dataset, (X_train, X_test, y_train, y_test) in datasets.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)
        pred = model.classes_[probs.argmax(axis=-1)]

        # NOTE: For binary datasets with two classes, probs has shape (n, 2), 
        # but sklearn wants only the positive-class column
        if probs.shape[1] == 2:
            roc = roc_auc_score(y_test, probs[:, 1])
        else:
            roc = roc_auc_score(y_test, probs, multi_class="ovr", labels=model.classes_)

        scores[dataset]["roc_auc"] = float(roc) 
        scores[dataset]["acc"] = float(accuracy_score(y_test, pred))
        scores[dataset]["balanced_acc"] = float(balanced_accuracy_score(y_test, pred))

    return scores


class NanoTabPFNEvaluator:
    def __init__(self, model: nn.Module, device: str = "cpu") -> None:
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"device should be cpu, cuda or mps, got: {device}")
        self.device = torch.device(device)
        self.device_str = device
        self.model = model.to(self.device)

    def evaluate(self, datasets: Dict[str, Tuple[np.ndarray, ...]] | None, training_time: float) -> None:
        if datasets == None:
            return {}
        self.model.eval()
        classifier = NanoTabPFNClassifier(self.model, self.device_str)
        scores = fit_and_evaluate(classifier, datasets)
        for dataset in scores.keys():
            scores[dataset]["training_time"] = training_time
        self.model.train()
        return scores
