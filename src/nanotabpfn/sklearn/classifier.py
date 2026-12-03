from __future__ import annotations

import numpy as np

import torch
import torch.nn.functional as F

from sklearn.base import BaseEstimator, ClassifierMixin

from src.nanotabpfn.models.classifier import NanoTabPFNModel


class NanoTabPFNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, model: NanoTabPFNModel, device: str = "cpu") -> None:
        self.device = torch.device(device) 
        self.model = model.to(device).eval()

        self.X_train_ = None
        self.y_train_ = None
        self.num_classes_ = None
        self.split_index_ = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> NanoTabPFNClassifier:
        # Store the classes seen during fit
        self.X_train_ = X_train
        self.y_train_ = y_train
        self.num_classes_ = max(set(y_train)) + 1
        self.split_index_ = len(y_train)
        return self
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X_test)
        return probs.argmax(axis=-1)

    @torch.no_grad()
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        x = np.concatenate([self.X_train_, X_test], axis=0)

        x = torch.from_numpy(x).unsqueeze(0).to(self.device).to(torch.float32)
        y = torch.from_numpy(self.y_train_).unsqueeze(0).to(self.device).to(torch.float32)

        logits = self.model((x, y), self.split_index_).squeeze(0)
        logits = logits[:, :self.num_classes_]

        probs = F.softmax(logits, dim=-1)
        probs = probs.cpu().numpy()

        return probs
