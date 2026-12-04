from typing import Dict, Tuple
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, 
    balanced_accuracy_score, 
    roc_auc_score
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.nanotabpfn.sklearn.classifier import NanoTabPFNClassifier


class NanoTabPFNTrainer:
    def __init__(
            self,
            model: nn.Module,
            n_epochs: int,
            learning_rate: float,
            clip_grad_norm: float,
            device: str = "cpu",
            verbose: bool = True
    ) -> None:
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"device should be cpu, cuda or mps, got: {device}")
        self.device_str = device 
        self.device = torch.device(device)

        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), learning_rate)
        self.criterion = nn.CrossEntropyLoss()

        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.clip_grad_norm = clip_grad_norm
        self.verbose = verbose
        self.params = round(sum(p.numel() for p in model.parameters()) / 1_000_000, 1)
        
        self.total_train_time = 0.0
        self.best_val_score = float(0)
        # self.stats_dict = {"train_loss": [], "val_loss": []}
        self.evaluation_history = []

    def train_one_epoch(self, prior: DataLoader) -> float:
        self.model.train()

        cum_loss = 0.0
        cum_tokens = 0

        for batch in prior:
            # Train and test split index 
            split_index = batch["train_test_split_index"]

            # Create input data
            x = batch["x"].to(self.device)                         # [B, R, C - 1]
            y = batch["y"][:, :split_index].to(self.device)        # [B, R_train]
            
            # Target data y_test
            targets = batch["y"][:, split_index:].to(self.device)   # [B, R_test]
            targets = targets.to(torch.long)
            targets = targets.view(-1)                              # [B * R_test]

            logits = self.model(x, y, split_index)                  # [B, R_test, num_classes] 
            logits = logits.view(-1, logits.shape[-1])              # [B * R_test, num_classes]

            loss = self.criterion(logits, targets)
            
            tokens = int(logits.shape[0])
            cum_tokens += tokens
            cum_loss += float(loss.item() * tokens)

            print(loss.item(), logits.shape, targets.shape)

            # Backpropagation
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.) 
            self.optimizer.step()

        return cum_loss / cum_tokens

    def train(self, prior: DataLoader, datasets=None) -> None:
        for epoch in range(self.n_epochs):
            start_time = time.monotonic()
            total_loss = self.train_one_epoch(prior)
            duration = time.monotonic() - start_time

            self.total_train_time += duration

            scores = self.evaluate(datasets)
            print(scores)

            #self.stats_dict["train_loss"].append(train_loss)
            #self.stats_dict["val_loss"].append(val_loss)

            if self.verbose is True:
                report = (
                    f"Epoch: {epoch} / {self.n_epochs} | "
                    f"Train Loss: {total_loss:.4f} | "
                    f"Time: {duration:.2f}s"
                )
                print(report)
            self._save_report()

    def evaluate(self, datasets: Dict[str, Tuple[np.ndarray, ...]]) -> None:
        if datasets == None: 
            return {}

        classifier = NanoTabPFNClassifier(self.model, self.device_str)
        scores = {dataset: {"roc_auc": 0, "acc": 0, "balanced_acc": 0}
                  for dataset in datasets
        }
        for dataset, (X_train, X_test, y_train, y_test) in datasets.items():
            classifier.fit(X_train, y_train)
            probs = classifier.predict_proba(X_test)
            pred = probs.argmax(axis=-1)

            # NOTE: For binary datasets with two classes, probs has shape (n, 2), 
            # but sklearn wants only the positive-class column
            if probs.shape[1] == 2:
                roc = roc_auc_score(y_test, probs[:, 1])
            else:
                roc = roc_auc_score(y_test, probs, multi_class="ovr", labels=np.arange(probs.shape[1]))

            scores[dataset]["roc_auc"] += float(roc) 
            scores[dataset]["acc"] += float(accuracy_score(y_test, pred))
            scores[dataset]["balanced_acc"] += float(balanced_accuracy_score(y_test, pred))

        return scores

    def _save_model(self) -> None:
        save_name_model = f"nanotabpfn-{self.params}M-params.pt"
        torch.save(self.model.state_dict(), save_name_model)

    def _save_report(self) -> None:
        save_name_report = f"report-{self.params}M-params.csv"
        pd.DataFrame.from_dict(self.stats_dict).to_csv(save_name_report, index=False)
