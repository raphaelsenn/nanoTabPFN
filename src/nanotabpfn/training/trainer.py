from typing import Dict, Tuple
import time
import os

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

import schedulefree

from src.nanotabpfn.evaluation.evaluator import NanoTabPFNEvaluator

NAME_CHECKPOINTS_DIR = "ckpt"


class NanoTabPFNTrainer:
    def __init__(
            self,
            model: nn.Module,
            n_epochs: int,
            learning_rate: float,
            clip_grad_norm: float,
            device: str = "cpu",
            eval_every: int = 10,   # in gradient setps, not epochs
            save_model: bool = True,
            save_csv_report: bool = True,
            verbose: bool = True
    ) -> None:
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"device should be cpu, cuda or mps, got: {device}")
        self.device_str = device 
        self.device = torch.device(device)

        self.model = model.to(self.device)
        self.optimizer = schedulefree.AdamWScheduleFree(self.model.parameters(), learning_rate)
        self.criterion = nn.CrossEntropyLoss()

        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.clip_grad_norm = clip_grad_norm
        
        self.eval_every = eval_every 
        self.params = round(sum(p.numel() for p in model.parameters()) / 1_000_000, 1)

        self.evaluator = NanoTabPFNEvaluator(self.model, device)
        self.total_train_time = 0.0
        self.best_val_score = float(0)
        self.stats_dict = {"train_loss": []}
        self.time_history = []
        self.evaluation_history = []

        self.save_model = save_model
        self.save_csv_report = save_csv_report 
        self.verbose = verbose

    def train_one_epoch(self, prior: DataLoader, datasets=None, epoch: int = 0) -> float:
        self.model.train()
        self.optimizer.train()

        cum_loss = 0.0
        cum_tokens = 0
        start_time = time.monotonic()

        for step, batch in enumerate(prior):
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

            # Backpropagation
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            self.optimizer.step()

            if (step + 1) % self.eval_every == 0:
                total_time = time.monotonic() - start_time
                self.total_train_time += total_time

                scores = self.evaluator.evaluate(datasets, self.total_train_time)
                self.evaluation_history.append(scores)
                self.time_history.append(total_time)
                self._update(epoch, step + 1, cum_loss / cum_tokens)

                start_time = time.monotonic()

        return cum_loss / cum_tokens

    def train(self, prior: DataLoader, datasets=None) -> None:
        for epoch in range(self.n_epochs):
            total_loss = self.train_one_epoch(prior, datasets, epoch)
            self.stats_dict["train_loss"].append(total_loss)

    def hist2df(self) -> pd.DataFrame:
        df = pd.DataFrame([
            {"dataset": dataset, **scores}
            for results in self.evaluation_history
            for dataset, scores in results.items()
        ]) 
        return df

    def _update(self, epoch: int, step: int, train_loss: float) -> None:
        last_scores = self.evaluation_history[-1]

        rocs = [s["roc_auc"] for s in last_scores.values()]
        mean_roc_auc = sum(rocs) / len(rocs) if rocs else 0.0

        if mean_roc_auc > self.best_val_score:
            self.best_val_score = mean_roc_auc
            self._save()

        if self.verbose:
            print(f"epoch {epoch + 1}/{self.n_epochs} | step {step} | loss {train_loss:.4f} | "
                  f"roc_auc {mean_roc_auc:.4f} (best {self.best_val_score:.4f}) | {self.total_train_time:.1f}s")

    def _save(self) -> None:
        os.makedirs(NAME_CHECKPOINTS_DIR, exist_ok=True)
        if self.save_model: 
            self._save_model()
        if self.save_csv_report: 
            self._save_report()

    def _save_model(self) -> None:
        name = f"nanotabpfn-cls-{self.params}M.pt"
        save_path = os.path.join(NAME_CHECKPOINTS_DIR, name) 
        torch.save(self.model.state_dict(), save_path)

    def _save_report(self) -> None:
        name = f"nanotabpfn-cls-{self.params}M-report.csv"
        save_path = os.path.join(NAME_CHECKPOINTS_DIR, name)
        df = self.hist2df()
        df.to_csv(save_path, index=False)
