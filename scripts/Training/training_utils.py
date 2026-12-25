import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, recall_score, f1_score


# ============================================================
# Constants
# ============================================================

# Class order used throughout the project:
# 0 = Angry
# 1 = Happy
# 2 = Sad

CLASS_NAMES = ["Angry", "Happy", "Sad"]

# Exact training class weights verified in Checkpoint 6.
CLASS_WEIGHTS = torch.tensor(
    [1.806931, 0.547226, 1.615044],
    dtype=torch.float32,
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 42):
    """
    Set random seeds for reproducible CPU experiments.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# Loss Function
# ============================================================

def build_weighted_cross_entropy(device):
    """
    Build the exact weighted CrossEntropyLoss used for training.

    Class order:
        Angry = 0
        Happy = 1
        Sad   = 2
    """
    weights = CLASS_WEIGHTS.to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    return criterion


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(targets, predictions, average_loss):
    """
    Calculate the three locked baseline metrics:

        WA = Weighted Accuracy / overall accuracy
        UA = Unweighted Accuracy = macro recall
        Weighted F1 = support-weighted F1

    Parameters
    ----------
    targets : list or array
        Ground-truth class indices.

    predictions : list or array
        Predicted class indices.

    average_loss : float
        Sample-weighted average loss for the epoch.
    """

    wa = accuracy_score(targets, predictions)

    ua = recall_score(
        targets,
        predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        targets,
        predictions,
        labels=[0, 1, 2],
        average="weighted",
        zero_division=0,
    )

    return {
        "loss": float(average_loss),
        "ua": float(ua),
        "wa": float(wa),
        "weighted_f1": float(weighted_f1),
    }


# ============================================================
# Epoch Evaluation
# ============================================================

def evaluate_epoch(model, dataloader, device, forward_fn, criterion):
    """
    Evaluate a model on one complete DataLoader.

    This function is used for validation and can also be used
    later for standalone test evaluation.

    It does NOT modify model parameters.
    """

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    with torch.no_grad():

        for batch in dataloader:

            logits, targets = forward_fn(
                model,
                batch,
                device,
            )

            loss = criterion(logits, targets)

            batch_size = targets.size(0)

            # Accumulate sample-weighted loss so that a smaller
            # final batch does not receive the same weight as
            # a full batch.
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = torch.argmax(logits, dim=1)

            all_targets.extend(
                targets.detach().cpu().tolist()
            )

            all_predictions.extend(
                predictions.detach().cpu().tolist()
            )

    average_loss = total_loss / total_samples

    metrics = calculate_metrics(
        all_targets,
        all_predictions,
        average_loss,
    )

    return metrics


# ============================================================
# Best Checkpoint
# ============================================================

def save_best_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_validation_weighted_f1,
):
    """
    Save the best model checkpoint.

    The checkpoint is selected ONLY according to
    validation weighted F1.
    """

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_validation_weighted_f1": best_validation_weighted_f1,
    }

    torch.save(checkpoint, path)


# ============================================================
# CSV Training Log
# ============================================================

def append_training_log(path, row):
    """
    Append one epoch of training/validation results to CSV.

    Creates the CSV file and header if it does not exist.
    """

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    file_exists = os.path.isfile(path)

    fieldnames = [
        "epoch",
        "train_loss",
        "train_ua",
        "train_wa",
        "train_weighted_f1",
        "val_loss",
        "val_ua",
        "val_wa",
        "val_weighted_f1",
        "is_best",
    ]

    with open(
        path,
        mode="a",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# Early Stopping
# ============================================================

class EarlyStopping:
    """
    Early stopping based ONLY on validation weighted F1.

    Example:
        early_stopper = EarlyStopping(patience=7)

        improved = early_stopper.step(val_weighted_f1)

        if improved:
            save_best_checkpoint(...)

        if early_stopper.should_stop:
            break
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def step(self, score: float):
        """
        Update early-stopping state.

        Returns
        -------
        bool
            True if the validation weighted F1 improved.
        """

        if self.best_score is None:
            self.best_score = score
            self.counter = 0
            return True

        if score > self.best_score:
            self.best_score = score
            self.counter = 0
            return True

        self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return False


# ============================================================
# Training Epoch
# ============================================================

def train_epoch(model, dataloader, optimizer, criterion, device, forward_fn):
    """
    Train the model for one complete epoch.

    Parameters
    ----------
    forward_fn:
        Function responsible for extracting model inputs from
        the modality-specific DataLoader batch.

        It must return:
            logits, targets
    """

    model.train()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    for batch in dataloader:

        optimizer.zero_grad()

        logits, targets = forward_fn(
            model,
            batch,
            device,
        )

        loss = criterion(logits, targets)

        loss.backward()

        optimizer.step()

        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predictions = torch.argmax(logits, dim=1)

        all_targets.extend(
            targets.detach().cpu().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

    average_loss = total_loss / total_samples

    metrics = calculate_metrics(
        all_targets,
        all_predictions,
        average_loss,
    )

    return metrics