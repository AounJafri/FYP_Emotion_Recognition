import os
import sys
import tempfile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Allow imports from the project root when running:
# python scripts/verify_training_utils.py
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.Training.training_utils import (
    CLASS_NAMES,
    CLASS_WEIGHTS,
    EarlyStopping,
    append_training_log,
    build_weighted_cross_entropy,
    calculate_metrics,
    evaluate_epoch,
    save_best_checkpoint,
    set_seed,
    train_epoch,
)


# ============================================================
# Verification Helpers
# ============================================================

def check(condition, message):
    """Raise an error immediately if a verification fails."""
    if not condition:
        raise AssertionError(f"FAIL: {message}")

    print(f"PASS: {message}")


# ============================================================
# 1. Constants and Class Weights
# ============================================================

def verify_class_weights():
    print("\n[1] Verifying class weights...")

    expected = torch.tensor(
        [1.806931, 0.547226, 1.615044],
        dtype=torch.float32,
    )

    check(
        CLASS_NAMES == ["Angry", "Happy", "Sad"],
        "Class order is Angry, Happy, Sad",
    )

    check(
        torch.allclose(CLASS_WEIGHTS, expected),
        "Class weights match the locked Checkpoint 6 values",
    )

    criterion = build_weighted_cross_entropy("cpu")

    check(
        isinstance(criterion, nn.CrossEntropyLoss),
        "Weighted CrossEntropyLoss created successfully",
    )

    check(
        torch.allclose(criterion.weight, expected),
        "CrossEntropyLoss contains the exact locked weights",
    )


# ============================================================
# 2. Weighted Loss Numerical Check
# ============================================================

def verify_weighted_loss():
    print("\n[2] Verifying weighted loss calculation...")

    criterion = build_weighted_cross_entropy("cpu")

    # Logits where sample 0 and sample 1 have DIFFERENT individual loss values
    logits = torch.tensor(
        [
            [1.5, 0.2, -0.5],  # Sample 0 loss ~0.45
            [-0.1, 0.8, 1.2],  # Sample 1 loss ~0.89
        ],
        dtype=torch.float32,
    )

    targets = torch.tensor([0, 1], dtype=torch.long)

    loss = criterion(logits, targets)

    check(torch.isfinite(loss), "Weighted loss is finite")
    check(loss.item() > 0, "Weighted loss is positive")

    unweighted = nn.CrossEntropyLoss()
    unweighted_loss = unweighted(logits, targets)

    check(
        not torch.isclose(loss, unweighted_loss),
        "Weighted loss differs from unweighted CrossEntropyLoss",
    )

    print(f"    Weighted loss:   {loss.item():.6f}")
    print(f"    Unweighted loss: {unweighted_loss.item():.6f}")


# ============================================================
# 3. Metric Calculation
# ============================================================

def verify_metrics():
    print("\n[3] Verifying metric calculations...")

    # Construct a small deterministic example.
    #
    # Targets:
    # 0 = Angry
    # 1 = Happy
    # 2 = Sad
    #
    # Predictions contain both correct and incorrect examples.
    targets = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    predictions = [0, 1, 0, 1, 1, 2, 2, 0, 2]

    metrics = calculate_metrics(
        targets,
        predictions,
        average_loss=1.2345,
    )

    required_keys = {
        "loss",
        "ua",
        "wa",
        "weighted_f1",
    }

    check(
        set(metrics.keys()) == required_keys,
        "Metric output contains exactly loss, UA, WA, and Weighted F1",
    )

    check(
        metrics["loss"] == 1.2345,
        "Loss value is preserved correctly",
    )

    for metric_name in ["ua", "wa", "weighted_f1"]:
        check(
            0.0 <= metrics[metric_name] <= 1.0,
            f"{metric_name} is within the valid [0, 1] range",
        )

    # UA must be macro recall.
    # Recalls:
    # Angry: 2/3
    # Happy: 2/3
    # Sad:   2/3
    #
    # Therefore UA = 2/3.
    expected_ua = 2.0 / 3.0

    check(
        abs(metrics["ua"] - expected_ua) < 1e-7,
        "UA equals macro recall",
    )

    # Overall accuracy = 6 / 9.
    expected_wa = 6.0 / 9.0

    check(
        abs(metrics["wa"] - expected_wa) < 1e-7,
        "WA equals overall accuracy",
    )

    print(f"    Loss:         {metrics['loss']:.6f}")
    print(f"    UA:           {metrics['ua']:.6f}")
    print(f"    WA:           {metrics['wa']:.6f}")
    print(f"    Weighted F1:  {metrics['weighted_f1']:.6f}")


# ============================================================
# 4. Early Stopping
# ============================================================

def verify_early_stopping():
    print("\n[4] Verifying early stopping logic...")

    early_stopper = EarlyStopping(patience=3)

    # First score establishes the best score.
    improved = early_stopper.step(0.50)

    check(
        improved is True,
        "First validation score is treated as an improvement",
    )

    check(
        early_stopper.best_score == 0.50,
        "Best score is stored correctly",
    )

    check(
        early_stopper.counter == 0,
        "Counter resets after improvement",
    )

    # Improvement.
    improved = early_stopper.step(0.60)

    check(
        improved is True,
        "Higher validation Weighted F1 is detected as improvement",
    )

    check(
        early_stopper.best_score == 0.60,
        "Best score updates after improvement",
    )

    # Three consecutive non-improvements.
    early_stopper.step(0.59)
    check(
        early_stopper.counter == 1,
        "First non-improvement increments counter",
    )

    early_stopper.step(0.58)
    check(
        early_stopper.counter == 2,
        "Second non-improvement increments counter",
    )

    early_stopper.step(0.57)

    check(
        early_stopper.counter == 3,
        "Third non-improvement reaches patience",
    )

    check(
        early_stopper.should_stop is True,
        "Early stopping activates at patience limit",
    )

    # Verify that an improvement resets the counter
    # when starting from a fresh object.
    early_stopper = EarlyStopping(patience=3)

    early_stopper.step(0.50)
    early_stopper.step(0.49)
    early_stopper.step(0.48)

    check(
        early_stopper.counter == 2,
        "Counter reaches 2 before improvement",
    )

    improved = early_stopper.step(0.60)

    check(
        improved is True,
        "Later improvement is detected",
    )

    check(
        early_stopper.counter == 0,
        "Counter resets after later improvement",
    )

    check(
        early_stopper.should_stop is False,
        "Early stopping remains inactive after improvement",
    )


# ============================================================
# 5. Checkpoint Saving
# ============================================================

def verify_checkpoint_saving():
    print("\n[5] Verifying checkpoint saving...")

    model = nn.Linear(4, 3)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.01,
    )

    with tempfile.TemporaryDirectory() as temp_dir:

        checkpoint_path = os.path.join(
            temp_dir,
            "test_checkpoint.pt",
        )

        save_best_checkpoint(
            path=checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=7,
            best_validation_weighted_f1=0.812345,
        )

        check(
            os.path.isfile(checkpoint_path),
            "Checkpoint file was created",
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        required_keys = {
            "model_state_dict",
            "optimizer_state_dict",
            "epoch",
            "best_validation_weighted_f1",
        }

        check(
            required_keys.issubset(checkpoint.keys()),
            "Checkpoint contains all required fields",
        )

        check(
            checkpoint["epoch"] == 7,
            "Checkpoint epoch is saved correctly",
        )

        check(
            checkpoint["best_validation_weighted_f1"] == 0.812345,
            "Best validation Weighted F1 is saved correctly",
        )

        check(
            isinstance(checkpoint["model_state_dict"], dict),
            "Model state dictionary is saved correctly",
        )

        check(
            isinstance(checkpoint["optimizer_state_dict"], dict),
            "Optimizer state dictionary is saved correctly",
        )


# ============================================================
# 6. CSV Logging
# ============================================================

def verify_csv_logging():
    print("\n[6] Verifying CSV logging...")

    with tempfile.TemporaryDirectory() as temp_dir:

        csv_path = os.path.join(
            temp_dir,
            "training_log.csv",
        )

        row_1 = {
            "epoch": 1,
            "train_loss": 1.20,
            "train_ua": 0.40,
            "train_wa": 0.45,
            "train_weighted_f1": 0.43,
            "val_loss": 1.10,
            "val_ua": 0.42,
            "val_wa": 0.47,
            "val_weighted_f1": 0.45,
            "is_best": True,
        }

        row_2 = {
            "epoch": 2,
            "train_loss": 1.00,
            "train_ua": 0.55,
            "train_wa": 0.60,
            "train_weighted_f1": 0.58,
            "val_loss": 0.95,
            "val_ua": 0.54,
            "val_wa": 0.59,
            "val_weighted_f1": 0.57,
            "is_best": True,
        }

        append_training_log(csv_path, row_1)
        append_training_log(csv_path, row_2)

        check(
            os.path.isfile(csv_path),
            "CSV log file was created",
        )

        with open(
            csv_path,
            mode="r",
            encoding="utf-8",
        ) as csv_file:

            lines = csv_file.readlines()

        # Header + 2 epoch rows.
        check(
            len(lines) == 3,
            "CSV contains one header plus two epoch rows",
        )

        header = lines[0].strip().split(",")

        expected_columns = [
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

        check(
            header == expected_columns,
            "CSV columns are correct and ordered correctly",
        )

        check(
            lines[2].startswith("2,"),
            "Second epoch was appended correctly",
        )


# ============================================================
# 7. Train/Evaluate Epoch Integration Test
# ============================================================

class TinyModel(nn.Module):
    """
    Small model used only to verify the training utility flow.

    This is NOT part of the FYP model architecture.
    """

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(4, 3)

    def forward(self, x):
        return self.linear(x)


def tiny_forward_fn(model, batch, device):
    """
    Adapter for the generic train/evaluation utilities.
    """

    inputs, targets = batch

    inputs = inputs.to(device)
    targets = targets.to(device)

    logits = model(inputs)

    return logits, targets


def verify_train_and_evaluate_epoch():
    print("\n[7] Verifying train/evaluation epoch integration...")

    set_seed(42)

    inputs = torch.randn(
        12,
        4,
        dtype=torch.float32,
    )

    targets = torch.tensor(
        [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
        dtype=torch.long,
    )

    dataset = TensorDataset(
        inputs,
        targets,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    model = TinyModel()

    criterion = build_weighted_cross_entropy("cpu")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.01,
    )

    train_metrics = train_epoch(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        criterion=criterion,
        device="cpu",
        forward_fn=tiny_forward_fn,
    )

    check(
        set(train_metrics.keys())
        == {"loss", "ua", "wa", "weighted_f1"},
        "Training epoch returns the required metrics",
    )

    check(
        all(
            torch.isfinite(
                torch.tensor(value)
            )
            for value in train_metrics.values()
        ),
        "Training epoch metrics are finite",
    )

    evaluation_metrics = evaluate_epoch(
        model=model,
        dataloader=dataloader,
        device="cpu",
        forward_fn=tiny_forward_fn,
        criterion=criterion,
    )

    check(
        set(evaluation_metrics.keys())
        == {"loss", "ua", "wa", "weighted_f1"},
        "Evaluation epoch returns the required metrics",
    )

    check(
        all(
            torch.isfinite(
                torch.tensor(value)
            )
            for value in evaluation_metrics.values()
        ),
        "Evaluation epoch metrics are finite",
    )

    print("    Train metrics:", train_metrics)
    print("    Eval metrics: ", evaluation_metrics)


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("VERIFY TRAINING UTILITIES")
    print("=" * 65)

    verify_class_weights()
    verify_weighted_loss()
    verify_metrics()
    verify_early_stopping()
    verify_checkpoint_saving()
    verify_csv_logging()
    verify_train_and_evaluate_epoch()

    print("\n" + "=" * 65)
    print("ALL TRAINING UTILITY CHECKS PASSED")
    print("=" * 65)
    print("\nTraining utilities are ready for Audio baseline training.")


if __name__ == "__main__":
    main()