from pathlib import Path
import sys

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Project imports
# ============================================================

from models.roberta_bilstm import RobertaBiLSTM
from scripts.build_dataloaders import test_loader
from scripts.Training.training_utils import (
    CLASS_NAMES,
    CLASS_WEIGHTS,
    build_weighted_cross_entropy,
    set_seed,
)


# ============================================================
# Configuration
# ============================================================

SEED = 42

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "roberta_bilstm_best.pt"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "text_baseline"
)

TEST_METRICS_PATH = RESULTS_DIR / "test_metrics.csv"
CLASSIFICATION_REPORT_PATH = (
    RESULTS_DIR / "classification_report.csv"
)
CONFUSION_MATRIX_PATH = (
    RESULTS_DIR / "confusion_matrix.csv"
)


# ============================================================
# Main evaluation
# ============================================================

def main():

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("TEXT-ONLY BASELINE EVALUATION")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print()

    # --------------------------------------------------------
    # Check checkpoint
    # --------------------------------------------------------

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    checkpoint_epoch = checkpoint["epoch"]
    best_val_f1 = checkpoint[
        "best_validation_weighted_f1"
    ]

    print("Checkpoint information:")
    print(f"  Epoch: {checkpoint_epoch}")
    print(
        f"  Best validation Weighted F1: "
        f"{best_val_f1:.6f}"
    )
    print()

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = RobertaBiLSTM().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(
        f"Trainable parameters: "
        f"{trainable_params:,}"
    )
    print()

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = build_weighted_cross_entropy(device)

    print("Weighted CrossEntropyLoss:")
    print(
        f"  Angry: {CLASS_WEIGHTS[0].item():.6f}"
    )
    print(
        f"  Happy: {CLASS_WEIGHTS[1].item():.6f}"
    )
    print(
        f"  Sad:   {CLASS_WEIGHTS[2].item():.6f}"
    )
    print()

    # --------------------------------------------------------
    # Test DataLoader
    # --------------------------------------------------------

    print(
        f"Test samples: {len(test_loader.dataset)}"
    )
    print(
        f"Test batches: {len(test_loader)}"
    )
    print(
        "Test shuffle: False"
    )
    print()

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    all_targets = []
    all_predictions = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for batch in test_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch[
                "attention_mask"
            ].to(device)

            labels = batch["label"].to(device)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss = criterion(
                logits,
                labels
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            batch_size = labels.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            all_targets.extend(
                labels.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

    # --------------------------------------------------------
    # Convert to pandas-friendly values
    # --------------------------------------------------------

    test_loss = (
        total_loss / total_samples
    )

    targets = all_targets
    predictions = all_predictions

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    test_wa = accuracy_score(
        targets,
        predictions
    )

    test_ua = recall_score(
        targets,
        predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    test_weighted_f1 = f1_score(
        targets,
        predictions,
        labels=[0, 1, 2],
        average="weighted",
        zero_division=0,
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        targets,
        predictions,
        labels=[0, 1, 2],
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    cm_df.index.name = "Actual"

    # --------------------------------------------------------
    # Save overall metrics
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(
        {
            "metric": [
                "test_loss",
                "test_ua",
                "test_wa",
                "test_weighted_f1",
                "checkpoint_epoch",
                "best_validation_weighted_f1",
            ],
            "value": [
                test_loss,
                test_ua,
                test_wa,
                test_weighted_f1,
                checkpoint_epoch,
                best_val_f1,
            ],
        }
    )

    metrics_df.to_csv(
        TEST_METRICS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Save classification report
    # --------------------------------------------------------

    report_df.to_csv(
        CLASSIFICATION_REPORT_PATH
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    cm_df.to_csv(
        CONFUSION_MATRIX_PATH
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("=" * 70)
    print("TEXT BASELINE — TEST RESULTS")
    print("=" * 70)

    print(
        f"Checkpoint epoch: "
        f"{checkpoint_epoch}"
    )

    print(
        f"Best validation Weighted F1: "
        f"{best_val_f1:.6f}"
    )

    print()

    print(
        f"Test Loss:          {test_loss:.4f}"
    )
    print(
        f"Test UA:            {test_ua:.4f}"
    )
    print(
        f"Test WA:            {test_wa:.4f}"
    )
    print(
        f"Test Weighted F1:   "
        f"{test_weighted_f1:.4f}"
    )

    print()
    print("Per-class results:")

    for class_name in CLASS_NAMES:

        row = report_df.loc[class_name]

        print(
            f"  {class_name:<6} "
            f"Precision: {row['precision']:.4f} | "
            f"Recall: {row['recall']:.4f} | "
            f"F1: {row['f1-score']:.4f} | "
            f"Support: {int(row['support'])}"
        )

    print()
    print("Confusion Matrix:")
    print(cm_df)

    print()
    print("Saved:")
    print(TEST_METRICS_PATH)
    print(CLASSIFICATION_REPORT_PATH)
    print(CONFUSION_MATRIX_PATH)

    print()
    print(
        "Test evaluation completed. "
        "No training was performed."
    )


if __name__ == "__main__":
    main()