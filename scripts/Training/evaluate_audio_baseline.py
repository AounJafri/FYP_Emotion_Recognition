from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
from models.audio_alexnet import AudioAlexNet
from scripts.build_dataloaders import test_loader
from scripts.Training.training_utils import (
    CLASS_NAMES,
    build_weighted_cross_entropy,
    set_seed,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
SEED = 42
DEVICE = torch.device("cpu")

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "audio_alexnet_best.pt"

NORMALIZATION_STATS_PATH = (
    PROJECT_ROOT / "data" / "audio_normalization_stats_train.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "audio_baseline"

METRICS_PATH = RESULTS_DIR / "test_metrics.csv"
CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report.csv"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.csv"


# ---------------------------------------------------------------------
# Load training normalization statistics
# ---------------------------------------------------------------------
def load_normalization_stats(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Audio normalization statistics not found:\n{path}"
        )

    stats_df = pd.read_csv(path)

    # Supported format 1:
    # mean,std
    #
    # Supported format 2:
    # statistic,value
    if {"mean", "std"}.issubset(stats_df.columns):
        mean = float(stats_df.loc[0, "mean"])
        std = float(stats_df.loc[0, "std"])

    elif {"statistic", "value"}.issubset(stats_df.columns):
        stats = dict(
            zip(
                stats_df["statistic"].astype(str),
                stats_df["value"].astype(float),
            )
        )

        if "mean" not in stats or "std" not in stats:
            raise ValueError(
                "Normalization statistics CSV must contain mean and std."
            )

        mean = float(stats["mean"])
        std = float(stats["std"])

    else:
        raise ValueError(
            "Unrecognized normalization statistics format.\n"
            f"Columns found: {list(stats_df.columns)}"
        )

    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("Normalization mean/std contains NaN or Inf.")

    if std <= 0:
        raise ValueError("Normalization std must be greater than zero.")

    return mean, std


# ---------------------------------------------------------------------
# Audio forward function
# ---------------------------------------------------------------------
def audio_forward_fn(model, batch, device, audio_mean, audio_std):
    audio = batch["audio"].to(device=device, dtype=torch.float32)
    labels = batch["label"].to(device=device, dtype=torch.long)

    audio = (audio - audio_mean) / audio_std

    logits = model(audio)

    return logits, labels


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------
def main():
    print("=" * 70)
    print("CHECKPOINT 7.4 — AUDIO ALEXNET BASELINE TEST EVALUATION")
    print("=" * 70)

    set_seed(SEED)

    print()
    print(f"Device        : {DEVICE}")
    print(f"Random seed   : {SEED}")
    print(f"Checkpoint    : {CHECKPOINT_PATH}")
    print()

    # -------------------------------------------------------------
    # Verify checkpoint
    # -------------------------------------------------------------
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Best audio checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    # -------------------------------------------------------------
    # Load normalization statistics
    # -------------------------------------------------------------
    audio_mean_value, audio_std_value = load_normalization_stats(
        NORMALIZATION_STATS_PATH
    )

    audio_mean = torch.tensor(
        audio_mean_value,
        dtype=torch.float32,
        device=DEVICE,
    )

    audio_std = torch.tensor(
        audio_std_value,
        dtype=torch.float32,
        device=DEVICE,
    )

    print("Audio normalization:")
    print(f"  Training mean : {audio_mean_value:.6f}")
    print(f"  Training std  : {audio_std_value:.6f}")
    print()

    # -------------------------------------------------------------
    # Test DataLoader
    # -------------------------------------------------------------
    print("Test DataLoader:")
    print(f"  Test samples  : {len(test_loader.dataset)}")
    print(f"  Test batches  : {len(test_loader)}")
    print("  Test shuffle  : False")
    print()

    # -------------------------------------------------------------
    # Create model
    # -------------------------------------------------------------
    print("Creating AudioAlexNet...")

    model = AudioAlexNet().to(DEVICE)

    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # -------------------------------------------------------------
    # Load best checkpoint
    # -------------------------------------------------------------
    print()
    print("Loading best checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model_state_dict'."
        )

    model.load_state_dict(checkpoint["model_state_dict"])

    checkpoint_epoch = checkpoint.get("epoch", "unknown")
    checkpoint_best_f1 = checkpoint.get(
        "best_validation_weighted_f1",
        "unknown",
    )

    print(f"  Checkpoint epoch          : {checkpoint_epoch}")
    print(f"  Best validation Weighted F1: {checkpoint_best_f1}")

    # -------------------------------------------------------------
    # Weighted loss
    # -------------------------------------------------------------
    criterion = build_weighted_cross_entropy(DEVICE)

    print()
    print("Weighted CrossEntropyLoss:")
    print(f"  Angry : {criterion.weight[0].item():.6f}")
    print(f"  Happy : {criterion.weight[1].item():.6f}")
    print(f"  Sad   : {criterion.weight[2].item():.6f}")

    # -------------------------------------------------------------
    # Evaluation
    # -------------------------------------------------------------
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    print()
    print("=" * 70)
    print("STARTING TEST EVALUATION")
    print("=" * 70)

    with torch.no_grad():

        for batch in test_loader:

            logits, labels = audio_forward_fn(
                model=model,
                batch=batch,
                device=DEVICE,
                audio_mean=audio_mean,
                audio_std=audio_std,
            )

            loss = criterion(logits, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = torch.argmax(logits, dim=1)

            all_targets.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(predictions.cpu().numpy().tolist())

    if total_samples == 0:
        raise RuntimeError("Test DataLoader produced zero samples.")

    test_loss = total_loss / total_samples

    all_targets = np.asarray(all_targets, dtype=np.int64)
    all_predictions = np.asarray(all_predictions, dtype=np.int64)

    # -------------------------------------------------------------
    # Overall metrics
    # -------------------------------------------------------------
    test_wa = accuracy_score(
        all_targets,
        all_predictions,
    )

    test_ua = recall_score(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    test_weighted_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
        average="weighted",
        zero_division=0,
    )

    # -------------------------------------------------------------
    # Per-class metrics
    # -------------------------------------------------------------
    precision = precision_score(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    recall = recall_score(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    f1 = f1_score(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    report = classification_report(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    # -------------------------------------------------------------
    # Confusion matrix
    # -------------------------------------------------------------
    cm = confusion_matrix(
        all_targets,
        all_predictions,
        labels=[0, 1, 2],
    )

    # -------------------------------------------------------------
    # Print results
    # -------------------------------------------------------------
    print()
    print("=" * 70)
    print("AUDIO BASELINE — TEST RESULTS")
    print("=" * 70)

    print(f"Test samples        : {total_samples}")
    print(f"Test Loss           : {test_loss:.4f}")
    print(f"Test UA             : {test_ua:.4f}")
    print(f"Test WA             : {test_wa:.4f}")
    print(f"Test Weighted F1    : {test_weighted_f1:.4f}")

    print()
    print("Per-class metrics:")
    print(
        f"{'Class':<10}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'Support':>12}"
    )

    for idx, class_name in enumerate(CLASS_NAMES):
        class_support = int(np.sum(all_targets == idx))

        print(
            f"{class_name:<10}"
            f"{precision[idx]:>12.4f}"
            f"{recall[idx]:>12.4f}"
            f"{f1[idx]:>12.4f}"
            f"{class_support:>12}"
        )

    print()
    print("Confusion Matrix")
    print("Rows = True class | Columns = Predicted class")
    print()
    print(
        f"{'':>12}"
        f"{CLASS_NAMES[0]:>10}"
        f"{CLASS_NAMES[1]:>10}"
        f"{CLASS_NAMES[2]:>10}"
    )

    for i, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name:>12}"
            f"{cm[i, 0]:>10}"
            f"{cm[i, 1]:>10}"
            f"{cm[i, 2]:>10}"
        )

    # -------------------------------------------------------------
    # Save results
    # -------------------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(
        [
            {
                "test_loss": test_loss,
                "test_ua": test_ua,
                "test_wa": test_wa,
                "test_weighted_f1": test_weighted_f1,
                "checkpoint_epoch": checkpoint_epoch,
                "best_validation_weighted_f1": checkpoint_best_f1,
                "test_samples": total_samples,
            }
        ]
    )

    metrics_df.to_csv(
        METRICS_PATH,
        index=False,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        CLASSIFICATION_REPORT_PATH,
        index=True,
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    cm_df.index.name = "true_class"
    cm_df.to_csv(
        CONFUSION_MATRIX_PATH,
        index=True,
    )

    print()
    print("=" * 70)
    print("AUDIO BASELINE TEST EVALUATION COMPLETE")
    print("=" * 70)

    print()
    print(f"Metrics saved              : {METRICS_PATH}")
    print(f"Classification report saved: {CLASSIFICATION_REPORT_PATH}")
    print(f"Confusion matrix saved     : {CONFUSION_MATRIX_PATH}")

    print()
    print("IMPORTANT:")
    print("This evaluation used the saved best checkpoint only.")
    print("No training was performed.")
    print("No validation data was used.")
    print("Test Session 2 was evaluated exactly once in this script.")


if __name__ == "__main__":
    main()