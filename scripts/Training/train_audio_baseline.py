from pathlib import Path
import sys

import pandas as pd
import torch
from torch.optim import AdamW


# ================================================================
# PROJECT PATH
# ================================================================

# train_audio_baseline.py is inside:
# scripts/Training/
#
# Therefore, go two levels up to reach the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ================================================================
# PROJECT IMPORTS
# ================================================================

from models.audio_alexnet import AudioAlexNet

from scripts.build_dataloaders import (
    train_loader,
    val_loader,
)

from scripts.Training.training_utils import (
    CLASS_WEIGHTS,
    EarlyStopping,
    append_training_log,
    build_weighted_cross_entropy,
    evaluate_epoch,
    save_best_checkpoint,
    set_seed,
    train_epoch,
)


# ================================================================
# CONFIGURATION
# ================================================================

SEED = 42

DEVICE = torch.device("cpu")

# Audio baseline training configuration — LOCKED.
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 7

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01

# Training utilities already use the verified batch size of 16
# through the DataLoader.

# Paths
NORMALIZATION_STATS_PATH = (
    PROJECT_ROOT / "data" / "audio_normalization_stats_train.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "audio_alexnet_best.pt"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "audio_baseline"
)

TRAINING_LOG_PATH = (
    RESULTS_DIR / "training_log.csv"
)


# ================================================================
# AUDIO NORMALIZATION
# ================================================================

def load_audio_normalization_stats():
    """
    Load the training-only audio normalization statistics.

    The statistics were calculated from the training split only
    during Checkpoint 7.1.1.

    The same mean/std are then applied to train and validation
    data. The raw .npy Mel files remain unchanged.
    """

    if not NORMALIZATION_STATS_PATH.exists():
        raise FileNotFoundError(
            f"Audio normalization statistics not found:\n"
            f"{NORMALIZATION_STATS_PATH}"
        )

    stats_df = pd.read_csv(NORMALIZATION_STATS_PATH)

    # Support the two common layouts without silently accepting
    # an unknown file structure.
    if {"mean", "std"}.issubset(stats_df.columns):

        mean = float(stats_df["mean"].iloc[0])
        std = float(stats_df["std"].iloc[0])

    elif {"statistic", "value"}.issubset(stats_df.columns):

        stats = dict(
            zip(
                stats_df["statistic"].astype(str).str.lower(),
                stats_df["value"],
            )
        )

        if "mean" not in stats or "std" not in stats:
            raise ValueError(
                "Normalization statistics CSV contains "
                "'statistic/value' columns but does not contain "
                "both mean and std."
            )

        mean = float(stats["mean"])
        std = float(stats["std"])

    else:
        raise ValueError(
            "Unexpected normalization statistics CSV format.\n"
            "Expected either columns ['mean', 'std'] or "
            "['statistic', 'value']."
        )

    if not torch.isfinite(torch.tensor(mean)):
        raise ValueError(f"Invalid normalization mean: {mean}")

    if not torch.isfinite(torch.tensor(std)):
        raise ValueError(f"Invalid normalization std: {std}")

    if std <= 0:
        raise ValueError(
            f"Normalization standard deviation must be > 0. "
            f"Got: {std}"
        )

    return mean, std


# ================================================================
# FORWARD FUNCTION
# ================================================================

def audio_forward_fn(model, batch, device, audio_mean, audio_std):
    """
    Prepare an Audio DataLoader batch and run the AudioAlexNet.

    The DataLoader returns raw prepared Mel tensors:
        [batch, 3, 224, 224]

    Normalization is applied here using TRAINING-SPLIT statistics.
    """

    audio = batch["audio"].to(device)
    targets = batch["label"].to(device)

    audio = (
        audio - audio_mean
    ) / audio_std

    logits = model(audio)

    return logits, targets


# ================================================================
# MAIN TRAINING
# ================================================================

def main():

    print("=" * 70)
    print("CHECKPOINT 7.3.2 — AUDIO ALEXNET BASELINE TRAINING")
    print("=" * 70)

    # ------------------------------------------------------------
    # Reproducibility
    # ------------------------------------------------------------

    set_seed(SEED)

    print(f"\nDevice            : {DEVICE}")
    print(f"Random seed       : {SEED}")
    print(f"Maximum epochs    : {MAX_EPOCHS}")
    print(f"Early-stop patience: {EARLY_STOPPING_PATIENCE}")
    print(f"Learning rate     : {LEARNING_RATE}")
    print(f"Weight decay      : {WEIGHT_DECAY}")

    # ------------------------------------------------------------
    # Normalization statistics
    # ------------------------------------------------------------

    audio_mean, audio_std = load_audio_normalization_stats()

    print("\nAudio normalization:")
    print(f"  Training mean : {audio_mean:.6f}")
    print(f"  Training std  : {audio_std:.6f}")

    # Convert to scalar tensors so normalization is performed
    # directly on the batch tensor.
    audio_mean = torch.tensor(
        audio_mean,
        dtype=torch.float32,
        device=DEVICE,
    )

    audio_std = torch.tensor(
        audio_std,
        dtype=torch.float32,
        device=DEVICE,
    )

    # ------------------------------------------------------------
    # DataLoader verification
    # ------------------------------------------------------------

    print("\nDataLoaders:")
    print(f"  Train batches      : {len(train_loader)}")
    print(f"  Validation batches : {len(val_loader)}")
    print("  Test DataLoader    : NOT USED during training")

    # ------------------------------------------------------------
    # Model
    # ------------------------------------------------------------

    print("\nCreating AudioAlexNet...")

    model = AudioAlexNet().to(DEVICE)

    print(
        f"  Trainable parameters: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )

    # ------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------

    criterion = build_weighted_cross_entropy(DEVICE)

    print("\nWeighted CrossEntropyLoss:")
    print(
        f"  Angry : {CLASS_WEIGHTS[0].item():.6f}"
    )
    print(
        f"  Happy : {CLASS_WEIGHTS[1].item():.6f}"
    )
    print(
        f"  Sad   : {CLASS_WEIGHTS[2].item():.6f}"
    )

    # ------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ------------------------------------------------------------
    # Early stopping
    # ------------------------------------------------------------

    early_stopper = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE
    )

    # ------------------------------------------------------------
    # Output directories
    # ------------------------------------------------------------

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove an old log so this run produces a clean experiment log.
    if TRAINING_LOG_PATH.exists():
        TRAINING_LOG_PATH.unlink()

    # ------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    for epoch in range(1, MAX_EPOCHS + 1):

        # ========================================================
        # TRAIN
        # ========================================================

        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=DEVICE,
            forward_fn=lambda model, batch, device: audio_forward_fn(
                model,
                batch,
                device,
                audio_mean,
                audio_std,
            ),
        )

        # ========================================================
        # VALIDATION
        # ========================================================

        # IMPORTANT:
        # Only Train and Validation are evaluated here.
        # Test data is intentionally never accessed.
        val_metrics = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            device=DEVICE,
            forward_fn=lambda model, batch, device: audio_forward_fn(
                model,
                batch,
                device,
                audio_mean,
                audio_std,
            ),
            criterion=criterion,
        )

        # ========================================================
        # BEST CHECKPOINT DECISION
        # ========================================================

        improved = early_stopper.step(
            val_metrics["weighted_f1"]
        )

        if improved:

            save_best_checkpoint(
                path=str(CHECKPOINT_PATH),
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_validation_weighted_f1=(
                    val_metrics["weighted_f1"]
                ),
            )

        # ========================================================
        # LOGGING
        # ========================================================

        append_training_log(
            path=str(TRAINING_LOG_PATH),
            row={
                "epoch": epoch,

                "train_loss": train_metrics["loss"],
                "train_ua": train_metrics["ua"],
                "train_wa": train_metrics["wa"],
                "train_weighted_f1": (
                    train_metrics["weighted_f1"]
                ),

                "val_loss": val_metrics["loss"],
                "val_ua": val_metrics["ua"],
                "val_wa": val_metrics["wa"],
                "val_weighted_f1": (
                    val_metrics["weighted_f1"]
                ),

                "is_best": improved,
            },
        )

        # ========================================================
        # CONSOLE OUTPUT
        # ========================================================

        print(
            f"\nEpoch {epoch:02d}/{MAX_EPOCHS}"
        )

        print(
            f"  Train | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"UA: {train_metrics['ua']:.4f} | "
            f"WA: {train_metrics['wa']:.4f} | "
            f"Weighted F1: {train_metrics['weighted_f1']:.4f}"
        )

        print(
            f"  Val   | "
            f"Loss: {val_metrics['loss']:.4f} | "
            f"UA: {val_metrics['ua']:.4f} | "
            f"WA: {val_metrics['wa']:.4f} | "
            f"Weighted F1: {val_metrics['weighted_f1']:.4f}"
        )

        if improved:
            print(
                "  Checkpoint: SAVED "
                "(new best validation Weighted F1)"
            )
        else:
            print(
                f"  Checkpoint: not improved "
                f"(patience "
                f"{early_stopper.counter}/"
                f"{EARLY_STOPPING_PATIENCE})"
            )

        # ========================================================
        # EARLY STOPPING
        # ========================================================

        if early_stopper.should_stop:

            print(
                "\nEarly stopping triggered."
            )

            print(
                f"Best validation Weighted F1: "
                f"{early_stopper.best_score:.6f}"
            )

            break

    # ------------------------------------------------------------
    # Training complete
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print("AUDIO BASELINE TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"\nBest validation Weighted F1: "
        f"{early_stopper.best_score:.6f}"
    )

    print(
        f"Best checkpoint: "
        f"{CHECKPOINT_PATH}"
    )

    print(
        f"Training log: "
        f"{TRAINING_LOG_PATH}"
    )

    print(
        "\nIMPORTANT: Test Session 2 was NOT evaluated during training."
    )

    print(
        "Test evaluation will be performed separately after "
        "the best checkpoint is loaded."
    )


if __name__ == "__main__":
    main()
