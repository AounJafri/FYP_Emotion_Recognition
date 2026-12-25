from pathlib import Path
import sys

import torch
import torch.optim as optim

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.roberta_bilstm import RobertaBiLSTM
from scripts.build_dataloaders import train_loader, val_loader
from scripts.Training.training_utils import (
    CLASS_WEIGHTS,
    set_seed,
    build_weighted_cross_entropy,
    train_epoch,
    evaluate_epoch,
    save_best_checkpoint,
    append_training_log,
    EarlyStopping,
)


# ============================================================
# Configuration — LOCKED FOR CHECKPOINT 7.3
# ============================================================

SEED = 42

MAX_EPOCHS = 20
PATIENCE = 5

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results" / "text_baseline"

BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "roberta_bilstm_best.pt"
TRAINING_LOG_PATH = RESULTS_DIR / "training_log.csv"


# ============================================================
# Forward function
# ============================================================

def forward_fn(model, batch, device):
    """
    Text baseline forward pass helper matching training_utils.py expectations.
    Returns:
        logits (torch.Tensor): Model output logits (batch_size, num_classes)
        targets (torch.Tensor): Ground truth labels (batch_size,)
    """
    # Extract text modal inputs and labels, pushing them to device
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    targets = batch["label"].to(device)

    # Model forward pass
    logits = model(input_ids=input_ids, attention_mask=attention_mask)

    return logits, targets


# ============================================================
# Main training
# ============================================================

def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TEXT-ONLY BASELINE TRAINING")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Max epochs: {MAX_EPOCHS}")
    print(f"Early stopping patience: {PATIENCE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print()

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test DataLoader: NOT USED during training")
    print()

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = RobertaBiLSTM().to(device)

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = build_weighted_cross_entropy(device)

    print("Weighted CrossEntropyLoss:")
    print(
        f"  Angry: {CLASS_WEIGHTS[0].item():.6f}\n"
        f"  Happy: {CLASS_WEIGHTS[1].item():.6f}\n"
        f"  Sad:   {CLASS_WEIGHTS[2].item():.6f}"
    )
    print()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    early_stopping = EarlyStopping(patience=PATIENCE)

    best_val_weighted_f1 = float("-inf")
    best_epoch = None

    # --------------------------------------------------------
    # Training log
    # --------------------------------------------------------

    if TRAINING_LOG_PATH.exists():
        TRAINING_LOG_PATH.unlink()

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        print("=" * 70)
        print(f"EPOCH {epoch}/{MAX_EPOCHS}")
        print("=" * 70)

        # -------------------------
        # Training
        # -------------------------

        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            forward_fn=forward_fn,
        )

        # -------------------------
        # Validation
        # -------------------------

        val_metrics = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            forward_fn=forward_fn,
        )

        # -------------------------
        # Check whether best
        # -------------------------

        current_val_f1 = val_metrics["weighted_f1"]

        is_best = current_val_f1 > best_val_weighted_f1

        if is_best:
            best_val_weighted_f1 = current_val_f1
            best_epoch = epoch

            save_best_checkpoint(
                path=BEST_CHECKPOINT_PATH,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_validation_weighted_f1=best_val_weighted_f1,
            )

        # -------------------------
        # Print metrics
        # -------------------------

        print(
            f"Train | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"UA: {train_metrics['ua']:.4f} | "
            f"WA: {train_metrics['wa']:.4f} | "
            f"Weighted F1: {train_metrics['weighted_f1']:.4f}"
        )

        print(
            f"Val   | "
            f"Loss: {val_metrics['loss']:.4f} | "
            f"UA: {val_metrics['ua']:.4f} | "
            f"WA: {val_metrics['wa']:.4f} | "
            f"Weighted F1: {val_metrics['weighted_f1']:.4f}"
        )

        if is_best:
            print(
                f"*** NEW BEST MODEL "
                f"(Validation Weighted F1: {best_val_weighted_f1:.4f}) ***"
            )
        else:
            print("No improvement.")

        # -------------------------
        # CSV log
        # -------------------------

        log_row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_ua": train_metrics["ua"],
            "train_wa": train_metrics["wa"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "val_loss": val_metrics["loss"],
            "val_ua": val_metrics["ua"],
            "val_wa": val_metrics["wa"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "is_best": is_best,
        }

        append_training_log(
            TRAINING_LOG_PATH,
            log_row,
        )

        # -------------------------
        # Early stopping
        # -------------------------

        early_stopping.step(current_val_f1)

        if early_stopping.should_stop:
            print()
            print(
                f"Early stopping triggered after epoch {epoch}."
            )
            break

        print()

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("=" * 70)
    print("TEXT BASELINE TRAINING COMPLETE")
    print("=" * 70)

    print(f"Best epoch: {best_epoch}")
    print(
        f"Best validation Weighted F1: "
        f"{best_val_weighted_f1:.6f}"
    )

    print(f"Best checkpoint:")
    print(BEST_CHECKPOINT_PATH)

    print(f"Training log:")
    print(TRAINING_LOG_PATH)

    print()
    print("Test set was NOT evaluated during training.")
    print("Test evaluation will be performed separately.")


if __name__ == "__main__":
    main()