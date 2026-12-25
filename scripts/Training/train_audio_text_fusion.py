from pathlib import Path

import pandas as pd
import torch

from models.audio_text_fusion import AudioTextFusion

from scripts.build_dataloaders import (
    train_loader,
    val_loader,
    test_loader,
)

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
# Configuration
# ============================================================

SEED = 42

MAX_EPOCHS = 20
PATIENCE = 7

AUDIO_LR = 1e-5
TEXT_LR = 1e-5
FUSION_LR = 1e-4

WEIGHT_DECAY = 0.01

AUDIO_CHECKPOINT = Path(
    "checkpoints/audio_alexnet_best.pt"
)

TEXT_CHECKPOINT = Path(
    "checkpoints/roberta_bilstm_best.pt"
)

FUSION_CHECKPOINT = (
    "checkpoints/audio_text_fusion_best.pt"
)

TRAINING_LOG = (
    "results/audio_text_fusion/training_log.csv"
)

NORMALIZATION_STATS = Path(
    "data/audio_normalization_stats_train.csv"
)


# ============================================================
# Device
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# Load training-only audio normalization statistics
# ============================================================

def load_audio_normalization_stats():
    # Adjust path to match your data directory location if needed
    stats_path = Path("data/audio_normalization_stats_train.csv")
    if not stats_path.exists():
        stats_path = Path("artifacts/audio_normalization_stats_train.csv")
        
    df = pd.read_csv(stats_path)
    
    # Map the 'statistic' column to its corresponding 'value'
    stats_dict = dict(zip(df['statistic'].astype(str).str.strip().str.lower(), df['value']))
    
    if 'mean' not in stats_dict or 'std' not in stats_dict:
        raise ValueError(
            f"Expected 'mean' and 'std' in 'statistic' column of {stats_path}. "
            f"Found keys: {list(stats_dict.keys())}"
        )
        
    mean_val = float(stats_dict['mean'])
    std_val = float(stats_dict['std'])
    
    print(f"Loaded Audio Normalization Stats -> Mean: {mean_val:.6f}, Std: {std_val:.6f}")
    return mean_val, std_val

# ============================================================
# Forward function
# ============================================================

def fusion_forward(
    model,
    batch,
    device,
):
    """
    Extract the Audio + Text inputs from one DataLoader batch,
    apply the locked audio normalization, and return:

        logits, targets
    """

    audio = batch["audio"].to(
        device,
        dtype=torch.float32,
    )

    input_ids = batch["input_ids"].to(
        device
    )

    attention_mask = batch["attention_mask"].to(
        device
    )

    targets = batch["label"].to(
        device
    )

    # Training-only global normalization statistics.
    audio = (
        audio - AUDIO_MEAN
    ) / AUDIO_STD

    logits = model(
        audio,
        input_ids,
        attention_mask,
    )

    return logits, targets


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("CHECKPOINT 8.3 — AUDIO + TEXT FUSION TRAINING")
    print("=" * 70)

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    set_seed(SEED)

    print(
        f"\nDevice              : {DEVICE}"
    )
    print(
        f"Seed                : {SEED}"
    )
    print(
        f"Maximum epochs      : {MAX_EPOCHS}"
    )
    print(
        f"Early stopping      : {PATIENCE}"
    )
    print(
        "Early-stop criterion: Validation Weighted F1"
    )

    print(
        f"Audio branch LR     : {AUDIO_LR}"
    )
    print(
        f"Text branch LR      : {TEXT_LR}"
    )
    print(
        f"Fusion/head LR      : {FUSION_LR}"
    )
    print(
        f"Weight decay        : {WEIGHT_DECAY}"
    )

    # --------------------------------------------------------
    # Verify required checkpoints
    # --------------------------------------------------------

    print("\nChecking required files...")

    if not AUDIO_CHECKPOINT.exists():
        raise FileNotFoundError(
            "Audio baseline checkpoint not found: "
            f"{AUDIO_CHECKPOINT}"
        )

    if not TEXT_CHECKPOINT.exists():
        raise FileNotFoundError(
            "Text baseline checkpoint not found: "
            f"{TEXT_CHECKPOINT}"
        )

    if not NORMALIZATION_STATS.exists():
        raise FileNotFoundError(
            "Audio normalization statistics not found: "
            f"{NORMALIZATION_STATS}"
        )

    print(
        "Audio baseline checkpoint : PASS"
    )
    print(
        "Text baseline checkpoint  : PASS"
    )
    print(
        "Normalization statistics  : PASS"
    )

    # --------------------------------------------------------
    # Load audio normalization
    # --------------------------------------------------------

    global AUDIO_MEAN
    global AUDIO_STD

    AUDIO_MEAN, AUDIO_STD = (
        load_audio_normalization_stats()
    )

    print("\nAudio normalization:")
    print(
        f"  Mean = {AUDIO_MEAN:.6f}"
    )
    print(
        f"  Std  = {AUDIO_STD:.6f}"
    )

    # --------------------------------------------------------
    # DataLoader information
    # --------------------------------------------------------

    print("\nDataLoader information:")
    print(
        f"  Train samples      : "
        f"{len(train_loader.dataset)}"
    )
    print(
        f"  Validation samples : "
        f"{len(val_loader.dataset)}"
    )
    print(
        f"  Test samples       : "
        f"{len(test_loader.dataset)}"
    )

    print(
        "  Train shuffle      : True"
    )
    print(
        "  Validation shuffle : False"
    )
    print(
        "  Test loader        : NOT USED"
    )

    # --------------------------------------------------------
    # Create fusion model
    # --------------------------------------------------------

    print("\nCreating Audio + Text Fusion model...")

    model = AudioTextFusion()

    # --------------------------------------------------------
    # Load best unimodal checkpoints
    # --------------------------------------------------------

    print(
        "\nLoading best unimodal checkpoints..."
    )

    checkpoint_info = (
        model.load_unimodal_checkpoints(
            AUDIO_CHECKPOINT,
            TEXT_CHECKPOINT,
        )
    )

    print(
        "Audio checkpoint epoch       : "
        f"{checkpoint_info['audio_epoch']}"
    )

    print(
        "Audio best validation WF1    : "
        f"{checkpoint_info['audio_best_validation_weighted_f1']:.6f}"
    )

    print(
        "Text checkpoint epoch        : "
        f"{checkpoint_info['text_epoch']}"
    )

    print(
        "Text best validation WF1     : "
        f"{checkpoint_info['text_best_validation_weighted_f1']:.6f}"
    )

    # --------------------------------------------------------
    # Move model to device
    # --------------------------------------------------------

    model = model.to(DEVICE)

    # --------------------------------------------------------
    # Build optimizer parameter groups
    # --------------------------------------------------------
    #
    # Audio pretrained branch:
    #     LR = 1e-5
    #
    # Text pretrained branch:
    #     LR = 1e-5
    #
    # Newly initialized fusion layers:
    #     LR = 1e-4
    #
    # The old unimodal classifiers are deliberately excluded.
    # The fusion model has its own classifier.
    # --------------------------------------------------------

    audio_parameters = []
    text_parameters = []
    fusion_parameters = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        # Audio backbone.
        if (
            name.startswith("audio_model.")
            and not name.startswith(
                "audio_model.classifier."
            )
        ):
            audio_parameters.append(parameter)

        # Text backbone.
        elif (
            name.startswith("text_model.")
            and not name.startswith(
                "text_model.classifier."
            )
        ):
            text_parameters.append(parameter)

        # All remaining trainable parameters are newly
        # initialized fusion/head parameters.
        else:
            fusion_parameters.append(parameter)

    if not audio_parameters:
        raise RuntimeError(
            "No audio branch parameters were found."
        )

    if not text_parameters:
        raise RuntimeError(
            "No text branch parameters were found."
        )

    if not fusion_parameters:
        raise RuntimeError(
            "No fusion/head parameters were found."
        )

    audio_parameter_count = sum(
        parameter.numel()
        for parameter in audio_parameters
    )

    text_parameter_count = sum(
        parameter.numel()
        for parameter in text_parameters
    )

    fusion_parameter_count = sum(
        parameter.numel()
        for parameter in fusion_parameters
    )

    print(
        "\nOptimizer parameter groups:"
    )

    print(
        f"  Audio branch : "
        f"{audio_parameter_count:,} "
        f"parameters @ LR {AUDIO_LR}"
    )

    print(
        f"  Text branch  : "
        f"{text_parameter_count:,} "
        f"parameters @ LR {TEXT_LR}"
    )

    print(
        f"  Fusion/head  : "
        f"{fusion_parameter_count:,} "
        f"parameters @ LR {FUSION_LR}"
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        [
            {
                "params": audio_parameters,
                "lr": AUDIO_LR,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": text_parameters,
                "lr": TEXT_LR,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": fusion_parameters,
                "lr": FUSION_LR,
                "weight_decay": WEIGHT_DECAY,
            },
        ]
    )

    # --------------------------------------------------------
    # Weighted CrossEntropyLoss
    # --------------------------------------------------------

    criterion = build_weighted_cross_entropy(
        DEVICE
    )

    print(
        "\nWeighted CrossEntropyLoss:"
    )

    print(
        f"  Angry = {CLASS_WEIGHTS[0].item():.6f}"
    )
    print(
        f"  Happy = {CLASS_WEIGHTS[1].item():.6f}"
    )
    print(
        f"  Sad   = {CLASS_WEIGHTS[2].item():.6f}"
    )

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    early_stopping = EarlyStopping(
        patience=PATIENCE
    )

    # --------------------------------------------------------
    # Training log
    # --------------------------------------------------------

    training_log_path = Path(
        TRAINING_LOG
    )

    if training_log_path.exists():
        training_log_path.unlink()

    # --------------------------------------------------------
    # Best validation score
    # --------------------------------------------------------

    best_validation_weighted_f1 = float(
        "-inf"
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING FUSION TRAINING")
    print("=" * 70)

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        print(
            f"\nEpoch {epoch}/{MAX_EPOCHS}"
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=DEVICE,
            forward_fn=fusion_forward,
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_metrics = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            device=DEVICE,
            forward_fn=fusion_forward,
            criterion=criterion,
        )

        current_val_f1 = (
            val_metrics["weighted_f1"]
        )

        # ----------------------------------------------------
        # Early stopping update
        # ----------------------------------------------------

        improved = early_stopping.step(
            current_val_f1
        )

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if improved:

            best_validation_weighted_f1 = (
                current_val_f1
            )

            save_best_checkpoint(
                path=FUSION_CHECKPOINT,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_validation_weighted_f1=(
                    best_validation_weighted_f1
                ),
            )

        # ----------------------------------------------------
        # Training log
        # ----------------------------------------------------

        log_row = {
            "epoch": epoch,

            "train_loss":
                train_metrics["loss"],

            "train_ua":
                train_metrics["ua"],

            "train_wa":
                train_metrics["wa"],

            "train_weighted_f1":
                train_metrics["weighted_f1"],

            "val_loss":
                val_metrics["loss"],

            "val_ua":
                val_metrics["ua"],

            "val_wa":
                val_metrics["wa"],

            "val_weighted_f1":
                val_metrics["weighted_f1"],

            "is_best":
                improved,
        }

        append_training_log(
            TRAINING_LOG,
            log_row,
        )

        # ----------------------------------------------------
        # Display metrics
        # ----------------------------------------------------

        print(
            "Train | "
            f"Loss {train_metrics['loss']:.4f} | "
            f"UA {train_metrics['ua']:.4f} | "
            f"WA {train_metrics['wa']:.4f} | "
            f"WF1 {train_metrics['weighted_f1']:.4f}"
        )

        print(
            "Val   | "
            f"Loss {val_metrics['loss']:.4f} | "
            f"UA {val_metrics['ua']:.4f} | "
            f"WA {val_metrics['wa']:.4f} | "
            f"WF1 {val_metrics['weighted_f1']:.4f}"
        )

        if improved:

            print(
                "  -> NEW BEST validation "
                f"Weighted F1: "
                f"{best_validation_weighted_f1:.6f}"
            )

        else:

            print(
                "  -> No validation improvement"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if early_stopping.should_stop:

            print(
                "\nEarly stopping triggered."
            )

            print(
                f"Patience reached after "
                f"{epoch} epochs."
            )

            break

    # --------------------------------------------------------
    # Training complete
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FUSION TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Best validation Weighted F1 : "
        f"{best_validation_weighted_f1:.6f}"
    )

    print(
        f"Best checkpoint              : "
        f"{FUSION_CHECKPOINT}"
    )

    print(
        f"Training log                : "
        f"{TRAINING_LOG}"
    )

    print(
        "\nTest Session 2 was NOT evaluated "
        "during training."
    )

    print(
        "Test evaluation will be performed "
        "separately using the best fusion checkpoint."
    )


if __name__ == "__main__":
    main()