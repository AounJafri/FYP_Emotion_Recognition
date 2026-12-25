
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

from models.audio_text_fusion import AudioTextFusion
from scripts.build_dataloaders import test_loader


# ================================================================
# CHECKPOINT 8.4 — AUDIO + TEXT FUSION TEST EVALUATION
# ================================================================

CHECKPOINT_PATH = Path(
    "checkpoints/audio_text_fusion_best.pt"
)

OUTPUT_DIR = Path(
    "results/audio_text_fusion"
)

# Locked training-only normalization statistics.
AUDIO_MEAN = -38.622135
AUDIO_STD = 13.212595

CLASS_NAMES = ["Angry", "Happy", "Sad"]
NUM_CLASSES = 3

# Same inverse-frequency weights used during training.
CLASS_WEIGHTS = torch.tensor(
    [1.806931, 0.547226, 1.615044],
    dtype=torch.float32,
)

EXPECTED_TEST_SAMPLES = 323


def main():
    print("=" * 72)
    print("CHECKPOINT 8.4 — AUDIO + TEXT FUSION TEST EVALUATION")
    print("=" * 72)

    # ------------------------------------------------------------
    # 1. Device and reproducibility
    # ------------------------------------------------------------

    device = torch.device("cpu")

    print(f"\nDevice: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")

    # ------------------------------------------------------------
    # 2. Verify required files and locked test split
    # ------------------------------------------------------------

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Best fusion checkpoint not found: {CHECKPOINT_PATH}"
        )

    if len(test_loader.dataset) != EXPECTED_TEST_SAMPLES:
        raise ValueError(
            "Unexpected test dataset size. "
            f"Expected {EXPECTED_TEST_SAMPLES}, "
            f"found {len(test_loader.dataset)}."
        )

    if test_loader.drop_last:
        raise ValueError(
            "The test DataLoader must not drop the final batch."
        )

    print("\nTest dataset verification: PASS")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Batch size: {test_loader.batch_size}")
    print("Test loader shuffle: False (locked configuration)")

    print("\nAudio normalization:")
    print(f"Mean: {AUDIO_MEAN}")
    print(f"Std : {AUDIO_STD}")

    # ------------------------------------------------------------
    # 3. Create the exact fusion architecture and load best weights
    # ------------------------------------------------------------

    print("\nCreating AudioTextFusion model...")

    model = AudioTextFusion()

    print("Loading best fusion checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    required_keys = {
        "model_state_dict",
        "epoch",
        "best_validation_weighted_f1",
    }

    missing_keys = required_keys.difference(checkpoint.keys())

    if missing_keys:
        raise KeyError(
            f"Checkpoint is missing required keys: {sorted(missing_keys)}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    checkpoint_epoch = int(checkpoint["epoch"])
    best_validation_wf1 = float(
        checkpoint["best_validation_weighted_f1"]
    )

    print("\nCheckpoint loaded successfully.")
    print(f"Selected epoch: {checkpoint_epoch}")
    print(
        "Best validation Weighted F1: "
        f"{best_validation_wf1:.6f}"
    )

    # ------------------------------------------------------------
    # 4. Define the same weighted loss used in training
    # ------------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=CLASS_WEIGHTS.to(device)
    )

    # ------------------------------------------------------------
    # 5. Evaluate the test set exactly once
    # ------------------------------------------------------------

    all_targets = []
    all_predictions = []
    all_utterance_ids = []
    all_audio_weights = []
    all_text_weights = []

    total_loss = 0.0
    total_samples = 0

    print("\nEvaluating untouched Session 2 test set...")

    with torch.inference_mode():

        for batch_index, batch in enumerate(test_loader, start=1):

            audio = batch["audio"].to(
                device=device,
                dtype=torch.float32,
            )

            input_ids = batch["input_ids"].to(
                device=device,
                dtype=torch.long,
            )

            attention_mask = batch["attention_mask"].to(
                device=device,
                dtype=torch.long,
            )

            targets = batch["label"].to(
                device=device,
                dtype=torch.long,
            )

            utterance_ids = list(batch["utterance_id"])

            # Apply the same training-derived normalization.
            audio = (audio - AUDIO_MEAN) / AUDIO_STD

            if not torch.isfinite(audio).all():
                raise ValueError(
                    f"NaN or Inf found in normalized audio "
                    f"at batch {batch_index}."
                )

            # Follow the actual fusion model's forward architecture:
            # modality features -> attention -> learned alpha weights
            # -> weighted fused representation -> 3-class classifier.
            fused_features, alpha = model.forward_features(
                audio,
                input_ids,
                attention_mask,
            )

            logits = model.classifier(fused_features)

            if logits.shape != (targets.shape[0], NUM_CLASSES):
                raise ValueError(
                    f"Unexpected logits shape: {tuple(logits.shape)}"
                )

            if not torch.isfinite(logits).all():
                raise ValueError(
                    f"NaN or Inf found in logits at batch {batch_index}."
                )

            if alpha.shape != (targets.shape[0], 2):
                raise ValueError(
                    f"Unexpected modality weights shape: "
                    f"{tuple(alpha.shape)}"
                )

            loss = criterion(logits, targets)

            predictions = torch.argmax(logits, dim=1)

            batch_size = targets.size(0)

            # Match the project's sample-weighted batch-loss averaging.
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_utterance_ids.extend(utterance_ids)

            # Column 0 = audio; column 1 = text.
            all_audio_weights.extend(alpha[:, 0].cpu().tolist())
            all_text_weights.extend(alpha[:, 1].cpu().tolist())

            if batch_index == 1 or batch_index % 5 == 0:
                print(
                    f"Processed {total_samples}/"
                    f"{len(test_loader.dataset)} test samples."
                )

    # ------------------------------------------------------------
    # 6. Validate complete evaluation
    # ------------------------------------------------------------

    if total_samples != EXPECTED_TEST_SAMPLES:
        raise ValueError(
            f"Evaluated {total_samples} samples, "
            f"expected {EXPECTED_TEST_SAMPLES}."
        )

    if not (
        len(all_targets)
        == len(all_predictions)
        == len(all_utterance_ids)
        == len(all_audio_weights)
        == len(all_text_weights)
        == EXPECTED_TEST_SAMPLES
    ):
        raise ValueError(
            "Mismatch between test targets, predictions, "
            "utterance IDs, or modality weights."
        )

    if len(set(all_utterance_ids)) != EXPECTED_TEST_SAMPLES:
        raise ValueError(
            "Duplicate or missing utterance IDs detected in test output."
        )

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_predictions, dtype=np.int64)

    # ------------------------------------------------------------
    # 7. Calculate the same core metrics used for baselines
    # ------------------------------------------------------------

    test_loss = total_loss / total_samples

    test_wa = accuracy_score(y_true, y_pred)

    # UA = Unweighted Accuracy = macro-average recall.
    test_ua = recall_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    test_weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="weighted",
        zero_division=0,
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2],
    )

    # ------------------------------------------------------------
    # 8. Print final test results
    # ------------------------------------------------------------

    print("\n" + "=" * 72)
    print("FINAL AUDIO + TEXT FUSION TEST RESULTS")
    print("=" * 72)

    print(f"Checkpoint epoch : {checkpoint_epoch}")
    print(f"Test samples     : {total_samples}")
    print(f"Test loss        : {test_loss:.4f}")
    print(f"UA               : {test_ua:.4f} ({test_ua * 100:.2f}%)")
    print(f"WA / Accuracy    : {test_wa:.4f} ({test_wa * 100:.2f}%)")
    print(
        f"Weighted F1      : {test_weighted_f1:.4f} "
        f"({test_weighted_f1 * 100:.2f}%)"
    )

    print("\nPer-class classification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion matrix")
    print("Rows = actual class; columns = predicted class")
    print("Class order: Angry, Happy, Sad")
    print(matrix)

    # ------------------------------------------------------------
    # 9. Save evaluation artifacts
    # ------------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(
        [
            {
                "model": "AudioTextFusion",
                "checkpoint_epoch": checkpoint_epoch,
                "best_validation_weighted_f1": best_validation_wf1,
                "test_samples": total_samples,
                "test_loss": test_loss,
                "ua": test_ua,
                "wa": test_wa,
                "weighted_f1": test_weighted_f1,
            }
        ]
    )

    metrics_path = OUTPUT_DIR / "test_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    report_df = pd.DataFrame(report_dict).transpose()
    report_path = OUTPUT_DIR / "classification_report.csv"
    report_df.to_csv(report_path, index=True, index_label="class")

    confusion_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{name}" for name in CLASS_NAMES],
        columns=[f"Predicted_{name}" for name in CLASS_NAMES],
    )

    confusion_path = OUTPUT_DIR / "confusion_matrix.csv"
    confusion_df.to_csv(confusion_path, index=True, index_label="actual_class")

    predictions_df = pd.DataFrame(
        {
            "utterance_id": all_utterance_ids,
            "true_label": [CLASS_NAMES[i] for i in y_true],
            "predicted_label": [CLASS_NAMES[i] for i in y_pred],
            "correct": (y_true == y_pred),
            "audio_alpha": all_audio_weights,
            "text_alpha": all_text_weights,
        }
    )

    predictions_path = OUTPUT_DIR / "test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    print("\nSaved evaluation files:")
    print(f"  {metrics_path}")
    print(f"  {report_path}")
    print(f"  {confusion_path}")
    print(f"  {predictions_path}")

    print("\n" + "=" * 72)
    print("CHECKPOINT 8.4 — TEST EVALUATION COMPLETED")
    print("=" * 72)
    print("The best saved fusion checkpoint was evaluated.")
    print("No training or parameter updates were performed.")
    print("Session 2 test data was used only for evaluation.")


if __name__ == "__main__":
    main()