from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = PROJECT_ROOT / "data" / "iemocap_manifest.csv"
AUDIO_DIR = PROJECT_ROOT / "data" / "mels_224"
TEXT_TOKENS_PATH = PROJECT_ROOT / "data" / "text_tokens.pt"


# ============================================================
# EXPECTED CONFIGURATION
# ============================================================

EXPECTED_TOTAL = 1769

EXPECTED_SPLITS = {
    "train": 1095,
    "validation": 351,
    "test": 323,
}

EXPECTED_AUDIO_SHAPE = (3, 224, 224)
EXPECTED_TEXT_LENGTH = 128

CLASS_NAMES = ["Angry", "Happy", "Sad"]

LABEL_TO_INDEX = {
    "Angry": 0,
    "Happy": 1,
    "Sad": 2,
}

BATCH_SIZE = 16


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CHECKPOINT 6.4 — FINAL CHECKPOINT 6 VALIDATION")
print("=" * 70)


# ============================================================
# LOAD MANIFEST
# ============================================================

print("\nLoading manifest...")

df = pd.read_csv(MANIFEST_PATH)

assert len(df) == EXPECTED_TOTAL

print(f"Manifest samples : {len(df)}")


# ============================================================
# LOAD TEXT TOKENS
# ============================================================

print("\nLoading text token artifact...")

text_data = torch.load(
    TEXT_TOKENS_PATH,
    map_location="cpu",
    weights_only=False,
)

input_ids = text_data["input_ids"]
attention_mask = text_data["attention_mask"]

text_utterance_ids = list(
    text_data["metadata"]["utterance_id"]
)

print(f"input_ids shape     : {tuple(input_ids.shape)}")
print(f"attention_mask shape: {tuple(attention_mask.shape)}")


# ============================================================
# BUILD TEXT INDEX
# ============================================================

text_index = {
    utterance_id: index
    for index, utterance_id
    in enumerate(text_utterance_ids)
}

assert len(text_index) == EXPECTED_TOTAL


# ============================================================
# DATASET
# ============================================================

class IEMOCAPMultimodalDataset(Dataset):

    def __init__(self, dataframe):

        self.df = dataframe.reset_index(drop=True)

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        utterance_id = row["utterance_id"]

        # ----------------------------
        # Audio
        # ----------------------------

        audio_path = AUDIO_DIR / f"{utterance_id}.npy"

        audio = np.load(audio_path)

        assert audio.shape == EXPECTED_AUDIO_SHAPE
        assert audio.dtype == np.float32

        audio = torch.from_numpy(audio)

        # ----------------------------
        # Text
        # ----------------------------

        token_index = text_index[utterance_id]

        sample_input_ids = input_ids[token_index]
        sample_attention_mask = attention_mask[token_index]

        assert sample_input_ids.shape == (
            EXPECTED_TEXT_LENGTH,
        )

        assert sample_attention_mask.shape == (
            EXPECTED_TEXT_LENGTH,
        )

        # ----------------------------
        # Label
        # ----------------------------

        label = int(row["label_idx"])

        assert label in {0, 1, 2}

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return {
            "utterance_id": utterance_id,
            "audio": audio,
            "input_ids": sample_input_ids,
            "attention_mask": sample_attention_mask,
            "label": label,
        }


# ============================================================
# CREATE DATASETS
# ============================================================

print("\nCreating datasets...")

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

train_dataset = IEMOCAPMultimodalDataset(train_df)
val_dataset = IEMOCAPMultimodalDataset(val_df)
test_dataset = IEMOCAPMultimodalDataset(test_df)

assert len(train_dataset) == EXPECTED_SPLITS["train"]
assert len(val_dataset) == EXPECTED_SPLITS["validation"]
assert len(test_dataset) == EXPECTED_SPLITS["test"]

print(f"Train Dataset      : {len(train_dataset)}")
print(f"Validation Dataset : {len(val_dataset)}")
print(f"Test Dataset       : {len(test_dataset)}")


# ============================================================
# CREATE DATALOADERS
# ============================================================

print("\nCreating DataLoaders...")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# ============================================================
# VERIFY MULTIPLE TRAINING BATCHES
# ============================================================

print("\nVerifying multiple training batches...")
train_batch_count = 0
train_batch = None  # Explicitly initialize variable for Pylance

for batch in train_loader:
    assert batch["audio"].shape[1:] == EXPECTED_AUDIO_SHAPE
    assert batch["input_ids"].shape[1:] == (EXPECTED_TEXT_LENGTH,)
    assert batch["attention_mask"].shape[1:] == (EXPECTED_TEXT_LENGTH,)
    assert batch["label"].dtype == torch.long
    assert torch.all((batch["label"] >= 0) & (batch["label"] < 3))

    train_batch = batch  # Store the current batch
    train_batch_count += 1

    if train_batch_count == 3:
        break

print(f"Verified {train_batch_count} training batches : PASS")


# ============================================================
# VERIFY VALIDATION BATCH
# ============================================================

print("\nVerifying validation batch...")

val_batch = next(iter(val_loader))

assert val_batch["audio"].shape[1:] == EXPECTED_AUDIO_SHAPE
assert val_batch["input_ids"].shape[1:] == (
    EXPECTED_TEXT_LENGTH,
)
assert val_batch["attention_mask"].shape[1:] == (
    EXPECTED_TEXT_LENGTH,
)
assert val_batch["label"].dtype == torch.long

print("Validation batch : PASS")


# ============================================================
# VERIFY TEST BATCH
# ============================================================

print("\nVerifying test batch...")

test_batch = next(iter(test_loader))

assert test_batch["audio"].shape[1:] == EXPECTED_AUDIO_SHAPE
assert test_batch["input_ids"].shape[1:] == (
    EXPECTED_TEXT_LENGTH,
)
assert test_batch["attention_mask"].shape[1:] == (
    EXPECTED_TEXT_LENGTH,
)
assert test_batch["label"].dtype == torch.long

print("Test batch : PASS")


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

print("\nCalculating training-only class weights...")

train_counts = []

for class_name in CLASS_NAMES:

    count = int(
        (train_df["label"] == class_name).sum()
    )

    train_counts.append(count)

N = len(train_df)
C = len(CLASS_NAMES)

class_weights = torch.tensor(
    [
        N / (C * count)
        for count in train_counts
    ],
    dtype=torch.float32,
)

print("Class weights:")

for class_name, weight in zip(
    CLASS_NAMES,
    class_weights
):

    print(
        f"{class_name:<8}: "
        f"{weight.item():.6f}"
    )


# ============================================================
# CREATE LOSS
# ============================================================

print("\nCreating weighted Cross-Entropy Loss...")

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

print("Weighted Cross-Entropy : PASS")


# ============================================================
# TEST LOSS WITH REAL BATCH LABELS
# ============================================================

print("\nTesting weighted loss with real training labels...")

real_labels = train_batch["label"]

# Simulate model output.
# This is NOT model training.
dummy_logits = torch.randn(
    real_labels.shape[0],
    len(CLASS_NAMES),
    dtype=torch.float32,
)

real_batch_loss = criterion(
    dummy_logits,
    real_labels
)

assert torch.isfinite(real_batch_loss)

print(
    f"Real batch loss test : "
    f"{real_batch_loss.item():.6f}"
)

print("Loss calculation : PASS")


# ============================================================
# VERIFY ALL TRAINING SAMPLES CAN BE ITERATED
# ============================================================

print("\nVerifying complete training-set iteration...")

samples_seen = 0

for batch in train_loader:

    samples_seen += batch["label"].shape[0]

assert samples_seen == EXPECTED_SPLITS["train"]

print(
    f"Training samples iterated : "
    f"{samples_seen} / {EXPECTED_SPLITS['train']}"
)

print("Complete training iteration : PASS")


# ============================================================
# VERIFY ALL VALIDATION SAMPLES CAN BE ITERATED
# ============================================================

print("\nVerifying complete validation-set iteration...")

samples_seen = 0

for batch in val_loader:

    samples_seen += batch["label"].shape[0]

assert samples_seen == EXPECTED_SPLITS["validation"]

print(
    f"Validation samples iterated : "
    f"{samples_seen} / {EXPECTED_SPLITS['validation']}"
)

print("Complete validation iteration : PASS")


# ============================================================
# VERIFY ALL TEST SAMPLES CAN BE ITERATED
# ============================================================

print("\nVerifying complete test-set iteration...")

samples_seen = 0

for batch in test_loader:

    samples_seen += batch["label"].shape[0]

assert samples_seen == EXPECTED_SPLITS["test"]

print(
    f"Test samples iterated : "
    f"{samples_seen} / {EXPECTED_SPLITS['test']}"
)

print("Complete test iteration : PASS")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CHECKPOINT 6.4 FINAL VALIDATION")
print("=" * 70)

print("Manifest / Dataset       : PASS")
print("Train DataLoader         : PASS")
print("Validation DataLoader    : PASS")
print("Test DataLoader          : PASS")
print("Multiple batch checks    : PASS")
print("Audio tensor integrity   : PASS")
print("Text tensor integrity    : PASS")
print("Label integrity          : PASS")
print("Training-only weighting  : PASS")
print("Weighted CE loss         : PASS")
print("Full train iteration     : PASS")
print("Full validation iteration: PASS")
print("Full test iteration      : PASS")

print("\n" + "=" * 70)
print("PASS: CHECKPOINT 6 COMPLETE")
print("=" * 70)

print("\nReady for the model implementation stage.")