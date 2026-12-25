from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = PROJECT_ROOT / "data" / "iemocap_manifest.csv"


# ============================================================
# CONFIGURATION
# ============================================================

CLASS_NAMES = ["Angry", "Happy", "Sad"]

NUM_CLASSES = len(CLASS_NAMES)

LABEL_TO_INDEX = {
    "Angry": 0,
    "Happy": 1,
    "Sad": 2,
}


# ============================================================
# HEADER
# ============================================================

print("=" * 65)
print("CHECKPOINT 6.2 — WEIGHTED CROSS-ENTROPY LOSS")
print("=" * 65)


# ============================================================
# LOAD MANIFEST
# ============================================================

print("\nLoading manifest...")

df = pd.read_csv(MANIFEST_PATH)

print(f"Total manifest samples : {len(df)}")


# ============================================================
# VERIFY SPLITS
# ============================================================

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

print("\nSplit counts:")
print(f"Train       : {len(train_df)}")
print(f"Validation  : {len(val_df)}")
print(f"Test        : {len(test_df)}")


assert len(train_df) == 1095, "Unexpected training sample count."
assert len(val_df) == 351, "Unexpected validation sample count."
assert len(test_df) == 323, "Unexpected test sample count."


# ============================================================
# CALCULATE CLASS COUNTS
# ============================================================

print("\nTraining class counts:")

train_counts = []

for class_name in CLASS_NAMES:

    count = int((train_df["label"] == class_name).sum())

    train_counts.append(count)

    print(f"{class_name:<8}: {count}")


# ============================================================
# VERIFY TOTAL
# ============================================================

assert sum(train_counts) == len(train_df), \
    "Training class counts do not sum to training set size."


# ============================================================
# CALCULATE INVERSE-FREQUENCY WEIGHTS
# ============================================================

N = len(train_df)
C = NUM_CLASSES

class_weights = [
    N / (C * count)
    for count in train_counts
]

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)


# ============================================================
# DISPLAY WEIGHTS
# ============================================================

print("\nInverse-frequency class weights:")

for class_name, weight in zip(CLASS_NAMES, class_weights):

    print(f"{class_name:<8}: {weight.item():.6f}")


# ============================================================
# VERIFY WEIGHT ORDER
# ============================================================

print("\nVerifying label-to-weight mapping...")

for class_name, index in LABEL_TO_INDEX.items():

    expected_index = CLASS_NAMES.index(class_name)

    assert index == expected_index, (
        f"Incorrect label index for {class_name}."
    )

print("Label-to-index mapping verified.")


# ============================================================
# CREATE WEIGHTED CROSS-ENTROPY LOSS
# ============================================================

print("\nCreating Weighted Cross-Entropy Loss...")

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

print("Loss function created successfully.")


# ============================================================
# VERIFY LOSS FUNCTION
# ============================================================

print("\nTesting loss function with dummy predictions...")

# Three samples, three classes
dummy_logits = torch.tensor([
    [2.0, 0.5, 0.1],
    [0.2, 2.0, 0.5],
    [0.3, 0.7, 2.0],
], dtype=torch.float32)

dummy_labels = torch.tensor(
    [0, 1, 2],
    dtype=torch.long
)

loss = criterion(
    dummy_logits,
    dummy_labels
)

print(f"Dummy loss: {loss.item():.6f}")

assert torch.isfinite(loss), \
    "Loss calculation produced an invalid value."


# ============================================================
# FINAL VERIFICATION
# ============================================================

print("\n" + "=" * 65)
print("CHECKPOINT 6.2 VERIFICATION")
print("=" * 65)

print("Training samples used for weighting :", N)
print("Number of classes                  :", C)

print("\nFinal class weights:")

for class_name, weight in zip(CLASS_NAMES, class_weights):

    print(f"  {class_name:<7}: {weight.item():.6f}")

print("\nWeighted Cross-Entropy Loss : ENABLED")
print("Validation/test samples used for weights : NO")
print("WeightedRandomSampler       : NOT USED")

print("\nPASS: Checkpoint 6.2 class weighting verified.")
print("=" * 65)