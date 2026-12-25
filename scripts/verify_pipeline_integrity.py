from pathlib import Path

import numpy as np
import pandas as pd
import torch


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
EXPECTED_TEXT_SHAPE = (128,)
EXPECTED_MASK_SHAPE = (128,)

VALID_LABEL_INDICES = {0, 1, 2}


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CHECKPOINT 6.3 — FULL DATA PIPELINE INTEGRITY VERIFICATION")
print("=" * 70)


# ============================================================
# LOAD MANIFEST
# ============================================================

print("\nLoading manifest...")

df = pd.read_csv(MANIFEST_PATH)

print(f"Manifest samples : {len(df)}")

assert len(df) == EXPECTED_TOTAL, (
    f"Expected {EXPECTED_TOTAL} manifest samples, "
    f"found {len(df)}."
)


# ============================================================
# VERIFY REQUIRED MANIFEST COLUMNS
# ============================================================

required_columns = {
    "utterance_id",
    "label",
    "label_idx",
    "split",
}

missing_columns = required_columns - set(df.columns)

assert not missing_columns, (
    f"Missing manifest columns: {missing_columns}"
)

print("Required manifest columns : PASS")


# ============================================================
# VERIFY DUPLICATE UTTERANCE IDS
# ============================================================

duplicate_ids = df["utterance_id"].duplicated().sum()

print(f"Duplicate utterance IDs : {duplicate_ids}")

assert duplicate_ids == 0, (
    "Duplicate utterance IDs found."
)


# ============================================================
# VERIFY SPLITS
# ============================================================

print("\nSplit verification:")

for split_name, expected_count in EXPECTED_SPLITS.items():

    actual_count = int(
        (df["split"] == split_name).sum()
    )

    print(
        f"{split_name.capitalize():<12}: "
        f"{actual_count} / {expected_count}"
    )

    assert actual_count == expected_count, (
        f"Unexpected count for {split_name}."
    )


# ============================================================
# VERIFY SPLIT OVERLAP
# ============================================================

train_ids = set(
    df.loc[df["split"] == "train", "utterance_id"]
)

val_ids = set(
    df.loc[df["split"] == "validation", "utterance_id"]
)

test_ids = set(
    df.loc[df["split"] == "test", "utterance_id"]
)


print("\nChecking split overlap...")

train_val_overlap = train_ids & val_ids
train_test_overlap = train_ids & test_ids
val_test_overlap = val_ids & test_ids

print(f"Train ∩ Validation : {len(train_val_overlap)}")
print(f"Train ∩ Test       : {len(train_test_overlap)}")
print(f"Validation ∩ Test  : {len(val_test_overlap)}")

assert len(train_val_overlap) == 0
assert len(train_test_overlap) == 0
assert len(val_test_overlap) == 0

print("Split overlap : PASS")


# ============================================================
# VERIFY LABELS
# ============================================================

print("\nChecking labels...")

invalid_labels = df[
    ~df["label_idx"].isin(VALID_LABEL_INDICES)
]

print(f"Invalid label indices : {len(invalid_labels)}")

assert len(invalid_labels) == 0


# Verify label ↔ label_idx mapping
expected_mapping = {
    "Angry": 0,
    "Happy": 1,
    "Sad": 2,
}

for label_name, expected_idx in expected_mapping.items():

    rows = df[df["label"] == label_name]

    assert len(rows) > 0, (
        f"No samples found for label {label_name}."
    )

    assert (
        rows["label_idx"] == expected_idx
    ).all(), (
        f"Incorrect label index for {label_name}."
    )

print("Label / label_idx mapping : PASS")


# ============================================================
# LOAD TEXT ARTIFACT
# ============================================================

print("\nLoading text token artifact...")

text_data = torch.load(
    TEXT_TOKENS_PATH,
    map_location="cpu",
    weights_only=False,
)

input_ids = text_data["input_ids"]
attention_mask = text_data["attention_mask"]

text_utterance_ids = text_data["metadata"]["utterance_id"]

print(f"Text input_ids      : {tuple(input_ids.shape)}")
print(f"Text attention_mask : {tuple(attention_mask.shape)}")
print(
    f"Text utterance IDs  : {len(text_utterance_ids)}"
)


# ============================================================
# VERIFY TEXT ARTIFACT SIZE
# ============================================================

assert input_ids.shape == (
    EXPECTED_TOTAL,
    128,
)

assert attention_mask.shape == (
    EXPECTED_TOTAL,
    128,
)

assert len(text_utterance_ids) == EXPECTED_TOTAL


# ============================================================
# VERIFY TEXT UTTERANCE ALIGNMENT
# ============================================================

print("\nChecking manifest ↔ text utterance alignment...")

manifest_ids = df["utterance_id"].tolist()
text_ids = list(text_utterance_ids)

assert manifest_ids == text_ids, (
    "Manifest and text token utterance order do not match."
)

print("Manifest ↔ text alignment : PASS")


# ============================================================
# VERIFY AUDIO FILE COUNT
# ============================================================

print("\nChecking audio feature files...")

audio_files = list(AUDIO_DIR.glob("*.npy"))

print(f"Audio .npy files : {len(audio_files)}")

assert len(audio_files) == EXPECTED_TOTAL, (
    f"Expected {EXPECTED_TOTAL} audio files, "
    f"found {len(audio_files)}."
)


# ============================================================
# VERIFY AUDIO FILE NAMES
# ============================================================

audio_ids = {
    file.stem
    for file in audio_files
}

manifest_id_set = set(manifest_ids)

missing_audio = manifest_id_set - audio_ids
extra_audio = audio_ids - manifest_id_set

print(f"Missing audio files : {len(missing_audio)}")
print(f"Extra audio files   : {len(extra_audio)}")

assert len(missing_audio) == 0
assert len(extra_audio) == 0

print("Audio file ↔ manifest alignment : PASS")


# ============================================================
# VERIFY AUDIO SHAPES / DTYPES
# ============================================================

print("\nChecking audio tensor shapes and dtypes...")

audio_shape_failures = []
audio_dtype_failures = []

for file in audio_files:

    array = np.load(file)

    if array.shape != EXPECTED_AUDIO_SHAPE:
        audio_shape_failures.append(
            (file.name, array.shape)
        )

    if array.dtype != np.float32:
        audio_dtype_failures.append(
            (file.name, str(array.dtype))
        )


print(
    f"Audio shape failures : "
    f"{len(audio_shape_failures)}"
)

print(
    f"Audio dtype failures : "
    f"{len(audio_dtype_failures)}"
)

assert len(audio_shape_failures) == 0
assert len(audio_dtype_failures) == 0

print("Audio shape / dtype : PASS")


# ============================================================
# VERIFY TEXT DTYPE / SHAPES
# ============================================================

print("\nChecking text tensor shapes and dtypes...")

assert tuple(input_ids.shape[1:]) == EXPECTED_TEXT_SHAPE
assert tuple(attention_mask.shape[1:]) == EXPECTED_MASK_SHAPE

assert input_ids.dtype == torch.long
assert attention_mask.dtype == torch.long

print("Input IDs shape/dtype      : PASS")
print("Attention mask shape/dtype : PASS")


# ============================================================
# VERIFY LABEL COUNT
# ============================================================

print("\nFinal label distribution:")

for label_name, label_idx in expected_mapping.items():

    count = int(
        (df["label_idx"] == label_idx).sum()
    )

    print(
        f"{label_name:<8}: "
        f"{count}"
    )

assert (
    df["label_idx"].value_counts().sort_index().to_dict()
    == {
        0: 329,
        1: 1052,
        2: 388,
    }
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 70)
print("CHECKPOINT 6.3 VERIFICATION")
print("=" * 70)

print("Manifest                 : PASS")
print("Split counts             : PASS")
print("Duplicate IDs            : PASS")
print("Split overlap            : PASS")
print("Label mapping            : PASS")
print("Text artifact            : PASS")
print("Manifest ↔ text          : PASS")
print("Audio file count         : PASS")
print("Manifest ↔ audio         : PASS")
print("Audio shape/dtype        : PASS")
print("Text shape/dtype         : PASS")
print("Final label distribution : PASS")

print("\nPASS: Checkpoint 6.3 full pipeline integrity verified.")
print("=" * 70)