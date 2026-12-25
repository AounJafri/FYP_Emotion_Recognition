from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ================================================================
# CONFIGURATION
# ================================================================

MANIFEST_PATH = Path("data/iemocap_manifest.csv")
MEL_DIR = Path("data/mels_224")
TEXT_TOKENS_PATH = Path("data/text_tokens.pt")

BATCH_SIZE = 16
NUM_CLASSES = 3

# Locked class mapping from the manifest
LABEL_MAP = {
    "Angry": 0,
    "Happy": 1,
    "Sad": 2,
}


# ================================================================
# DATASET
# ================================================================

class IEMOCAPMultimodalDataset(Dataset):
    """
    Unified Audio + Text Dataset.

    Text tokens are aligned using utterance_id,
    not filtered DataFrame position.
    """

    def __init__(self, manifest_df, text_data, mel_dir):
        self.df = manifest_df.reset_index(drop=True)
        self.text_data = text_data
        self.mel_dir = Path(mel_dir)

        # Full token-artifact utterance IDs
        text_ids = list(text_data["metadata"]["utterance_id"])

        # Create exact utterance_id -> token index mapping
        self.text_index = {
            utterance_id: i
            for i, utterance_id in enumerate(text_ids)
        }

        if len(self.text_index) != len(text_ids):
            raise ValueError(
                "Duplicate utterance IDs found in text token metadata."
            )

        # Verify every Dataset sample exists in token artifact
        for utterance_id in self.df["utterance_id"]:
            if utterance_id not in self.text_index:
                raise ValueError(
                    f"Missing text tokens for utterance: {utterance_id}"
                )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        utterance_id = row["utterance_id"]

        # --------------------------------------------------------
        # Audio
        # --------------------------------------------------------

        mel_path = self.mel_dir / f"{utterance_id}.npy"

        if not mel_path.exists():
            raise FileNotFoundError(
                f"Mel feature not found for {utterance_id}: {mel_path}"
            )

        audio = np.load(mel_path)

        if audio.shape != (3, 224, 224):
            raise ValueError(
                f"Unexpected audio shape for {utterance_id}: "
                f"{audio.shape}"
            )

        audio = torch.from_numpy(audio).float()

        # --------------------------------------------------------
        # Text
        # --------------------------------------------------------

        token_index = self.text_index[utterance_id]

        input_ids = self.text_data["input_ids"][token_index].long()
        attention_mask = (
            self.text_data["attention_mask"][token_index].long()
        )

        if input_ids.shape != (128,):
            raise ValueError(
                f"Unexpected input_ids shape for {utterance_id}: "
                f"{input_ids.shape}"
            )

        if attention_mask.shape != (128,):
            raise ValueError(
                f"Unexpected attention_mask shape for {utterance_id}: "
                f"{attention_mask.shape}"
            )

        # --------------------------------------------------------
        # Label
        # --------------------------------------------------------

        label_name = row["label"]

        if label_name not in LABEL_MAP:
            raise ValueError(
                f"Unknown label '{label_name}' for {utterance_id}"
            )

        label = torch.tensor(
            LABEL_MAP[label_name],
            dtype=torch.long
        )

        return {
            "utterance_id": utterance_id,
            "audio": audio,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": label,
        }


# ================================================================
# LOAD AND VERIFY MANIFEST
# ================================================================

print("=" * 65)
print("CHECKPOINT 6.1 — PYTORCH DATASET + CLASS WEIGHTS")
print("=" * 65)

print("\nLoading manifest...")

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

df = pd.read_csv(MANIFEST_PATH)

required_columns = [
    "utterance_id",
    "label",
    "label_idx",
    "split",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Manifest is missing required columns: {missing_columns}"
    )

print(f"Total manifest samples : {len(df)}")


# ================================================================
# VERIFY LOCKED SPLITS
# ================================================================

expected_split_counts = {
    "train": 1095,
    "validation": 351,
    "test": 323,
}

actual_split_counts = df["split"].value_counts().to_dict()

print("\nSplit verification:")

for split, expected_count in expected_split_counts.items():

    actual_count = actual_split_counts.get(split, 0)

    print(
        f"{split.capitalize():12s}: "
        f"{actual_count} / {expected_count}"
    )

    if actual_count != expected_count:
        raise ValueError(
            f"{split} split count mismatch."
        )


# ================================================================
# LOAD TEXT TOKEN ARTIFACT
# ================================================================

print("\nLoading text token artifact...")

if not TEXT_TOKENS_PATH.exists():
    raise FileNotFoundError(
        f"Text token artifact not found: {TEXT_TOKENS_PATH}"
    )

text_data = torch.load(
    TEXT_TOKENS_PATH,
    map_location="cpu"
)

print("Text token artifact loaded.")

input_ids = text_data["input_ids"]
attention_mask = text_data["attention_mask"]

print(f"input_ids shape     : {tuple(input_ids.shape)}")
print(f"attention_mask shape: {tuple(attention_mask.shape)}")


if input_ids.shape != (1769, 128):
    raise ValueError(
        f"Unexpected input_ids shape: {input_ids.shape}"
    )

if attention_mask.shape != (1769, 128):
    raise ValueError(
        f"Unexpected attention_mask shape: {attention_mask.shape}"
    )


# ================================================================
# CREATE DATASET OBJECTS
# ================================================================

print("\nCreating Dataset objects...")

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

train_dataset = IEMOCAPMultimodalDataset(
    train_df,
    text_data,
    MEL_DIR,
)

val_dataset = IEMOCAPMultimodalDataset(
    val_df,
    text_data,
    MEL_DIR,
)

test_dataset = IEMOCAPMultimodalDataset(
    test_df,
    text_data,
    MEL_DIR,
)

print(f"Train Dataset      : {len(train_dataset)}")
print(f"Validation Dataset : {len(val_dataset)}")
print(f"Test Dataset       : {len(test_dataset)}")


# ================================================================
# CLASS WEIGHTS
# ================================================================
#
# Approved strategy:
# Weighted Cross-Entropy Loss
#
# Formula:
#
#       weight_c = N / (C * n_c)
#
# calculated ONLY from the training split.
# ================================================================

print("\nCalculating class weights from TRAINING SET ONLY...")

train_counts = (
    train_df["label"]
    .value_counts()
    .reindex(["Angry", "Happy", "Sad"], fill_value=0)
)

print("\nTraining class counts:")

for label_name, count in train_counts.items():
    print(f"{label_name:8s}: {count}")

N = len(train_df)
C = NUM_CLASSES

class_weights = []

for label_name in ["Angry", "Happy", "Sad"]:

    count = int(train_counts[label_name])

    if count == 0:
        raise ValueError(
            f"Class '{label_name}' has zero training samples."
        )

    weight = N / (C * count)

    class_weights.append(weight)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)

print("\nInverse-frequency class weights:")

for label_name, weight in zip(
    ["Angry", "Happy", "Sad"],
    class_weights
):
    print(f"{label_name:8s}: {weight.item():.6f}")


# ================================================================
# CREATE DATALOADERS
# ================================================================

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

print(f"Batch size: {BATCH_SIZE}")
print("Training shuffle   : True")
print("Validation shuffle : False")
print("Test shuffle       : False")
print("Weighted sampler   : NOT USED")


# ================================================================
# BATCH VERIFICATION
# ================================================================

print("\nTesting one training batch...")

batch = next(iter(train_loader))

print("\nBatch shapes:")

print(
    f"audio           : {tuple(batch['audio'].shape)}"
)

print(
    f"input_ids       : {tuple(batch['input_ids'].shape)}"
)

print(
    f"attention_mask  : {tuple(batch['attention_mask'].shape)}"
)

print(
    f"labels          : {tuple(batch['label'].shape)}"
)


# Expected:
#
# audio          : [16, 3, 224, 224]
# input_ids      : [16, 128]
# attention_mask : [16, 128]
# labels         : [16]


expected_audio_shape = (
    min(BATCH_SIZE, len(train_dataset)),
    3,
    224,
    224,
)

expected_text_shape = (
    min(BATCH_SIZE, len(train_dataset)),
    128,
)

expected_label_shape = (
    min(BATCH_SIZE, len(train_dataset)),
)

if tuple(batch["audio"].shape) != expected_audio_shape:
    raise ValueError(
        f"Unexpected audio batch shape: "
        f"{tuple(batch['audio'].shape)}"
    )

if tuple(batch["input_ids"].shape) != expected_text_shape:
    raise ValueError(
        f"Unexpected input_ids batch shape: "
        f"{tuple(batch['input_ids'].shape)}"
    )

if tuple(batch["attention_mask"].shape) != expected_text_shape:
    raise ValueError(
        f"Unexpected attention_mask batch shape: "
        f"{tuple(batch['attention_mask'].shape)}"
    )

if tuple(batch["label"].shape) != expected_label_shape:
    raise ValueError(
        f"Unexpected label batch shape: "
        f"{tuple(batch['label'].shape)}"
    )


# ================================================================
# SAMPLE ALIGNMENT VERIFICATION
# ================================================================

print("\nVerifying sample alignment...")

for i in range(min(5, len(train_dataset))):

    sample = train_dataset[i]

    manifest_id = train_df.iloc[i]["utterance_id"]
    sample_id = sample["utterance_id"]

    if manifest_id != sample_id:
        raise ValueError(
            f"Alignment mismatch at index {i}: "
            f"{manifest_id} != {sample_id}"
        )

    if sample["audio"].shape != (3, 224, 224):
        raise ValueError(
            f"Audio alignment/shape error for {sample_id}"
        )

    if sample["input_ids"].shape != (128,):
        raise ValueError(
            f"Text alignment/shape error for {sample_id}"
        )

print("First 5 training samples verified.")


# ================================================================
# FINAL VERIFICATION
# ================================================================

print("\n" + "=" * 65)
print("CHECKPOINT 6.1 VERIFICATION")
print("=" * 65)

print("Dataset counts:")
print(f"  Train      : {len(train_dataset)}")
print(f"  Validation : {len(val_dataset)}")
print(f"  Test       : {len(test_dataset)}")

print("\nClass weights:")
print(
    f"  Angry : {class_weights[0].item():.6f}"
)
print(
    f"  Happy : {class_weights[1].item():.6f}"
)
print(
    f"  Sad   : {class_weights[2].item():.6f}"
)

print("\nDataLoader configuration:")
print(f"  Batch size        : {BATCH_SIZE}")
print("  Train shuffle     : True")
print("  Validation shuffle: False")
print("  Test shuffle      : False")
print("  Weighted sampler  : No")

print("\nPASS: Checkpoint 6.1 Dataset + DataLoader verification completed.")
print("=" * 65)