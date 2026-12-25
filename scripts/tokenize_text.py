from pathlib import Path
import re

import pandas as pd
import torch
from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

MANIFEST_PATH = Path("data/iemocap_manifest.csv")
OUTPUT_PATH = Path("data/text_tokens.pt")

MODEL_NAME = "roberta-base"
MAX_LENGTH = 128


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    """
    Basic text normalization for RoBERTa.

    We intentionally avoid aggressive NLP preprocessing such as:
    - stopword removal
    - stemming
    - punctuation removal
    - filler-word removal
    """

    if not isinstance(text, str):
        return ""

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing whitespace
    text = text.strip()

    # Lowercase
    text = text.lower()

    return text


# ============================================================
# LOAD MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST_PATH)

print("=" * 65)
print("IEMOCAP TEXT PREPROCESSING + ROBERTA TOKENIZATION")
print("=" * 65)

print(f"Manifest samples : {len(df)}")
print(f"Tokenizer        : {MODEL_NAME}")
print(f"Maximum length   : {MAX_LENGTH}")
print()


# ============================================================
# VERIFY TEXT COLUMN
# ============================================================

if "text_transcript" not in df.columns:
    raise ValueError(
        "Manifest does not contain 'text_transcript' column."
    )

if "utterance_id" not in df.columns:
    raise ValueError(
        "Manifest does not contain 'utterance_id' column."
    )


# ============================================================
# CLEAN TEXT
# ============================================================

print("Cleaning transcripts...")

cleaned_texts = df["text_transcript"].apply(clean_text)

empty_text_count = (
    cleaned_texts.isna() |
    cleaned_texts.str.strip().eq("")
).sum()

print(f"Empty cleaned transcripts: {empty_text_count}")

if empty_text_count > 0:
    raise ValueError(
        "Some transcripts became empty after cleaning."
    )


# ============================================================
# LOAD ROBERTA TOKENIZER
# ============================================================

print()
print("Loading RoBERTa tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Tokenizer loaded successfully.")


# ============================================================
# TOKENIZE
# ============================================================

print()
print("Tokenizing transcripts...")

encoded = tokenizer(
    cleaned_texts.tolist(),
    padding="max_length",
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt",
)


# ============================================================
# EXTRACT TENSORS
# ============================================================

input_ids = encoded["input_ids"]
attention_mask = encoded["attention_mask"]


# ============================================================
# VERIFY TENSOR SHAPES
# ============================================================

print()
print("=" * 65)
print("TOKENIZATION VERIFICATION")
print("=" * 65)

print(f"input_ids shape     : {tuple(input_ids.shape)}")
print(f"attention_mask shape: {tuple(attention_mask.shape)}")
print(f"Expected shape      : ({len(df)}, {MAX_LENGTH})")


if input_ids.shape != (len(df), MAX_LENGTH):
    raise ValueError(
        f"Unexpected input_ids shape: {input_ids.shape}"
    )

if attention_mask.shape != (len(df), MAX_LENGTH):
    raise ValueError(
        f"Unexpected attention_mask shape: {attention_mask.shape}"
    )


# ============================================================
# VERIFY 1:1 UTTERANCE ALIGNMENT
# ============================================================

utterance_ids = df["utterance_id"].tolist()

if len(utterance_ids) != len(set(utterance_ids)):
    raise ValueError(
        "Duplicate utterance IDs detected."
    )


# ============================================================
# PREPARE METADATA
# ============================================================

metadata = {
    "utterance_id": utterance_ids,
    "cleaned_text": cleaned_texts.tolist(),
    "label": df["label"].tolist(),
    "label_idx": df["label_idx"].tolist(),
    "split": df["split"].tolist(),
}


# ============================================================
# SAVE
# ============================================================

token_data = {
    "model_name": MODEL_NAME,
    "max_length": MAX_LENGTH,
    "input_ids": input_ids,
    "attention_mask": attention_mask,
    "metadata": metadata,
}


torch.save(
    token_data,
    OUTPUT_PATH,
)


# ============================================================
# FINAL VERIFICATION
# ============================================================

print()
print("=" * 65)
print("SAVING + FINAL VERIFICATION")
print("=" * 65)

print(f"Saved to: {OUTPUT_PATH.resolve()}")

if not OUTPUT_PATH.exists():
    raise FileNotFoundError(
        "Token output file was not created."
    )


# Reload saved artifact to verify it is readable
saved_data = torch.load(
    OUTPUT_PATH,
    map_location="cpu",
)


loaded_input_ids = saved_data["input_ids"]
loaded_attention_mask = saved_data["attention_mask"]
loaded_metadata = saved_data["metadata"]


print(
    f"Reloaded input_ids shape     : "
    f"{tuple(loaded_input_ids.shape)}"
)

print(
    f"Reloaded attention_mask shape: "
    f"{tuple(loaded_attention_mask.shape)}"
)

print(
    f"Metadata utterance count     : "
    f"{len(loaded_metadata['utterance_id'])}"
)


# ------------------------------------------------------------
# Final 1:1 checks
# ------------------------------------------------------------

assert len(loaded_metadata["utterance_id"]) == len(df)

assert loaded_input_ids.shape == (
    len(df),
    MAX_LENGTH,
)

assert loaded_attention_mask.shape == (
    len(df),
    MAX_LENGTH,
)


print()
print("PASS: All text tokenization checks passed cleanly!")
print()
print("=" * 65)
print("CHECKPOINT 5 TEXT FEATURE ENGINEERING COMPLETE")
print("=" * 65)