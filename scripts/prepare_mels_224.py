from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# ============================================================
# CONFIGURATION
# ============================================================

MANIFEST_PATH = Path("data/iemocap_manifest.csv")
INPUT_DIR = Path("data/mels")
OUTPUT_DIR = Path("data/mels_224")

TARGET_SIZE = 224
TARGET_CHANNELS = 3


# ============================================================
# SETUP
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)

print("=" * 65)
print("MEL SPECTROGRAM INSPECTION + 224x224 PREPARATION")
print("=" * 65)

print(f"Manifest samples : {len(df)}")
print(f"Input directory   : {INPUT_DIR.resolve()}")
print(f"Output directory  : {OUTPUT_DIR.resolve()}")
print()


# ============================================================
# STORAGE FOR INSPECTION STATISTICS
# ============================================================

original_shapes = []
original_time_lengths = []

successful = 0
failed = 0


# ============================================================
# PROCESS EACH SPECTROGRAM
# ============================================================

for index, row in df.iterrows():

    utterance_id = row["utterance_id"]

    input_path = INPUT_DIR / f"{utterance_id}.npy"
    output_path = OUTPUT_DIR / f"{utterance_id}.npy"

    try:

        # ----------------------------------------------------
        # Load Mel spectrogram
        # ----------------------------------------------------

        mel = np.load(input_path)

        # Expected original structure:
        # (40, time_frames)

        if mel.ndim != 2:
            raise ValueError(
                f"Expected 2D Mel spectrogram, got shape {mel.shape}"
            )

        original_shapes.append(mel.shape)
        original_time_lengths.append(mel.shape[1])

        # ----------------------------------------------------
        # Convert NumPy → PyTorch tensor
        # ----------------------------------------------------

        tensor = torch.from_numpy(
            mel.astype(np.float32)
        )

        # ----------------------------------------------------
        # Add batch and channel dimensions
        #
        # (40, T)
        #      ↓
        # (1, 1, 40, T)
        # ----------------------------------------------------

        tensor = tensor.unsqueeze(0).unsqueeze(0)

        # ----------------------------------------------------
        # Resize:
        #
        # (1, 1, 40, T)
        #       ↓
        # (1, 1, 224, 224)
        # ----------------------------------------------------

        tensor = F.interpolate(
            tensor,
            size=(TARGET_SIZE, TARGET_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        # ----------------------------------------------------
        # Remove batch dimension
        #
        # (1, 1, 224, 224)
        #       ↓
        # (1, 224, 224)
        # ----------------------------------------------------

        tensor = tensor.squeeze(0)

        # ----------------------------------------------------
        # Convert single-channel spectrogram to 3 channels
        #
        # (1, 224, 224)
        #       ↓
        # (3, 224, 224)
        # ----------------------------------------------------

        tensor = tensor.repeat(TARGET_CHANNELS, 1, 1)

        # ----------------------------------------------------
        # Save as NumPy array
        # ----------------------------------------------------

        prepared = tensor.numpy().astype(np.float32)

        np.save(output_path, prepared)

        successful += 1

    except Exception as e:

        failed += 1

        print(
            f"[FAILED] {utterance_id} | "
            f"{type(e).__name__}: {e}"
        )


# ============================================================
# INSPECT ORIGINAL DIMENSIONS
# ============================================================

print()
print("=" * 65)
print("ORIGINAL MEL DIMENSION INSPECTION")
print("=" * 65)

if original_shapes:

    shape_counts = pd.Series(
        [str(shape) for shape in original_shapes]
    ).value_counts()

    print("\nMost common original shapes:")

    print(shape_counts.head(15).to_string())

    print("\nFrequency dimension:")

    frequency_dimensions = sorted(
        set(shape[0] for shape in original_shapes)
    )

    print(frequency_dimensions)

    print("\nTime dimension statistics:")

    print(
        f"Minimum frames : {min(original_time_lengths)}"
    )

    print(
        f"Maximum frames : {max(original_time_lengths)}"
    )

    print(
        f"Mean frames    : {np.mean(original_time_lengths):.2f}"
    )

    print(
        f"Median frames  : {np.median(original_time_lengths):.2f}"
    )


# ============================================================
# VERIFY OUTPUT
# ============================================================

print()
print("=" * 65)
print("OUTPUT VERIFICATION")
print("=" * 65)

output_files = list(OUTPUT_DIR.glob("*.npy"))

print(f"Manifest samples : {len(df)}")
print(f"Successfully saved: {successful}")
print(f"Failed            : {failed}")
print(f"Output files      : {len(output_files)}")


# ------------------------------------------------------------
# Inspect a few generated tensors
# ------------------------------------------------------------

print("\nChecking generated tensor shapes:")

verification_failed = False

for output_path in output_files[:10]:

    tensor = np.load(output_path)

    print(
        f"{output_path.name}: "
        f"shape={tensor.shape}, "
        f"dtype={tensor.dtype}"
    )

    if tensor.shape != (3, 224, 224):
        verification_failed = True


# ============================================================
# FINAL CHECK
# ============================================================

print()
print("=" * 65)

if (
    successful == len(df)
    and failed == 0
    and len(output_files) == len(df)
    and not verification_failed
):
    print(
        "PASS: All Mel spectrograms were successfully "
        "converted to (3, 224, 224) tensors!"
    )
else:
    print(
        "WARNING: Output verification requires attention."
    )

print("=" * 65)