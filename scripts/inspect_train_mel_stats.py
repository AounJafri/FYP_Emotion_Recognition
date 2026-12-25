from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(r"C:\Users\jafri\FYP_Emotion_Recognition")

MANIFEST_PATH = PROJECT_ROOT / "data" / "iemocap_manifest.csv"
MEL_DIR = PROJECT_ROOT / "data" / "mels_224"

# ============================================================
# Load manifest
# ============================================================

df = pd.read_csv(MANIFEST_PATH)

train_df = df[df["split"] == "train"].copy()

print("=" * 60)
print("STEP 7.1.1 — TRAINING MEL STATISTICS")
print("=" * 60)

print(f"Total manifest samples : {len(df)}")
print(f"Training samples       : {len(train_df)}")

if len(train_df) != 1095:
    raise ValueError(
        f"Expected 1095 training samples, found {len(train_df)}."
    )

# ============================================================
# Collect statistics
# ============================================================

all_values = []

missing_files = []
invalid_files = []

for utterance_id in train_df["utterance_id"]:

    mel_path = MEL_DIR / f"{utterance_id}.npy"

    if not mel_path.exists():
        missing_files.append(str(utterance_id))
        continue

    mel = np.load(mel_path)

    # Expected shape
    if mel.shape != (3, 224, 224):
        invalid_files.append(
            (str(utterance_id), mel.shape, str(mel.dtype))
        )
        continue

    # Expected dtype
    if mel.dtype != np.float32:
        invalid_files.append(
            (str(utterance_id), mel.shape, str(mel.dtype))
        )
        continue

    # The three channels are copies of the same Mel spectrogram.
    # Use only channel 0 so duplicated channels don't artificially
    # increase the number of observations.
    all_values.append(mel[0].reshape(-1))

# ============================================================
# Validation
# ============================================================

if missing_files:
    raise FileNotFoundError(
        f"Missing {len(missing_files)} Mel files. "
        f"First few: {missing_files[:5]}"
    )

if invalid_files:
    raise ValueError(
        f"Found {len(invalid_files)} invalid Mel files. "
        f"First few: {invalid_files[:5]}"
    )

values = np.concatenate(all_values)

# ============================================================
# Statistics
# ============================================================

mean = np.mean(values)
std = np.std(values)

minimum = np.min(values)
maximum = np.max(values)

percentiles = np.percentile(
    values,
    [1, 5, 25, 50, 75, 95, 99]
)

print("\nMel tensor verification:")
print(f"Files checked         : {len(all_values)}")
print(f"Values per sample     : {224 * 224:,}")
print(f"Total values analyzed : {len(values):,}")

print("\nTraining-set statistics:")
print(f"Mean                  : {mean:.6f}")
print(f"Std                   : {std:.6f}")
print(f"Minimum               : {minimum:.6f}")
print(f"P1                    : {percentiles[0]:.6f}")
print(f"P5                    : {percentiles[1]:.6f}")
print(f"P25                   : {percentiles[2]:.6f}")
print(f"Median (P50)          : {percentiles[3]:.6f}")
print(f"P75                   : {percentiles[4]:.6f}")
print(f"P95                   : {percentiles[5]:.6f}")
print(f"P99                   : {percentiles[6]:.6f}")
print(f"Maximum               : {maximum:.6f}")

# ============================================================
# Verify duplicated channels
# ============================================================

channel_match = True

for utterance_id in train_df["utterance_id"].head(10):

    mel_path = MEL_DIR / f"{utterance_id}.npy"
    mel = np.load(mel_path)

    if not (
        np.array_equal(mel[0], mel[1])
        and np.array_equal(mel[0], mel[2])
    ):
        channel_match = False
        break

print("\nFirst 10 samples channel duplication check:", channel_match)

# ============================================================
# Save statistics
# ============================================================

stats = pd.DataFrame({
    "statistic": [
        "training_samples",
        "values_per_sample",
        "total_values",
        "mean",
        "std",
        "minimum",
        "p1",
        "p5",
        "p25",
        "median",
        "p75",
        "p95",
        "p99",
        "maximum",
    ],
    "value": [
        len(all_values),
        224 * 224,
        len(values),
        mean,
        std,
        minimum,
        percentiles[0],
        percentiles[1],
        percentiles[2],
        percentiles[3],
        percentiles[4],
        percentiles[5],
        percentiles[6],
        maximum,
    ],
})

output_path = PROJECT_ROOT / "data" / "audio_normalization_stats_train.csv"

stats.to_csv(output_path, index=False)

print(f"\nStatistics saved to:")
print(output_path)

print("\nPASS: STEP 7.1.1 COMPLETE")