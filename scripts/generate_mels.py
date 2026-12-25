from pathlib import Path

import librosa
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

MANIFEST_PATH = Path("data/iemocap_manifest.csv")
AUDIO_DIR = Path("data/wavs")
OUTPUT_DIR = Path("data/mels")

SAMPLE_RATE = 16_000

N_MELS = 40
N_FFT = 512

# Reference specification
WINDOW_MS = 25
HOP_MS = 10

FMIN = 100
FMAX = 1000


# Convert milliseconds to samples
WIN_LENGTH = int(SAMPLE_RATE * WINDOW_MS / 1000)
HOP_LENGTH = int(SAMPLE_RATE * HOP_MS / 1000)


# ============================================================
# SETUP
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)

print("=" * 60)
print("IEMOCAP MEL SPECTROGRAM GENERATION")
print("=" * 60)

print(f"Manifest samples : {len(df)}")
print(f"Sample rate      : {SAMPLE_RATE} Hz")
print(f"Mel bands        : {N_MELS}")
print(f"FFT size         : {N_FFT}")
print(f"Window length    : {WINDOW_MS} ms ({WIN_LENGTH} samples)")
print(f"Frame shift      : {HOP_MS} ms ({HOP_LENGTH} samples)")
print(f"Frequency range  : {FMIN}–{FMAX} Hz")
print(f"Output directory : {OUTPUT_DIR.resolve()}")
print()


# ============================================================
# GENERATE MEL SPECTROGRAMS
# ============================================================

successful = 0
failed = 0

for index, row in df.iterrows():

    utterance_id = row["utterance_id"]

    audio_path = AUDIO_DIR / f"{utterance_id}.wav"
    output_path = OUTPUT_DIR / f"{utterance_id}.npy"

    try:

        # ----------------------------------------------------
        # Load extracted utterance
        # ----------------------------------------------------

        audio, sr = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            mono=True,
        )

        # ----------------------------------------------------
        # Generate Mel spectrogram
        # ----------------------------------------------------

        mel_spectrogram = librosa.feature.melspectrogram(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window="hamming",
            n_mels=N_MELS,
            fmin=FMIN,
            fmax=FMAX,
            power=2.0,
        )

        # ----------------------------------------------------
        # Convert power spectrogram to decibel scale
        # ----------------------------------------------------

        mel_db = librosa.power_to_db(
            mel_spectrogram,
            ref=np.max,
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        np.save(output_path, mel_db)

        successful += 1

    except Exception as e:

        failed += 1

        print(
            f"[FAILED] {utterance_id} | "
            f"{type(e).__name__}: {e}"
        )


# ============================================================
# FINAL REPORT
# ============================================================

saved_files = list(OUTPUT_DIR.glob("*.npy"))

print()
print("=" * 60)
print("MEL SPECTROGRAM GENERATION COMPLETE")
print("=" * 60)

print(f"Manifest samples : {len(df)}")
print(f"Successfully saved: {successful}")
print(f"Failed            : {failed}")
print(f"Files found       : {len(saved_files)}")

if successful == len(df) and failed == 0:
    print("\nPASS: All Mel spectrograms generated successfully!")
else:
    print("\nWARNING: Some Mel spectrograms were not generated.")

print("=" * 60)