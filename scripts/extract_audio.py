from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

# ============================================================
# PATHS
# ============================================================
MANIFEST_PATH = Path("data/iemocap_manifest.csv")
OUTPUT_DIR = Path("data/wavs")
TARGET_SAMPLE_RATE = 16_000

# ============================================================
# LOAD MANIFEST
# ============================================================
df = pd.read_csv(MANIFEST_PATH)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# AUDIO EXTRACTION
# ============================================================
print("=" * 60)
print("IEMOCAP AUDIO UTTERANCE EXTRACTION (DIRECT SF LOADER)")
print("=" * 60)
print(f"Manifest rows : {len(df)}")
print(f"Output folder : {OUTPUT_DIR.resolve()}")
print(f"Target rate   : {TARGET_SAMPLE_RATE} Hz")
print()

current_audio_path = None
current_waveform = None
current_sample_rate = None
resampler = None
successful = 0
skipped = 0
failed = 0

for index, row in df.iterrows():
  utterance_id = row["utterance_id"]
  audio_path = Path(row["audio_source_path"])

  start_time = float(row["start_time"])
  end_time = float(row["end_time"])

  output_path = OUTPUT_DIR / f"{utterance_id}.wav"

  try:
    if current_audio_path != audio_path:
      # Use soundfile directly to bypass PyTorch TorchCodec requirement
      data, sample_rate = sf.read(audio_path, dtype="float32")

      # Convert numpy array to torch tensor [channels, samples]
      if data.ndim == 1:
        waveform = torch.from_numpy(data).unsqueeze(0)
      else:
        waveform = torch.from_numpy(data.T)

      current_audio_path = audio_path
      current_waveform = waveform
      current_sample_rate = sample_rate

      if sample_rate != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE,
        )
      else:
        resampler = None

    waveform = current_waveform
    sample_rate = current_sample_rate

    start_sample = int(round(start_time * sample_rate))
    end_sample = int(round(end_time * sample_rate))

    if start_sample < 0 or end_sample > waveform.shape[1]:
      raise ValueError(
          f"Timestamp outside audio bounds: {start_time:.4f}-{end_time:.4f}s"
      )

    if start_sample >= end_sample:
      raise ValueError(f"Invalid segment: {start_time:.4f}-{end_time:.4f}s")

    utterance = waveform[:, start_sample:end_sample]

    # Convert multi-channel to mono
    if utterance.shape[0] > 1:
      utterance = utterance.mean(dim=0, keepdim=True)

    # Resample to 16 kHz
    if resampler is not None:
      utterance = resampler(utterance)

    # Save cleanly as 16kHz WAV using soundfile
    sf.write(
        output_path,
        utterance.squeeze(0).numpy(),
        TARGET_SAMPLE_RATE,
        subtype="PCM_16",
    )

    successful += 1

  except Exception as e:
    failed += 1
    print(f"[FAILED] {utterance_id} | {type(e).__name__}: {e}")

print()
print("=" * 60)
print("EXTRACTION COMPLETE")
print("=" * 60)
print(f"Manifest samples : {len(df)}")
print(f"Successfully saved: {successful}")
print(f"Skipped           : {skipped}")
print(f"Failed            : {failed}")
print(f"Output directory  : {OUTPUT_DIR.resolve()}")
print()

saved_files = list(OUTPUT_DIR.glob("*.wav"))
print(f"Audio files found : {len(saved_files)}")

if successful == len(df) and failed == 0:
  print("\nPASS: All manifest utterances were extracted successfully!")
else:
  print("\nWARNING: Some utterances were not extracted.")
print("=" * 60)