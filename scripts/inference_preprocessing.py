"""
Single-input preprocessing for the Gradio inference app.

This module mirrors the preprocessing used to prepare the training data:
- Audio: mono, 16 kHz
- Mel spectrogram: 40 bands, FFT 512, 25 ms Hamming window,
  10 ms hop, 100–1000 Hz, power=2, dB conversion with ref=np.max
- Resize to 224x224 with bilinear interpolation; repeat to 3 channels
- Apply the training-set audio mean/std
- Text: lowercase + whitespace normalization; RoBERTa-base, max length 128

Run from the project root. This file does not load models or run predictions.
"""

import re
from pathlib import Path
from typing import Union

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


# Keep these values identical to the training pipeline.
SAMPLE_RATE = 16_000
N_MELS = 40
N_FFT = 512
WIN_LENGTH = 400       # 25 ms at 16 kHz
HOP_LENGTH = 160       # 10 ms at 16 kHz
FMIN = 100
FMAX = 1000
TARGET_SIZE = 224
TARGET_CHANNELS = 3

AUDIO_MEAN = -38.622135
AUDIO_STD = 13.212595

TOKENIZER_NAME = "roberta-base"
MAX_TEXT_LENGTH = 128


def clean_text(text: str) -> str:
    """Apply the same minimal text normalization used for training."""
    if not isinstance(text, str):
        raise TypeError("Transcript must be text.")
    text = re.sub(r"\s+", " ", text).strip().lower()
    if not text:
        raise ValueError("Transcript is empty. Please enter or transcribe some text.")
    return text


def load_tokenizer():
    """Load the RoBERTa tokenizer once at app startup and reuse it."""
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def prepare_audio_tensor(audio_path: Union[str, Path]) -> torch.Tensor:
    """
    Convert one audio file into a normalized model input.

    Returns:
        Float32 tensor with shape (1, 3, 224, 224), ready for AudioTextFusion.
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file was not found: {audio_path}")

    # Match the dataset Mel-generation script.
    audio, _ = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True,
    )
    if audio.size == 0:
        raise ValueError("The audio file contains no readable audio samples.")

    mel = librosa.feature.melspectrogram(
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
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.ndim != 2 or mel_db.shape[0] != N_MELS:
        raise ValueError(f"Unexpected Mel spectrogram shape: {mel_db.shape}")
    if not np.isfinite(mel_db).all():
        raise ValueError("The generated Mel spectrogram contains NaN or infinite values.")

    # Match prepare_mels_224.py: (40, T) -> (1, 224, 224) -> (3, 224, 224).
    tensor = torch.from_numpy(mel_db.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    tensor = F.interpolate(
        tensor,
        size=(TARGET_SIZE, TARGET_SIZE),
        mode="bilinear",
        align_corners=False,
    )
    tensor = tensor.squeeze(0).repeat(TARGET_CHANNELS, 1, 1)

    # Apply the same training-only global normalization statistics.
    tensor = (tensor - AUDIO_MEAN) / AUDIO_STD
    tensor = tensor.unsqueeze(0).contiguous()  # add batch dimension

    if tensor.shape != (1, 3, TARGET_SIZE, TARGET_SIZE):
        raise RuntimeError(f"Unexpected prepared audio shape: {tuple(tensor.shape)}")
    if tensor.dtype != torch.float32:
        raise RuntimeError(f"Expected float32 audio input, got {tensor.dtype}")
    if not torch.isfinite(tensor).all().item():
        raise ValueError("The normalized audio tensor contains NaN or infinite values.")

    return tensor


def prepare_text_inputs(text: str, tokenizer) -> dict:
    """
    Tokenize one transcript using the same settings as training.

    Returns:
        Dict containing input_ids and attention_mask, each shaped (1, 128).
    """
    text = clean_text(text)
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=MAX_TEXT_LENGTH,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    if input_ids.shape != (1, MAX_TEXT_LENGTH):
        raise RuntimeError(f"Unexpected input_ids shape: {tuple(input_ids.shape)}")
    if attention_mask.shape != (1, MAX_TEXT_LENGTH):
        raise RuntimeError(
            f"Unexpected attention_mask shape: {tuple(attention_mask.shape)}"
        )

    return {
        "input_ids": input_ids.to(dtype=torch.long),
        "attention_mask": attention_mask.to(dtype=torch.long),
    }
