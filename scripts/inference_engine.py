"""
Inference engine for the Audio + Text Emotion Recognition System.

Location:
    scripts/inference_engine.py

Expected checkpoint:
    checkpoints/audio_text_fusion_best.pt

Responsibilities:
    1. Load the trained fusion model once.
    2. Load the RoBERTa tokenizer once.
    3. Load local Whisper base once.
    4. Transcribe uploaded or recorded audio.
    5. Predict Angry, Happy, or Sad from audio and transcript.
    6. Return confidence and learned modality weights.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

# ---------------------------------------------------------
# Whisper / FFmpeg Configuration
# ---------------------------------------------------------

try:
    import imageio_ffmpeg
    import whisper
    import whisper.audio

except ImportError as exc:
    raise ImportError(
        "Required packages are missing. Run this in your "
        "activated project virtual environment:\n"
        "python -m pip install openai-whisper imageio-ffmpeg"
    ) from exc


# Get the actual bundled FFmpeg executable.
FFMPEG_PATH = Path(imageio_ffmpeg.get_ffmpeg_exe())

if not FFMPEG_PATH.is_file():
    raise FileNotFoundError(
        f"Bundled FFmpeg executable was not found: {FFMPEG_PATH}"
    )


# Whisper's load_audio() calls subprocess.run() with the literal
# executable name "ffmpeg". Redirect that command to the executable
# supplied by imageio-ffmpeg instead.
_original_whisper_run = whisper.audio.run


def _run_with_bundled_ffmpeg(cmd, *args, **kwargs):
    """Run Whisper's FFmpeg command using the bundled executable."""

    if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "ffmpeg":
        cmd = [str(FFMPEG_PATH), *cmd[1:]]

    return _original_whisper_run(cmd, *args, **kwargs)


whisper.audio.run = _run_with_bundled_ffmpeg


# ---------------------------------------------------------
# Project Imports
# ---------------------------------------------------------

from models.audio_text_fusion import AudioTextFusion

from scripts.inference_preprocessing import (
    load_tokenizer,
    prepare_audio_tensor,
    prepare_text_inputs,
    clean_text,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "audio_text_fusion_best.pt"
)

CLASS_NAMES = ["Angry", "Happy", "Sad"]


# ---------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------

class EmotionInferenceEngine:
    """
    Loads the trained models once and reuses them for predictions.

    CPU inference is used for the current project environment.
    """

    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        whisper_model_name="base",
    ):
        self.device = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path)

        # Verify the checkpoint exists.
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                "Fusion checkpoint not found:\n"
                f"{self.checkpoint_path}"
            )

        print("Loading trained fusion model...")

        # Create the project's defined architecture.
        self.fusion_model = AudioTextFusion()

        # Load the trained fusion checkpoint.
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        if not isinstance(checkpoint, dict):
            raise TypeError(
                "The fusion checkpoint must contain a dictionary."
            )

        if "model_state_dict" not in checkpoint:
            raise KeyError(
                "The checkpoint does not contain 'model_state_dict'. "
                "Verify that the correct fusion checkpoint is being used."
            )

        # Strict loading prevents silent parameter mismatches.
        self.fusion_model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.fusion_model.to(self.device)
        self.fusion_model.eval()

        print("Fusion model loaded successfully.")

        # Load the tokenizer once.
        print("Loading RoBERTa tokenizer...")
        self.tokenizer = load_tokenizer()
        print("Tokenizer loaded successfully.")

        # Load the local Whisper model once.
        print("Loading Whisper model...")
        self.whisper_model = whisper.load_model(
            whisper_model_name,
            device="cpu",
        )
        print("Whisper loaded successfully.")

        self.checkpoint_epoch = checkpoint.get("epoch")

        print(f"Device: {self.device}")
        print(f"Checkpoint epoch: {self.checkpoint_epoch}")
        print(f"FFmpeg executable: {FFMPEG_PATH}")

    # -----------------------------------------------------
    # Audio Transcription
    # -----------------------------------------------------

    def transcribe(self, audio_path):
        """
        Transcribe an audio file using local Whisper.

        Returns:
            A non-empty transcript string.
        """

        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        try:
            result = self.whisper_model.transcribe(
                str(audio_path),
                language="en",
                task="transcribe",
                fp16=False,
                verbose=False,
            )

        except Exception as exc:
            raise RuntimeError(
                f"Audio transcription failed: {exc}"
            ) from exc

        transcript = result.get("text", "").strip()

        if not transcript:
            raise ValueError(
                "Whisper returned an empty transcript. "
                "Try a clearer recording or enter the transcript manually."
            )

        return transcript

    # -----------------------------------------------------
    # Emotion Prediction
    # -----------------------------------------------------

    @torch.inference_mode()
    def predict(self, audio_path, transcript):
        """
        Predict emotion using audio and the supplied transcript.

        Args:
            audio_path: Path to the audio file.
            transcript: Transcript, including any user edits.

        Returns:
            Dictionary containing:
                emotion
                confidence
                probabilities
                modality_weights
                transcript_used
        """

        # Validate and normalize the transcript.
        cleaned_transcript = clean_text(transcript)

        if not cleaned_transcript:
            raise ValueError(
                "Transcript is empty. Provide a transcript before "
                "running emotion prediction."
            )

        # Prepare audio using the project's preprocessing pipeline.
        audio_tensor = prepare_audio_tensor(audio_path)
        audio_tensor = audio_tensor.to(self.device)

        # Prepare the transcript for RoBERTa.
        text_inputs = prepare_text_inputs(
            cleaned_transcript,
            self.tokenizer,
        )

        input_ids = text_inputs["input_ids"].to(self.device)
        attention_mask = text_inputs["attention_mask"].to(self.device)

        # Extract fused features and learned modality weights.
        # Expected:
        #   fused_features: (batch, 256)
        #   modality_weights: (batch, 2), ordered [audio, text]
        fused_features, modality_weights = (
            self.fusion_model.forward_features(
                audio_tensor,
                input_ids,
                attention_mask,
            )
        )

        # Convert fused features into three emotion logits.
        logits = self.fusion_model.classifier(fused_features)

        # Convert logits to probabilities.
        probabilities = F.softmax(logits, dim=1)[0]

        predicted_index = int(torch.argmax(probabilities).item())

        probability_values = probabilities.cpu().tolist()
        weight_values = modality_weights[0].cpu().tolist()

        # Return results for the Gradio interface.
        return {
            "emotion": CLASS_NAMES[predicted_index],
            "confidence": float(probability_values[predicted_index]),
            "probabilities": {
                class_name: float(probability)
                for class_name, probability in zip(
                    CLASS_NAMES,
                    probability_values,
                )
            },
            # These are learned fusion weights, not causal explanations.
            "modality_weights": {
                "audio": float(weight_values[0]),
                "text": float(weight_values[1]),
            },
            "transcript_used": cleaned_transcript,
        }
