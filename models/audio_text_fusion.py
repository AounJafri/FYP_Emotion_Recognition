import torch
import torch.nn as nn

from models.audio_alexnet import AudioAlexNet
from models.roberta_bilstm import RobertaBiLSTM


# ============================================================
# Configuration
# ============================================================

NUM_CLASSES = 3

AUDIO_FEATURE_DIM = 4096
TEXT_FEATURE_DIM = 256

EMBED_DIM = 256
NUM_HEADS = 4


# ============================================================
# Audio + Text Cross-Modal Attention Fusion Model
# ============================================================

class AudioTextFusion(nn.Module):
    """
    Audio + Text multimodal emotion recognition model.

    Audio branch:
        Mel Spectrogram
            -> AudioAlexNet
            -> 4096-D feature
            -> Linear 4096 -> 256
            -> Audio token

    Text branch:
        Input IDs + Attention Mask
            -> RoBERTa
            -> BiLSTM
            -> 256-D feature
            -> Linear 256 -> 256
            -> Text token

    Fusion:
        [Audio token, Text token]
            -> Multi-Head Self-Attention
            -> Attended audio/text tokens
            -> Learned modality scores
            -> Softmax alpha weights
            -> Weighted fusion
            -> 256-D fused representation
            -> Linear 256 -> 3
            -> Angry / Happy / Sad

    The model contains two modality tokens only.
    Multi-head self-attention allows the two modalities to
    interact before learned modality weighting is applied.
    """

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # Pretrained unimodal branches
        # ----------------------------------------------------

        self.audio_model = AudioAlexNet()
        self.text_model = RobertaBiLSTM()

        # ----------------------------------------------------
        # Project both modalities into the common 256-D space
        # ----------------------------------------------------

        self.audio_projection = nn.Linear(
            AUDIO_FEATURE_DIM,
            EMBED_DIM
        )

        self.text_projection = nn.Linear(
            TEXT_FEATURE_DIM,
            EMBED_DIM
        )

        # ----------------------------------------------------
        # Multi-head attention over the two modality tokens
        # ----------------------------------------------------

        self.attention = nn.MultiheadAttention(
            embed_dim=EMBED_DIM,
            num_heads=NUM_HEADS,
            batch_first=True
        )

        # ----------------------------------------------------
        # Learned modality scoring
        #
        # Each attended modality token receives one scalar
        # score. Softmax converts the two scores into:
        #
        # alpha_audio + alpha_text = 1
        # ----------------------------------------------------

        self.modality_scorer = nn.Linear(
            EMBED_DIM,
            1
        )

        # ----------------------------------------------------
        # Final 3-class classifier
        # ----------------------------------------------------

        self.classifier = nn.Linear(
            EMBED_DIM,
            NUM_CLASSES
        )

    # ========================================================
    # Load pretrained unimodal checkpoints
    # ========================================================

    def load_unimodal_checkpoints(
        self,
        audio_checkpoint_path,
        text_checkpoint_path
    ):
        """
        Load the best trained unimodal checkpoints.

        Only the pretrained feature-extraction portions are
        loaded.

        The original AudioAlexNet and RoBERTa+BiLSTM
        classification layers are deliberately NOT loaded
        because the fusion model has its own final classifier.

        Audio:
            checkpoints/audio_alexnet_best.pt
            Best validation Weighted F1: 0.754406
            Epoch: 11

        Text:
            checkpoints/roberta_bilstm_best.pt
            Best validation Weighted F1: 0.816340
            Epoch: 8
        """

        # ----------------------------------------------------
        # Load checkpoint files
        # ----------------------------------------------------

        audio_checkpoint = torch.load(
            audio_checkpoint_path,
            map_location="cpu"
        )

        text_checkpoint = torch.load(
            text_checkpoint_path,
            map_location="cpu"
        )

        # ----------------------------------------------------
        # Extract model state dictionaries
        # ----------------------------------------------------

        if "model_state_dict" not in audio_checkpoint:
            raise KeyError(
                "Audio checkpoint does not contain "
                "'model_state_dict'."
            )

        if "model_state_dict" not in text_checkpoint:
            raise KeyError(
                "Text checkpoint does not contain "
                "'model_state_dict'."
            )

        audio_state = audio_checkpoint["model_state_dict"]
        text_state = text_checkpoint["model_state_dict"]

        # ----------------------------------------------------
        # Remove original unimodal classifier parameters.
        #
        # AudioAlexNet baseline:
        #     classifier.weight
        #     classifier.bias
        #
        # RoBERTa + BiLSTM baseline:
        #     classifier.weight
        #     classifier.bias
        #
        # These must NOT become the fusion classifier.
        # ----------------------------------------------------

        audio_backbone_state = {
            key: value
            for key, value in audio_state.items()
            if not key.startswith("classifier.")
        }

        text_backbone_state = {
            key: value
            for key, value in text_state.items()
            if not key.startswith("classifier.")
        }

        # ----------------------------------------------------
        # Add the nested modality prefixes used by this model.
        #
        # Standalone AudioAlexNet keys:
        #     alexnet.features.0.weight
        #
        # Fusion model keys:
        #     audio_model.alexnet.features.0.weight
        #
        # Standalone RobertaBiLSTM keys:
        #     roberta.embeddings.word_embeddings.weight
        #
        # Fusion model keys:
        #     text_model.roberta.embeddings.word_embeddings.weight
        # ----------------------------------------------------

        audio_backbone_state = {
            f"audio_model.{key}": value
            for key, value in audio_backbone_state.items()
        }

        text_backbone_state = {
            f"text_model.{key}": value
            for key, value in text_backbone_state.items()
        }

        # ----------------------------------------------------
        # Load the pretrained weights into the fusion model.
        # ----------------------------------------------------

        current_state = self.state_dict()

        # Check that every checkpoint tensor being loaded exists
        # in the fusion model and has the same shape.
        for key, value in audio_backbone_state.items():

            if key not in current_state:
                raise KeyError(
                    f"Audio checkpoint parameter does not exist "
                    f"in fusion model: {key}"
                )

            if current_state[key].shape != value.shape:
                raise RuntimeError(
                    f"Audio parameter shape mismatch for {key}: "
                    f"fusion={tuple(current_state[key].shape)}, "
                    f"checkpoint={tuple(value.shape)}"
                )

        for key, value in text_backbone_state.items():

            if key not in current_state:
                raise KeyError(
                    f"Text checkpoint parameter does not exist "
                    f"in fusion model: {key}"
                )

            if current_state[key].shape != value.shape:
                raise RuntimeError(
                    f"Text parameter shape mismatch for {key}: "
                    f"fusion={tuple(current_state[key].shape)}, "
                    f"checkpoint={tuple(value.shape)}"
                )

        # Load each branch separately.
        audio_result = self.load_state_dict(
            audio_backbone_state,
            strict=False
        )

        text_result = self.load_state_dict(
            text_backbone_state,
            strict=False
        )

        # No unexpected keys should have been introduced.
        if audio_result.unexpected_keys:
            raise RuntimeError(
                "Unexpected audio checkpoint keys: "
                f"{audio_result.unexpected_keys}"
            )

        if text_result.unexpected_keys:
            raise RuntimeError(
                "Unexpected text checkpoint keys: "
                f"{text_result.unexpected_keys}"
            )

        return {
            "audio_epoch": audio_checkpoint.get("epoch"),
            "audio_best_validation_weighted_f1": (
                audio_checkpoint.get(
                    "best_validation_weighted_f1"
                )
            ),
            "text_epoch": text_checkpoint.get("epoch"),
            "text_best_validation_weighted_f1": (
                text_checkpoint.get(
                    "best_validation_weighted_f1"
                )
            ),
        }

    # ========================================================
    # Feature extraction + fusion
    # ========================================================

    def forward_features(
        self,
        audio,
        input_ids,
        attention_mask
    ):
        """
        Produce the fused 256-D representation and modality
        attention weights.

        Returns:
            fused_features:
                (batch, 256)

            alpha:
                (batch, 2)

                alpha[:, 0] = audio contribution
                alpha[:, 1] = text contribution
        """

        # ----------------------------------------------------
        # Audio branch
        # ----------------------------------------------------

        audio_features = self.audio_model.forward_features(
            audio
        )

        # Expected:
        # (batch, 4096)

        audio_token = self.audio_projection(
            audio_features
        )

        # Expected:
        # (batch, 256)

        # ----------------------------------------------------
        # Text branch
        # ----------------------------------------------------

        text_features = self.text_model.forward_features(
            input_ids,
            attention_mask
        )

        # Expected:
        # (batch, 256)

        text_token = self.text_projection(
            text_features
        )

        # Expected:
        # (batch, 256)

        # ----------------------------------------------------
        # Create two modality tokens
        #
        # token 0 = audio
        # token 1 = text
        #
        # Shape:
        # (batch, 2, 256)
        # ----------------------------------------------------

        modality_tokens = torch.stack(
            [
                audio_token,
                text_token
            ],
            dim=1
        )

        # ----------------------------------------------------
        # Multi-head self-attention across the two modalities
        # ----------------------------------------------------

        attended_tokens, _ = self.attention(
            modality_tokens,
            modality_tokens,
            modality_tokens
        )

        # Expected:
        # (batch, 2, 256)

        # ----------------------------------------------------
        # Learn one score for each modality
        # ----------------------------------------------------

        modality_scores = self.modality_scorer(
            attended_tokens
        ).squeeze(-1)

        # Expected:
        # (batch, 2)

        # ----------------------------------------------------
        # Convert scores to normalized modality weights
        # ----------------------------------------------------

        alpha = torch.softmax(
            modality_scores,
            dim=1
        )

        # Expected:
        # (batch, 2)
        #
        # For every sample:
        # alpha_audio + alpha_text = 1

        # ----------------------------------------------------
        # Weighted modality fusion
        # ----------------------------------------------------

        fused_features = torch.sum(
            attended_tokens * alpha.unsqueeze(-1),
            dim=1
        )

        # Expected:
        # (batch, 256)

        return fused_features, alpha

    # ========================================================
    # Classification
    # ========================================================

    def forward(
        self,
        audio,
        input_ids,
        attention_mask
    ):
        """
        Return 3-class emotion logits.

        Output:
            (batch, 3)
        """

        fused_features, _ = self.forward_features(
            audio,
            input_ids,
            attention_mask
        )

        logits = self.classifier(
            fused_features
        )

        return logits



