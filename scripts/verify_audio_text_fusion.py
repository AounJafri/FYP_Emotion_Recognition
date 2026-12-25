import random
from pathlib import Path

import numpy as np
import torch

from models.audio_text_fusion import (
    AudioTextFusion,
    EMBED_DIM,
    NUM_HEADS,
    NUM_CLASSES,
)


# ============================================================
# Configuration
# ============================================================

AUDIO_CHECKPOINT = Path(
    "checkpoints/audio_alexnet_best.pt"
)

TEXT_CHECKPOINT = Path(
    "checkpoints/roberta_bilstm_best.pt"
)

MEL_DIR = Path("data/mels_224")
TEXT_TOKENS_PATH = Path("data/text_tokens.pt")
MANIFEST_PATH = Path("data/iemocap_manifest.csv")

BATCH_SIZE = 2
SEED = 42

EXPECTED_AUDIO_FEATURE_DIM = 4096
EXPECTED_TEXT_FEATURE_DIM = 256
EXPECTED_FUSED_DIM = 256


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# Utility
# ============================================================

def check(condition, message):
    if not condition:
        raise AssertionError(f"FAIL: {message}")

    print(f"PASS: {message}")


def assert_no_nan_inf(tensor, name):
    check(
        torch.isfinite(tensor).all().item(),
        f"{name} contains no NaN or Inf"
    )


# ============================================================
# Main verification
# ============================================================

def main():

    print("=" * 70)
    print("Audio + Text Fusion Model Verification")
    print("=" * 70)

    set_seed(SEED)

    # --------------------------------------------------------
    # 1. Required files
    # --------------------------------------------------------

    print("\n[1] Checking required files...")

    check(
        AUDIO_CHECKPOINT.exists(),
        "Audio best checkpoint exists"
    )

    check(
        TEXT_CHECKPOINT.exists(),
        "Text best checkpoint exists"
    )

    check(
        MEL_DIR.exists(),
        "Mel feature directory exists"
    )

    check(
        TEXT_TOKENS_PATH.exists(),
        "Token file exists"
    )

    check(
        MANIFEST_PATH.exists(),
        "Manifest exists"
    )

    # --------------------------------------------------------
    # 2. Load the fusion model
    # --------------------------------------------------------

    print("\n[2] Creating fusion model...")

    model = AudioTextFusion()

    check(
        isinstance(model, AudioTextFusion),
        "AudioTextFusion instantiated successfully"
    )

    check(
        model.attention.embed_dim == EMBED_DIM,
        f"Attention embedding dimension = {EMBED_DIM}"
    )

    check(
        model.attention.num_heads == NUM_HEADS,
        f"Attention heads = {NUM_HEADS}"
    )

    check(
        model.attention.batch_first is True,
        "Multi-head attention uses batch_first=True"
    )

    check(
        model.classifier.in_features == EMBED_DIM,
        "Fusion classifier input dimension = 256"
    )

    check(
        model.classifier.out_features == NUM_CLASSES,
        "Fusion classifier output dimension = 3"
    )

    # --------------------------------------------------------
    # 3. Verify new fusion layers exist
    # --------------------------------------------------------

    print("\n[3] Checking fusion layers...")

    check(
        model.audio_projection.in_features
        == EXPECTED_AUDIO_FEATURE_DIM,
        "Audio projection input = 4096"
    )

    check(
        model.audio_projection.out_features
        == EXPECTED_FUSED_DIM,
        "Audio projection output = 256"
    )

    check(
        model.text_projection.in_features
        == EXPECTED_TEXT_FEATURE_DIM,
        "Text projection input = 256"
    )

    check(
        model.text_projection.out_features
        == EXPECTED_FUSED_DIM,
        "Text projection output = 256"
    )

    check(
        model.modality_scorer.in_features == EMBED_DIM,
        "Modality scorer input = 256"
    )

    check(
        model.modality_scorer.out_features == 1,
        "Modality scorer output = 1"
    )

    # --------------------------------------------------------
    # 4. Load unimodal checkpoints
    # --------------------------------------------------------

    print("\n[4] Loading best unimodal checkpoints...")

    checkpoint_info = model.load_unimodal_checkpoints(
        AUDIO_CHECKPOINT,
        TEXT_CHECKPOINT
    )

    print(
        f"Audio checkpoint epoch: "
        f"{checkpoint_info['audio_epoch']}"
    )

    print(
        f"Audio best validation Weighted F1: "
        f"{checkpoint_info['audio_best_validation_weighted_f1']}"
    )

    print(
        f"Text checkpoint epoch: "
        f"{checkpoint_info['text_epoch']}"
    )

    print(
        f"Text best validation Weighted F1: "
        f"{checkpoint_info['text_best_validation_weighted_f1']}"
    )

    check(
        checkpoint_info["audio_epoch"] == 11,
        "Correct audio checkpoint epoch = 11"
    )

    check(
        checkpoint_info["text_epoch"] == 8,
        "Correct text checkpoint epoch = 8"
    )

    # --------------------------------------------------------
    # 5. Verify checkpoint parameter loading
    # --------------------------------------------------------

    print("\n[5] Verifying checkpoint parameters...")

    audio_checkpoint = torch.load(
        AUDIO_CHECKPOINT,
        map_location="cpu"
    )

    text_checkpoint = torch.load(
        TEXT_CHECKPOINT,
        map_location="cpu"
    )

    audio_state = audio_checkpoint["model_state_dict"]
    text_state = text_checkpoint["model_state_dict"]

    fusion_state = model.state_dict()

    # --------------------------------------------------------
    # Audio backbone
    # --------------------------------------------------------

    audio_loaded_count = 0

    for key, value in audio_state.items():

        if key.startswith("classifier."):
            continue

        fusion_key = f"audio_model.{key}"

        check(
            fusion_key in fusion_state,
            f"Audio parameter exists in fusion model: {key}"
        )

        check(
            torch.equal(
                fusion_state[fusion_key],
                value
            ),
            f"Audio checkpoint parameter loaded exactly: {key}"
        )

        audio_loaded_count += 1

    check(
        audio_loaded_count > 0,
        "Audio backbone checkpoint parameters were loaded"
    )

    # --------------------------------------------------------
    # Text backbone
    # --------------------------------------------------------

    text_loaded_count = 0

    for key, value in text_state.items():

        if key.startswith("classifier."):
            continue

        fusion_key = f"text_model.{key}"

        check(
            fusion_key in fusion_state,
            f"Text parameter exists in fusion model: {key}"
        )

        check(
            torch.equal(
                fusion_state[fusion_key],
                value
            ),
            f"Text checkpoint parameter loaded exactly: {key}"
        )

        text_loaded_count += 1

    check(
        text_loaded_count > 0,
        "Text backbone checkpoint parameters were loaded"
    )

    # --------------------------------------------------------
    # 6. Verify unimodal classifiers are NOT reused
    # --------------------------------------------------------

    print("\n[6] Verifying baseline classifiers are not reused...")

    check(
        not torch.equal(
            model.audio_model.classifier.weight,
            audio_state["classifier.weight"]
        ),
        "Audio baseline classifier weights are not reused"
    )

    check(
        not torch.equal(
            model.audio_model.classifier.bias,
            audio_state["classifier.bias"]
        ),
        "Audio baseline classifier bias is not reused"
    )

    check(
        not torch.equal(
            model.text_model.classifier.weight,
            text_state["classifier.weight"]
        ),
        "Text baseline classifier weights are not reused"
    )

    check(
        not torch.equal(
            model.text_model.classifier.bias,
            text_state["classifier.bias"]
        ),
        "Text baseline classifier bias is not reused"
    )

    # --------------------------------------------------------
    # 7. Verify new fusion layers are present
    # --------------------------------------------------------

    print("\n[7] Verifying new fusion layers...")

    fusion_layer_names = [
        "audio_projection.weight",
        "audio_projection.bias",
        "text_projection.weight",
        "text_projection.bias",
        "attention.in_proj_weight",
        "attention.in_proj_bias",
        "attention.out_proj.weight",
        "attention.out_proj.bias",
        "modality_scorer.weight",
        "modality_scorer.bias",
        "classifier.weight",
        "classifier.bias",
    ]

    for name in fusion_layer_names:
        check(
            name in fusion_state,
            f"New fusion parameter exists: {name}"
        )

    # --------------------------------------------------------
    # 8. Load real data
    # --------------------------------------------------------

    print("\n[8] Loading real project data...")

    manifest = __import__("pandas").read_csv(
        MANIFEST_PATH
    )

    check(
        len(manifest) == 1769,
        "Manifest contains 1769 selected utterances"
    )

    text_data = torch.load(
        TEXT_TOKENS_PATH,
        map_location="cpu"
    )

    check(
        "input_ids" in text_data,
        "Token file contains input_ids"
    )

    check(
        "attention_mask" in text_data,
        "Token file contains attention_mask"
    )

    check(
        text_data["input_ids"].shape == (1769, 128),
        "input_ids shape = (1769, 128)"
    )

    check(
        text_data["attention_mask"].shape == (1769, 128),
        "attention_mask shape = (1769, 128)"
    )

    # --------------------------------------------------------
    # 9. Build a real batch
    # --------------------------------------------------------

    print("\n[9] Building real verification batch...")

    sample_ids = manifest["utterance_id"].iloc[
        :BATCH_SIZE
    ].tolist()

    audio_batch = []

    for utterance_id in sample_ids:

        mel_path = MEL_DIR / f"{utterance_id}.npy"

        check(
            mel_path.exists(),
            f"Mel file exists: {utterance_id}"
        )

        mel = np.load(mel_path)

        check(
            mel.shape == (3, 224, 224),
            f"Mel shape correct for {utterance_id}"
        )

        check(
            mel.dtype == np.float32,
            f"Mel dtype float32 for {utterance_id}"
        )

        audio_batch.append(
            torch.from_numpy(mel)
        )

    audio = torch.stack(audio_batch)

    # --------------------------------------------------------
    # Important:
    # Apply the LOCKED training normalization.
    # --------------------------------------------------------

    TRAIN_MEAN = -38.622135
    TRAIN_STD = 13.212595

    audio = (
        audio - TRAIN_MEAN
    ) / TRAIN_STD

    input_indices = []

    text_index = {
        utterance_id: index
        for index, utterance_id
        in enumerate(text_data["metadata"]["utterance_id"])
    }

    for utterance_id in sample_ids:

        check(
            utterance_id in text_index,
            f"Text token exists: {utterance_id}"
        )

        input_indices.append(
            text_index[utterance_id]
        )

    input_ids = text_data["input_ids"][
        input_indices
    ]

    attention_mask = text_data["attention_mask"][
        input_indices
    ]

    # --------------------------------------------------------
    # 10. Verify batch inputs
    # --------------------------------------------------------

    print("\n[10] Verifying batch inputs...")

    check(
        audio.shape == (BATCH_SIZE, 3, 224, 224),
        "Audio batch shape = (2, 3, 224, 224)"
    )

    check(
        audio.dtype == torch.float32,
        "Audio batch dtype = float32"
    )

    check(
        input_ids.shape == (BATCH_SIZE, 128),
        "input_ids batch shape = (2, 128)"
    )

    check(
        attention_mask.shape == (BATCH_SIZE, 128),
        "attention_mask batch shape = (2, 128)"
    )

    check(
        input_ids.dtype == torch.long,
        "input_ids dtype = torch.long"
    )

    check(
        attention_mask.dtype == torch.long,
        "attention_mask dtype = torch.long"
    )

    assert_no_nan_inf(
        audio,
        "Normalized audio batch"
    )

    # --------------------------------------------------------
    # 11. Evaluate model
    # --------------------------------------------------------

    print("\n[11] Running real forward pass...")

    model.eval()

    with torch.no_grad():

        audio_features = model.audio_model.forward_features(
            audio
        )

        text_features = model.text_model.forward_features(
            input_ids,
            attention_mask
        )

        audio_token = model.audio_projection(
            audio_features
        )

        text_token = model.text_projection(
            text_features
        )

        modality_tokens = torch.stack(
            [
                audio_token,
                text_token
            ],
            dim=1
        )

        attended_tokens, _ = model.attention(
            modality_tokens,
            modality_tokens,
            modality_tokens
        )

        scores = model.modality_scorer(
            attended_tokens
        ).squeeze(-1)

        alpha = torch.softmax(
            scores,
            dim=1
        )

        fused_features = torch.sum(
            attended_tokens
            * alpha.unsqueeze(-1),
            dim=1
        )

        logits = model.classifier(
            fused_features
        )

    # --------------------------------------------------------
    # 12. Verify feature dimensions
    # --------------------------------------------------------

    print("\n[12] Verifying feature dimensions...")

    check(
        audio_features.shape
        == (BATCH_SIZE, EXPECTED_AUDIO_FEATURE_DIM),
        "Audio features = (2, 4096)"
    )

    check(
        text_features.shape
        == (BATCH_SIZE, EXPECTED_TEXT_FEATURE_DIM),
        "Text features = (2, 256)"
    )

    check(
        audio_token.shape
        == (BATCH_SIZE, EMBED_DIM),
        "Audio token = (2, 256)"
    )

    check(
        text_token.shape
        == (BATCH_SIZE, EMBED_DIM),
        "Text token = (2, 256)"
    )

    check(
        modality_tokens.shape
        == (BATCH_SIZE, 2, EMBED_DIM),
        "Modality tokens = (2, 2, 256)"
    )

    check(
        attended_tokens.shape
        == (BATCH_SIZE, 2, EMBED_DIM),
        "Attention output = (2, 2, 256)"
    )

    check(
        alpha.shape == (BATCH_SIZE, 2),
        "Modality alpha weights = (2, 2)"
    )

    check(
        fused_features.shape
        == (BATCH_SIZE, EXPECTED_FUSED_DIM),
        "Fused representation = (2, 256)"
    )

    check(
        logits.shape
        == (BATCH_SIZE, NUM_CLASSES),
        "Final logits = (2, 3)"
    )

    # --------------------------------------------------------
    # 13. Verify alpha weights
    # --------------------------------------------------------

    print("\n[13] Verifying learned modality weights...")

    alpha_sums = alpha.sum(dim=1)

    check(
        torch.allclose(
            alpha_sums,
            torch.ones_like(alpha_sums),
            atol=1e-6
        ),
        "Alpha weights sum to 1 for every sample"
    )

    check(
        torch.all(alpha >= 0).item(),
        "All alpha weights are >= 0"
    )

    check(
        torch.all(alpha <= 1).item(),
        "All alpha weights are <= 1"
    )

    print("\nAlpha weights:")
    print(alpha)

    # --------------------------------------------------------
    # 14. Check numerical stability
    # --------------------------------------------------------

    print("\n[14] Checking numerical stability...")

    assert_no_nan_inf(
        audio_features,
        "Audio features"
    )

    assert_no_nan_inf(
        text_features,
        "Text features"
    )

    assert_no_nan_inf(
        audio_token,
        "Audio token"
    )

    assert_no_nan_inf(
        text_token,
        "Text token"
    )

    assert_no_nan_inf(
        attended_tokens,
        "Attention output"
    )

    assert_no_nan_inf(
        alpha,
        "Alpha weights"
    )

    assert_no_nan_inf(
        fused_features,
        "Fused features"
    )

    assert_no_nan_inf(
        logits,
        "Logits"
    )

    # --------------------------------------------------------
    # 15. Verify full forward() method
    # --------------------------------------------------------

    print("\n[15] Verifying complete model forward()...")

    with torch.no_grad():

        complete_logits = model(
            audio,
            input_ids,
            attention_mask
        )

    check(
        complete_logits.shape
        == (BATCH_SIZE, NUM_CLASSES),
        "Complete forward() output = (2, 3)"
    )

    assert_no_nan_inf(
        complete_logits,
        "Complete forward() logits"
    )

    # --------------------------------------------------------
    # 16. Verify deterministic evaluation
    # --------------------------------------------------------

    print("\n[16] Checking deterministic evaluation...")

    model.eval()

    with torch.no_grad():

        output_1 = model(
            audio,
            input_ids,
            attention_mask
        )

        output_2 = model(
            audio,
            input_ids,
            attention_mask
        )

    check(
        torch.equal(output_1, output_2),
        "Repeated evaluation forward passes are identical"
    )

    # --------------------------------------------------------
    # 17. Verify backward pass and gradients
    # --------------------------------------------------------

    print("\n[17] Verifying backward pass...")

    model.train()

    torch.manual_seed(SEED)

    logits = model(
        audio,
        input_ids,
        attention_mask
    )

    dummy_targets = torch.tensor(
        [0, 1],
        dtype=torch.long
    )

    loss_fn = torch.nn.CrossEntropyLoss()

    loss = loss_fn(
        logits,
        dummy_targets
    )

    check(
        torch.isfinite(loss).item(),
        "Dummy fusion loss is finite"
    )

    model.zero_grad(set_to_none=True)

    loss.backward()

    check(
        model.audio_projection.weight.grad is not None,
        "Audio projection receives gradients"
    )

    check(
        model.text_projection.weight.grad is not None,
        "Text projection receives gradients"
    )

    check(
        model.attention.in_proj_weight.grad is not None,
        "Attention receives gradients"
    )

    check(
        model.modality_scorer.weight.grad is not None,
        "Modality scorer receives gradients"
    )

    check(
        model.classifier.weight.grad is not None,
        "Fusion classifier receives gradients"
    )

    # --------------------------------------------------------
    # 18. Verify all intended parameters are trainable
    # --------------------------------------------------------

    print("\n[18] Checking trainable parameters...")

    total_parameters = 0
    trainable_parameters = 0

    frozen_parameters = []

    for name, parameter in model.named_parameters():

        total_parameters += parameter.numel()

        if parameter.requires_grad:
            trainable_parameters += parameter.numel()
        else:
            frozen_parameters.append(name)

    check(
        trainable_parameters == total_parameters,
        "All fusion-model parameters are trainable"
    )

    check(
        len(frozen_parameters) == 0,
        "No parameters are unintentionally frozen"
    )

    print(
        f"Total parameters:     {total_parameters:,}"
    )

    print(
        f"Trainable parameters: {trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # 19. Verify branch-specific feature dimensions directly
    # --------------------------------------------------------

    print("\n[19] Final architecture consistency checks...")

    check(
        model.audio_model.classifier.in_features
        == 4096,
        "Audio baseline feature extractor remains 4096-D"
    )

    check(
        model.text_model.bilstm.hidden_size
        == 128,
        "Text BiLSTM hidden size remains 128"
    )

    check(
        model.text_model.bilstm.bidirectional is True,
        "Text BiLSTM remains bidirectional"
    )

    check(
        model.text_model.classifier.in_features
        == 256,
        "Text baseline feature extractor remains 256-D"
    )

    # --------------------------------------------------------
    # 20. Final result
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ALL FUSION MODEL VERIFICATION CHECKS PASSED")
    print("=" * 70)

    print("\nModel is ready for the next verification/training stage.")
    print("DO NOT use the test set during fusion training.")
    print("DO NOT modify the locked fusion architecture before training.")


if __name__ == "__main__":
    main()