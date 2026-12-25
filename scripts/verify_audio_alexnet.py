from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from models.audio_alexnet import AudioAlexNet


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MELS_DIR = PROJECT_ROOT / "data" / "mels_224"
MANIFEST_PATH = PROJECT_ROOT / "data" / "iemocap_manifest.csv"
NORM_STATS_PATH = PROJECT_ROOT / "data" / "audio_normalization_stats_train.csv"

EXPECTED_MEAN = -38.622135
EXPECTED_STD = 13.212595

NUM_CLASSES = 3
FEATURE_DIM = 4096
BATCH_SIZE = 2

SEED = 42


# ============================================================
# Reproducibility setup
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# Helper
# ============================================================

def check(condition, message):
    if not condition:
        raise AssertionError(f"FAIL: {message}")

    print(f"PASS: {message}")


# ============================================================
# 1. Verify normalization statistics
# ============================================================

def verify_normalization_contract():
    print("\n[1] Normalization contract")

    check(
        NORM_STATS_PATH.exists(),
        f"normalization statistics file exists: {NORM_STATS_PATH.name}"
    )

    stats = pd.read_csv(NORM_STATS_PATH)

    # Parse key-value structure (statistic column -> value column)
    stats_dict = dict(zip(stats["statistic"], stats["value"]))

    actual_mean = float(stats_dict["mean"])
    actual_std = float(stats_dict["std"])

    check(
        np.isclose(actual_mean, EXPECTED_MEAN, atol=1e-5),
        f"training mean = {actual_mean:.6f}"
    )

    check(
        np.isclose(actual_std, EXPECTED_STD, atol=1e-5),
        f"training std = {actual_std:.6f}"
    )

    print(f"    Locked mean: {EXPECTED_MEAN:.6f}")
    print(f"    Locked std : {EXPECTED_STD:.6f}")

# ============================================================
# 2. Load a real saved Mel tensor and verify its shape/dtype
# ============================================================

def load_real_input():
    print("\n[2] Real Mel input")

    check(
        MANIFEST_PATH.exists(),
        "manifest exists"
    )

    manifest = pd.read_csv(MANIFEST_PATH)

    check(
        len(manifest) > 0,
        "manifest contains samples"
    )

    utterance_id = manifest.iloc[0]["utterance_id"]

    mel_path = MELS_DIR / f"{utterance_id}.npy"

    check(
        mel_path.exists(),
        f"real Mel tensor exists: {mel_path.name}"
    )

    mel = np.load(mel_path)

    print(f"    File: {mel_path.name}")
    print(f"    Shape: {mel.shape}")
    print(f"    Dtype: {mel.dtype}")

    check(
        mel.shape == (3, 224, 224),
        "real Mel tensor shape is (3, 224, 224)"
    )

    check(
        mel.dtype == np.float32,
        "real Mel tensor dtype is float32"
    )

    # Verify the three channels contain the same Mel data.
    check(
        np.allclose(mel[0], mel[1]) and np.allclose(mel[0], mel[2]),
        "three Mel channels are duplicated correctly"
    )

    return mel


# ============================================================
# 3. Verify normalization behavior
# ============================================================

def verify_normalization(mel):
    print("\n[3] Normalization behavior")

    raw_tensor = torch.from_numpy(mel.copy()).float()

    normalized = (
        raw_tensor - EXPECTED_MEAN
    ) / EXPECTED_STD

    print(
        f"    Raw sample mean : {raw_tensor.mean().item():.6f}"
    )
    print(
        f"    Raw sample std  : {raw_tensor.std().item():.6f}"
    )
    print(
        f"    Normalized mean : {normalized.mean().item():.6f}"
    )
    print(
        f"    Normalized std  : {normalized.std().item():.6f}"
    )

    # Verify the actual normalization formula.
    reconstructed = (
        normalized * EXPECTED_STD
    ) + EXPECTED_MEAN

    check(
        torch.allclose(
            reconstructed,
            raw_tensor,
            atol=1e-5,
            rtol=1e-5
        ),
        "normalization is reversible using locked training statistics"
    )

    check(
        torch.isfinite(normalized).all().item(),
        "normalized tensor contains no NaN or Inf values"
    )

    check(
        normalized.dtype == torch.float32,
        "normalized tensor remains float32"
    )

    return normalized


# ============================================================
# 4. Verify dummy input shape
# ============================================================

def verify_dummy_input():
    print("\n[4] Dummy input")

    dummy = torch.randn(
        BATCH_SIZE,
        3,
        224,
        224,
        dtype=torch.float32
    )

    check(
        dummy.shape == (BATCH_SIZE, 3, 224, 224),
        "dummy input shape is (batch, 3, 224, 224)"
    )

    check(
        dummy.dtype == torch.float32,
        "dummy input dtype is float32"
    )

    return dummy


# ============================================================
# 5. Verify AlexNet architecture and trainability
# ============================================================

def verify_model_architecture():
    print("\n[5] AlexNet architecture")

    set_seed(SEED)

    model = AudioAlexNet()

    # Verify the original ImageNet classification layer
    # has been removed/replaced.
    check(
        isinstance(model.alexnet.classifier[6], torch.nn.Identity),
        "original AlexNet 1000-class output layer replaced with Identity"
    )

    # Verify our classifier.
    check(
        isinstance(model.classifier, torch.nn.Linear),
        "task-specific classifier is Linear"
    )

    check(
        model.classifier.in_features == FEATURE_DIM,
        "classifier input dimension is 4096"
    )

    check(
        model.classifier.out_features == NUM_CLASSES,
        "classifier output dimension is 3"
    )

    # Verify every parameter is trainable.
    all_trainable = all(
        parameter.requires_grad
        for parameter in model.parameters()
    )

    check(
        all_trainable,
        "all model parameters are trainable"
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"    Trainable parameters: {trainable_parameters:,}"
    )

    return model


# ============================================================
# 6. Verify 4096-D feature extraction
# ============================================================

def verify_feature_extraction(model, dummy):
    print("\n[6] 4096-D feature extraction")

    model.eval()

    with torch.no_grad():
        features = model.forward_features(dummy)

    print(f"    Feature shape: {tuple(features.shape)}")

    check(
        features.shape == (BATCH_SIZE, FEATURE_DIM),
        "AlexNet feature output is (batch, 4096)"
    )

    check(
        torch.isfinite(features).all().item(),
        "4096-D features contain no NaN or Inf values"
    )

    return features


# ============================================================
# 7. Verify final output shape
# ============================================================

def verify_output(model, dummy):
    print("\n[7] Classification output")

    model.eval()

    with torch.no_grad():
        logits = model(dummy)

    print(f"    Logit shape: {tuple(logits.shape)}")

    check(
        logits.shape == (BATCH_SIZE, NUM_CLASSES),
        "model output shape is (batch, 3)"
    )

    check(
        torch.isfinite(logits).all().item(),
        "classification logits contain no NaN or Inf values"
    )

    return logits


# ============================================================
# 8. Verify reproducible initialization
# ============================================================

def verify_reproducible_initialization():
    print("\n[8] Reproducible initialization")

    set_seed(SEED)
    model_a = AudioAlexNet()

    set_seed(SEED)
    model_b = AudioAlexNet()

    identical = True

    for parameter_a, parameter_b in zip(
        model_a.parameters(),
        model_b.parameters()
    ):
        if not torch.equal(parameter_a, parameter_b):
            identical = False
            break

    check(
        identical,
        f"two model initializations with seed {SEED} are identical"
    )


# ============================================================
# 9. Verify reproducible forward pass
# ============================================================

def verify_reproducible_forward(model, dummy):
    print("\n[9] Reproducible forward pass")

    model.eval()

    with torch.no_grad():
        output_a = model(dummy)
        output_b = model(dummy)

    check(
        torch.equal(output_a, output_b),
        "repeated eval-mode forward passes produce identical outputs"
    )

    # Also verify the extracted features.
    with torch.no_grad():
        features_a = model.forward_features(dummy)
        features_b = model.forward_features(dummy)

    check(
        torch.equal(features_a, features_b),
        "repeated feature extraction produces identical outputs"
    )


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("Audio AlexNet — Architecture + Reproducibility Verification")
    print("=" * 65)

    # 1
    verify_normalization_contract()

    # 2
    mel = load_real_input()

    # 3
    normalized_mel = verify_normalization(mel)

    # 4
    dummy = verify_dummy_input()

    # 5
    model = verify_model_architecture()

    # 6
    verify_feature_extraction(model, dummy)

    # 7
    verify_output(model, dummy)

    # 8
    verify_reproducible_initialization()

    # 9
    verify_reproducible_forward(model, dummy)

    # Real normalized input test
    print("\n[10] Real normalized input → AlexNet")

    real_batch = normalized_mel.unsqueeze(0)

    model.eval()

    with torch.no_grad():
        real_features = model.forward_features(real_batch)
        real_logits = model(real_batch)

    print(f"    Real input shape   : {tuple(real_batch.shape)}")
    print(f"    Feature shape      : {tuple(real_features.shape)}")
    print(f"    Output shape       : {tuple(real_logits.shape)}")

    check(
        real_batch.shape == (1, 3, 224, 224),
        "real normalized input has correct AlexNet shape"
    )

    check(
        real_features.shape == (1, 4096),
        "real input produces 4096-D feature vector"
    )

    check(
        real_logits.shape == (1, 3),
        "real input produces 3-class logits"
    )

    print("\n" + "=" * 65)
    print("ALL AUDIO ALEXNET VERIFICATIONS PASSED")
    print("Safe to proceed to baseline training.")
    print("=" * 65)


if __name__ == "__main__":
    main()