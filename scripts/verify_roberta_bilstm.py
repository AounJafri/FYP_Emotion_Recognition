import os
import torch

from models.roberta_bilstm import (
    RobertaBiLSTM,
    ROBERTA_HIDDEN_SIZE,
    BILSTM_HIDDEN_SIZE,
    FEATURE_DIM,
    NUM_CLASSES,
)


TEXT_TOKENS_PATH = "data/text_tokens.pt"
BATCH_SIZE = 2


def check(condition, message):
    if not condition:
        raise AssertionError(f"FAIL: {message}")
    print(f"PASS: {message}")


print("=" * 70)
print("Text RoBERTa + BiLSTM Baseline Verification")
print("=" * 70)


# ---------------------------------------------------------
# 1. Check tokenized text artifact
# ---------------------------------------------------------
check(
    os.path.exists(TEXT_TOKENS_PATH),
    "Tokenized text file exists"
)

tokens = torch.load(
    TEXT_TOKENS_PATH,
    map_location="cpu",
    weights_only=False
)

check(
    "input_ids" in tokens,
    "input_ids exists"
)

check(
    "attention_mask" in tokens,
    "attention_mask exists"
)

input_ids = tokens["input_ids"]
attention_mask = tokens["attention_mask"]

print(f"input_ids shape: {tuple(input_ids.shape)}")
print(f"attention_mask shape: {tuple(attention_mask.shape)}")

check(
    input_ids.ndim == 2,
    "input_ids is 2-dimensional"
)

check(
    attention_mask.ndim == 2,
    "attention_mask is 2-dimensional"
)

check(
    input_ids.shape == attention_mask.shape,
    "input_ids and attention_mask shapes match"
)

check(
    input_ids.shape[1] == 128,
    "Token sequence length is 128"
)

check(
    input_ids.dtype == torch.long,
    "input_ids dtype is torch.long"
)

check(
    attention_mask.dtype == torch.long,
    "attention_mask dtype is torch.long"
)

unique_mask_values = torch.unique(attention_mask).tolist()

check(
    all(value in [0, 1] for value in unique_mask_values),
    "attention_mask contains only 0/1 values"
)

print(f"attention_mask unique values: {unique_mask_values}")


# ---------------------------------------------------------
# 2. Check real tokenized samples
# ---------------------------------------------------------
real_input_ids = input_ids[:BATCH_SIZE]
real_attention_mask = attention_mask[:BATCH_SIZE]

lengths = real_attention_mask.sum(dim=1)

print(f"Real sample sequence lengths: {lengths.tolist()}")

check(
    torch.all(lengths >= 1),
    "Real samples have at least one valid token"
)


# ---------------------------------------------------------
# 3. Build model
# ---------------------------------------------------------
print("\nLoading RoBERTa + BiLSTM model...")

torch.manual_seed(42)

model = RobertaBiLSTM()

print("Model created successfully.")


# ---------------------------------------------------------
# 4. Verify RoBERTa configuration
# ---------------------------------------------------------
check(
    ROBERTA_HIDDEN_SIZE == 768,
    "RoBERTa hidden size is 768"
)

check(
    model.roberta.config.hidden_size == 768,
    "Loaded RoBERTa hidden size is 768"
)

print(f"RoBERTa hidden size: {model.roberta.config.hidden_size}")

check(
    model.roberta.config.model_type == "roberta",
    "Loaded model is RoBERTa"
)


# ---------------------------------------------------------
# 5. Verify BiLSTM configuration
# ---------------------------------------------------------
check(
    model.bilstm.input_size == ROBERTA_HIDDEN_SIZE,
    "BiLSTM input size is 768"
)

check(
    model.bilstm.hidden_size == BILSTM_HIDDEN_SIZE,
    "BiLSTM hidden size is 128"
)

check(
    model.bilstm.bidirectional,
    "BiLSTM is bidirectional"
)

check(
    model.bilstm.num_layers == 1,
    "BiLSTM has 1 layer"
)

print(f"BiLSTM input size: {model.bilstm.input_size}")
print(f"BiLSTM hidden size: {model.bilstm.hidden_size}")
print(f"BiLSTM bidirectional: {model.bilstm.bidirectional}")
print(f"BiLSTM layers: {model.bilstm.num_layers}")


# ---------------------------------------------------------
# 6. Verify feature/classifier dimensions
# ---------------------------------------------------------
check(
    FEATURE_DIM == 256,
    "Final text feature dimension is 256"
)

check(
    model.classifier.in_features == 256,
    "Classifier input dimension is 256"
)

check(
    model.classifier.out_features == NUM_CLASSES == 3,
    "Classifier output dimension is 3"
)


# ---------------------------------------------------------
# 7. Verify all parameters are trainable
# ---------------------------------------------------------
total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_params = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print(f"\nTotal parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

check(
    total_params == trainable_params,
    "All model parameters are trainable"
)


# ---------------------------------------------------------
# 8. Feature extraction with real tokenized samples
# ---------------------------------------------------------
model.eval()

with torch.no_grad():
    features = model.forward_features(
        real_input_ids,
        real_attention_mask
    )

print(f"\nFeature output shape: {tuple(features.shape)}")

check(
    features.shape == (BATCH_SIZE, 256),
    "BiLSTM produces 256-dimensional features"
)

check(
    torch.isfinite(features).all().item(),
    "Feature output contains no NaN/Inf"
)


# ---------------------------------------------------------
# 9. Final classifier output
# ---------------------------------------------------------
with torch.no_grad():
    logits = model(
        real_input_ids,
        real_attention_mask
    )

print(f"Logits shape: {tuple(logits.shape)}")

check(
    logits.shape == (BATCH_SIZE, 3),
    "Final model output shape is (batch, 3)"
)

check(
    torch.isfinite(logits).all().item(),
    "Logits contain no NaN/Inf"
)


# ---------------------------------------------------------
# 10. Verify feature extraction and forward consistency
# ---------------------------------------------------------
with torch.no_grad():
    features_again = model.forward_features(
        real_input_ids,
        real_attention_mask
    )

    logits_again = model(
        real_input_ids,
        real_attention_mask
    )

check(
    torch.equal(features, features_again),
    "Repeated feature extraction is deterministic in eval mode"
)

check(
    torch.equal(logits, logits_again),
    "Repeated forward pass is deterministic in eval mode"
)


# ---------------------------------------------------------
# 11. Verify gradients are possible
# ---------------------------------------------------------
model.train()

train_input_ids = real_input_ids.clone()
train_attention_mask = real_attention_mask.clone()

logits_train = model(
    train_input_ids,
    train_attention_mask
)

dummy_targets = torch.tensor([0, 1], dtype=torch.long)

loss = torch.nn.functional.cross_entropy(
    logits_train,
    dummy_targets
)

loss.backward()

gradient_exists = any(
    parameter.grad is not None
    for parameter in model.parameters()
    if parameter.requires_grad
)

check(
    gradient_exists,
    "Backward pass produces gradients"
)

print(f"Dummy training loss: {loss.item():.6f}")


# ---------------------------------------------------------
# 12. Final summary
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("ALL TEXT MODEL VERIFICATION CHECKS PASSED")
print("=" * 70)

print("\nVerified:")
print("- Tokenized RoBERTa inputs")
print("- Sequence length = 128")
print("- RoBERTa hidden size = 768")
print("- BiLSTM hidden size = 128 per direction")
print("- Bidirectional BiLSTM")
print("- 256-dimensional text representation")
print("- 3-class classifier")
print("- Real tokenized samples")
print("- No NaN/Inf")
print("- Deterministic evaluation")
print("- Backward/gradient flow")
print("\nStep 7.2 architecture verification: COMPLETE")
print("Training has NOT been started.")