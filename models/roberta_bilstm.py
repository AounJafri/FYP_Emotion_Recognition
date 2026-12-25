import torch
import torch.nn as nn
from transformers import RobertaModel

NUM_CLASSES = 3
ROBERTA_HIDDEN_SIZE = 768
BILSTM_HIDDEN_SIZE = 128
FEATURE_DIM = 256


class RobertaBiLSTM(nn.Module):
    """
    Text-only RoBERTa + BiLSTM baseline.

    Input:
        input_ids      -> (batch, seq_len)
        attention_mask -> (batch, seq_len)

    Output:
        features       -> (batch, 256)
        logits         -> (batch, 3) [Angry, Happy, Sad]
    """

    def __init__(self):
        super().__init__()

        # Pretrained RoBERTa-base
        self.roberta = RobertaModel.from_pretrained("roberta-base")

        # 128 hidden units per direction -> 256 bidirectional representation
        self.bilstm = nn.LSTM(
            input_size=ROBERTA_HIDDEN_SIZE,
            hidden_size=BILSTM_HIDDEN_SIZE,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # 256-D utterance representation -> 3 emotion classes
        self.classifier = nn.Linear(FEATURE_DIM, NUM_CLASSES)

    def forward_features(self, input_ids, attention_mask):
        roberta_output = self.roberta(
            input_ids=input_ids, attention_mask=attention_mask
        )

        # Token-level contextual representations: (batch, seq_len, 768)
        sequence_output = roberta_output.last_hidden_state

        # Compute sequence lengths safely
        lengths = attention_mask.sum(dim=1).clamp(min=1).cpu()

        # Pack padded sequence to prevent BiLSTM from processing pad tokens
        packed = nn.utils.rnn.pack_padded_sequence(
            sequence_output, lengths, batch_first=True, enforce_sorted=False
        )

        _, (hidden, _) = self.bilstm(packed)

        # hidden shape: (2, batch, 128)
        # hidden[0] = final forward state, hidden[1] = final backward state
        forward_hidden = hidden[0]
        backward_hidden = hidden[1]

        # Concatenate: (batch, 128) + (batch, 128) -> (batch, 256)
        features = torch.cat((forward_hidden, backward_hidden), dim=1)

        return features

    def forward(self, input_ids, attention_mask):
        features = self.forward_features(input_ids, attention_mask)
        logits = self.classifier(features)
        return logits