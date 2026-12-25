import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import AlexNet_Weights


NUM_CLASSES = 3
FEATURE_DIM = 4096


class AudioAlexNet(nn.Module):
    """
    Audio-only AlexNet baseline.

    Input:
        (batch, 3, 224, 224)

    Feature representation:
        4096-D AlexNet feature after classifier[5]

    Output:
        (batch, 3)
        Classes: Angry, Happy, Sad
    """

    def __init__(self):
        super().__init__()

        # Load standard ImageNet-pretrained AlexNet.
        self.alexnet = models.alexnet(
            weights=AlexNet_Weights.DEFAULT
        )

        # Remove the original ImageNet classification layer.
        # AlexNet classifier[6] was Linear(4096, 1000).
        # Replacing it with Identity means AlexNet now outputs
        # the 4096-D representation produced after classifier[5].
        self.alexnet.classifier[6] = nn.Identity()

        # Our task-specific classifier.
        self.classifier = nn.Linear(
            FEATURE_DIM,
            NUM_CLASSES
        )

    def forward_features(self, x):
        """
        Extract the 4096-D AlexNet representation.
        """
        features = self.alexnet(x)
        return features

    def forward(self, x):
        """
        Return 3-class logits.
        """
        features = self.forward_features(x)
        logits = self.classifier(features)
        return logits