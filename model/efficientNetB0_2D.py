import torch
import torch.nn as nn
from torchvision import models


class EfficientNetB0_2D(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()

        # pretrained EfficientNet-B0
        eff = models.efficientnet_b0(pretrained=pretrained)

        # backbone
        self.features = eff.features
        self.pool = eff.avgpool

        # feature dimension
        embed_dim = 1280

        # embedding
        self.embedding = nn.Linear(embed_dim, 2)

        # classifier
        self.fc = nn.Linear(2, num_classes)

        self.vectors = None


    def forward(self, x):

        # backbone
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)

        # embedding
        z = self.embedding(x)
        self.vectors = z

        # classifier
        x = self.fc(z)

        return x