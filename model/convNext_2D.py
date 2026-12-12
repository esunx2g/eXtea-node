import torch
import torch.nn as nn
from torchvision import models


class ConvNeXtT_2D(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()

        convnext = models.convnext_tiny(pretrained=pretrained)

        # backbone
        self.features = convnext.features
        self.pool = convnext.avgpool

        # embedding (768로 변경)
        self.embedding = nn.Linear(768, 2)

        # classifier
        self.fc = nn.Linear(2, num_classes)

        self.vectors = None


    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)

        x = torch.flatten(x, 1)

        z = self.embedding(x)
        self.vectors = z

        x = self.fc(z)

        return x