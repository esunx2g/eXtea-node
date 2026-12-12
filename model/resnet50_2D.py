import torch
import torch.nn as nn
from torchvision import models


class ResNet50_2D(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()

        # pretrained resnet50
        resnet = models.resnet50(pretrained=pretrained)

        # backbone
        self.features = nn.Sequential(*list(resnet.children())[:-1])

        # feature dimension
        embed_dim = 2048

        # embedding
        self.embedding = nn.Linear(embed_dim, 2)

        # classifier
        self.fc = nn.Linear(2, num_classes)

        self.vectors = None


    def forward(self, x):

        # backbone
        x = self.features(x)
        x = torch.flatten(x, 1)

        # embedding
        z = self.embedding(x)
        self.vectors = z

        # classifier
        x = self.fc(z)

        return x