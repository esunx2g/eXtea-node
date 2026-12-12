import torch
import torch.nn as nn
from torchvision import models


class Swin_2D(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()

        swin = models.swin_t(pretrained=pretrained)

        # remove classifier
        swin.head = nn.Identity()

        # backbone
        self.features = swin

        # Swin-B feature dimension
        embed_dim = 768

        # embedding
        self.embedding = nn.Linear(embed_dim, 2)

        # classifier
        self.fc = nn.Linear(2, num_classes)

        self.vectors = None


    def forward(self, x):

        x = self.features(x)

        z = self.embedding(x)
        self.vectors = z

        x = self.fc(z)

        return x