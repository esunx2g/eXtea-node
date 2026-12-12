import torch
import torch.nn as nn
from torchvision import models


class VGG16_2D(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()

        # pretrained vgg16
        vgg = models.vgg16_bn(pretrained=pretrained)

        # backbone
        self.features = vgg.features
        self.pool = vgg.avgpool
        self.fc1 = vgg.classifier[:-1]

        # feature dimension
        embed_dim = 4096

        # embedding
        self.embedding = nn.Linear(embed_dim, 2)

        # classifier
        self.fc2 = nn.Linear(2, num_classes)

        self.vectors = None


    def forward(self, x):

        # backbone
        x = self.features(x)
        x = self.pool(x)

        x = torch.flatten(x, 1)
        x = self.fc1(x)

        # embedding
        z = self.embedding(x)
        self.vectors = z

        # classifier
        x = self.fc2(z)

        return x