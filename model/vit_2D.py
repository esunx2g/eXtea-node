import torch
import torch.nn as nn
import timm


class ViT_2D(nn.Module):

    def __init__(self, model_name='vit_base_patch16_224', num_classes=10, pretrained=True):
        super().__init__()

        vit = timm.create_model(model_name, pretrained=pretrained)

        vit.head = nn.Identity()

        # backbone
        self.model = vit

        embed_dim = vit.num_features

        self.embedding = nn.Linear(embed_dim, 2)
        self.fc = nn.Linear(2, num_classes)

        self.vectors = None

    def forward(self, x):
        x = self.model(x)

        z = self.embedding(x)
        self.vectors = z

        x = self.fc(z)

        return x