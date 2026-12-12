import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VGG16_EX(nn.Module):
    """
    VGG16 + 2D Embedding + eXtra-node

    Extra-node:
        XN(h_i) = m - a ||h_i||^2

    Invalid area radius:
        r = sqrt(m / a)

    Similarity:
        s_k(h_i) = (w_k · h_i) / (||w_k|| ||h_i||)
    """

    def __init__(self, num_classes=10, pretrained=True, m=None, a=None):
        super().__init__()

        # pretrained VGG16-BN
        vgg = models.vgg16_bn(pretrained=pretrained)

        # backbone
        self.features = vgg.features
        self.pool = vgg.avgpool
        self.fc1 = vgg.classifier[:-1]

        # VGG classifier[:-1] output dimension
        embed_dim = 4096

        # 2D feature vector h_i
        self.embedding = nn.Linear(embed_dim, 2)

        # normal class logits u_1(h_i), ..., u_n(h_i)
        # fc2.weight[k] is used as prototype vector w_k
        self.fc2 = nn.Linear(2, num_classes)

        # extra-node parameters
        self.m = None if m is None else float(m)
        self.a = None if a is None else float(a)

        # saved values
        self.vectors = None
        self.class_logits = None
        self.extra_logits = None

    def forward(self, x):
        if self.m is None or self.a is None:
            raise RuntimeError("m and a must be set before forward().")

        # backbone
        x = self.features(x)
        x = self.pool(x)

        x = torch.flatten(x, 1)
        x = self.fc1(x)

        # 2D representation vector h_i
        h = self.embedding(x)          # [B, 2]
        self.vectors = h

        # class logits
        class_logits = self.fc2(h)     # [B, num_classes]
        self.class_logits = class_logits

        # extra-node logit
        # XN(h_i) = m - a ||h_i||^2
        h_square_norm = torch.sum(h ** 2, dim=1, keepdim=True)
        extra_logit = self.m - self.a * h_square_norm
        self.extra_logits = extra_logit

        # final logits: [class logits, extra-node logit]
        out = torch.cat([class_logits, extra_logit], dim=1)

        return out

    def get_similarity_logits(self, temperature=0.25):
        """
        Cosine similarity based logits.

        s_k(h_i) = (w_k · h_i) / (||w_k|| ||h_i||)

        return:
            [s_1(h_i)/T, ..., s_n(h_i)/T]
        """

        if self.vectors is None:
            raise RuntimeError("forward() must be called before get_similarity_logits().")

        if temperature <= 0:
            raise ValueError("temperature must be greater than 0.")

        h = self.vectors              # [B, 2]
        w = self.fc2.weight           # [num_classes, 2]

        h_norm = F.normalize(h, p=2, dim=1, eps=1e-12)
        w_norm = F.normalize(w, p=2, dim=1, eps=1e-12)

        cosine_sim = torch.matmul(h_norm, w_norm.t())   # [B, num_classes]

        similarity_logits = cosine_sim / temperature

        return similarity_logits

    def extra_node_radius(self):
        """
        r = sqrt(m / a)
        """

        if self.m is None or self.a is None:
            raise RuntimeError(
                "m and a must be set before calculating the extra-node radius."
            )

        return (self.m / self.a) ** 0.5