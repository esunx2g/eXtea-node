import os
import time
import argparse
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 100

# ------ Dataloader ------
class ImageFolderWithPaths(ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        filename = os.path.basename(path)
        return image, label, filename

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

trainset = ImageFolderWithPaths("../data/train", transform=transform)
testset = ImageFolderWithPaths("../data/test", transform=transform)

trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)

num_classes = len(trainset.classes)

print("\n===== TRAIN class_to_idx =====")
print(trainset.class_to_idx)

print("\n===== TEST class_to_idx =====")
print(testset.class_to_idx)


print("\n===== TRAIN FULL MAPPING =====")
for path, label in trainset.samples:
    filename = os.path.basename(path)
    class_name = trainset.classes[label]
    print(f"{filename} | label_idx: {label} | class_name: {class_name}")

print("\n===== TEST FULL MAPPING =====")
for path, label in testset.samples:
    filename = os.path.basename(path)
    class_name = testset.classes[label]
    print(f"{filename} | label_idx: {label} | class_name: {class_name}")

print("\n===== DEBUG END =====\n")

