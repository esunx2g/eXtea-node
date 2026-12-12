import os
import time
import argparse
import shutil
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


# ============================================================
# Ablation modes
#   baseline : conventional 2D + CE
#   ex_only  : eXtra-node classification loss only
#   pcs_only : conventional 2D + CE + PCS
#   ex_pcs   : eXtra-node classification loss + PCS (original proposed method)
#   norm     : conventional 2D + CE + simple feature-norm regularizer
#
# Initialization policy
#   baseline
#       -> original 2D initialization (initial_2d_pth)
#
#   ex_only / pcs_only / ex_pcs / norm
#       -> same checkpoint obtained after conventional 2D training
#          (initial_ex_pth)
ABLATION_MODES = ("baseline", "ex_only", "pcs_only", "ex_pcs", "norm")
RESULT_ROOT = "embedding_results"


# ------ Argument ------
def parse_seed(value):
    value = value.strip().lower()
    if value in {'unseed', 'unseeded'}:
        return None
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("--seed must be 'unseed' or an integer, e.g. 42 or 2026.")


parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True)
parser.add_argument('--mode', type=str, choices=ABLATION_MODES, required=True)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument(
    '--seed',
    type=parse_seed,
    required=True,
    help="Training run seed: 'unseed' for non-fixed RNG, or an integer such as 42/123/2026."
)

# eXtra-node parameters: ex_only / ex_pcs
parser.add_argument('--m', type=float, default=None)
parser.add_argument('--a', type=float, default=None)

# PCS parameters: pcs_only / ex_pcs
parser.add_argument('--lambda_sim', type=float, default=1.0)
parser.add_argument('--temperature_ex', type=float, default=1.0)
parser.add_argument('--temperature_sim', type=float, default=0.25)

# Simple feature-norm regularizer: norm
# target radius = sqrt(m / a)
# L_norm = mean(ReLU(1 - ||h||_2 / target_radius)^2)
parser.add_argument('--lambda_norm', type=float, default=1.0)

args = parser.parse_args()


def set_random_seed(seed):
    """Set RNG seeds used by training and request deterministic cuDNN behavior."""
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Make repeated runs with the same seed as reproducible as practical.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_random_seed(args.seed)

USE_EX_MODEL = args.mode in {'ex_only', 'ex_pcs'}
USE_PCS = args.mode in {'pcs_only', 'ex_pcs'}
USE_NORM = args.mode == 'norm'

# Only keep checks that are actually needed for the selected mode.
if args.mode in {'ex_only', 'ex_pcs', 'norm'}:
    if args.m is None or args.a is None:
        raise ValueError(f"--m and --a are required for --mode {args.mode}.")

if USE_EX_MODEL:
    if args.temperature_ex <= 0:
        raise ValueError("--temperature_ex must be greater than 0")

if USE_PCS:
    if args.temperature_sim <= 0:
        raise ValueError("--temperature_sim must be greater than 0")
    if args.lambda_sim < 0:
        raise ValueError("--lambda_sim must be >= 0")

NORM_TARGET_RADIUS = None

if USE_NORM:
    if args.m <= 0 or args.a <= 0:
        raise ValueError("--m and --a must be greater than 0 for --mode norm.")
    if args.lambda_norm < 0:
        raise ValueError("--lambda_norm must be >= 0")

    NORM_TARGET_RADIUS = (args.m / args.a) ** 0.5


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA available:", torch.cuda.is_available())
print("DEVICE:", DEVICE)
print("Random seed:", args.seed if args.seed is not None else "unseeded (not fixed)")

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

BATCH_SIZE = 64


# ------ Dataloader ------
class ImageFolderWithPaths(ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        filename = os.path.basename(path)
        return image, label, filename


transform_test = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

transform_train = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

trainset = ImageFolderWithPaths("./data/train", transform=transform_train)

# Use a dedicated generator for reproducible training-set shuffling when a seed is given.
train_generator = None
if args.seed is not None:
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)

trainloader = DataLoader(
    trainset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=train_generator
)

testset = ImageFolderWithPaths("./data/test", transform=transform_test)
testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)

num_classes = len(trainset.classes)
print("Number of classes:", num_classes)


# ------ Model Selection ------
if args.model == "vgg16":
    if USE_EX_MODEL:
        from model.vgg16_ex import VGG16_EX
        model = VGG16_EX(num_classes=num_classes, m=args.m, a=args.a)
    else:
        from model.vgg16_2D import VGG16_2D
        model = VGG16_2D(num_classes=num_classes)

elif args.model == "resnet50":
    if USE_EX_MODEL:
        from model.resnet50_ex import ResNet50_EX
        model = ResNet50_EX(num_classes=num_classes, m=args.m, a=args.a)
    else:
        from model.resnet50_2D import ResNet50_2D
        model = ResNet50_2D(num_classes=num_classes)

elif args.model == "efficientNetB0":
    if USE_EX_MODEL:
        from model.efficientNetB0_ex import EfficientNetB0_EX
        model = EfficientNetB0_EX(num_classes=num_classes, m=args.m, a=args.a)
    else:
        from model.efficientNetB0_2D import EfficientNetB0_2D
        model = EfficientNetB0_2D(num_classes=num_classes)

elif args.model == "vit":
    if USE_EX_MODEL:
        from model.vit_ex import ViT_EX
        model = ViT_EX(num_classes=num_classes, m=args.m, a=args.a)
    else:
        from model.vit_2D import ViT_2D
        model = ViT_2D(num_classes=num_classes)

elif args.model == "swin":
    if USE_EX_MODEL:
        from model.swin_ex import Swin_EX
        model = Swin_EX(num_classes=num_classes, m=args.m, a=args.a)
    else:
        from model.swin_2D import Swin_2D
        model = Swin_2D(num_classes=num_classes)

elif args.model == "convNext":
    if USE_EX_MODEL:
        from model.convNext_ex import ConvNeXtT_EX
        model = ConvNeXtT_EX(num_classes=num_classes, m=args.m, a=args.a)
    else:
        from model.convNext_2D import ConvNeXtT_2D
        model = ConvNeXtT_2D(num_classes=num_classes)

else:
    raise ValueError(f"Unknown model name: {args.model}")


# ------ Result Directory ------
def legacy_float(value):
    return str(float(value))


if args.mode == 'baseline':
    result_dir = os.path.join(
        RESULT_ROOT,
        f"{args.model}_2D"
    )

elif args.mode == 'ex_pcs':
    setting_name = f"m{legacy_float(args.m)}a{legacy_float(args.a)}"
    result_dir = os.path.join(
        RESULT_ROOT,
        f"{args.model}_ex",
        setting_name
    )

elif args.mode == 'ex_only':
    setting_name = f"m{legacy_float(args.m)}a{legacy_float(args.a)}"
    result_dir = os.path.join(
        RESULT_ROOT,
        f"{args.model}_ex_only",
        setting_name
    )

elif args.mode == 'pcs_only':
    setting_name = (
        f"lambda{legacy_float(args.lambda_sim)}"
        f"t{legacy_float(args.temperature_sim)}"
    )
    result_dir = os.path.join(
        RESULT_ROOT,
        f"{args.model}_pcs_only",
        setting_name
    )

elif args.mode == 'norm':
    setting_name = (
        f"m{legacy_float(args.m)}"
        f"a{legacy_float(args.a)}"
        f"lambda{legacy_float(args.lambda_norm)}"
    )
    result_dir = os.path.join(
        RESULT_ROOT,
        f"{args.model}_norm",
        setting_name
    )

else:
    raise RuntimeError(f"Unhandled mode: {args.mode}")

# Every training run has an explicit run directory.
#   --seed unseed -> unseeded/
#   --seed N      -> seedN/
run_name = "unseeded" if args.seed is None else f"seed{args.seed}"
result_dir = os.path.join(result_dir, run_name)

os.makedirs(result_dir, exist_ok=True)
print("Mode:", args.mode)
print("Result directory:", result_dir)


# ------ Init Weight Loading ------
if args.mode == 'baseline':
    # Baseline starts from the original 2D initialization.
    init_path = os.path.join(
        "initial_2d_pth",
        f"{args.model}_2d_init.pth"
    )

    if not os.path.exists(init_path):
        raise FileNotFoundError(
            f"2D init checkpoint not found: {init_path}\n"
            f"먼저 실행해야 함: python save_2d_init_pth.py "
            f"--model {args.model} --num_classes {num_classes}"
        )

else:
    # All ablation fine-tuning modes start from exactly the same
    # checkpoint obtained after conventional 2D training.
    init_path = os.path.join(
        "initial_ex_pth",
        f"{args.model}_ex_init.pth"
    )

    if not os.path.exists(init_path):
        raise FileNotFoundError(
            f"Fine-tuning init checkpoint not found: {init_path}\n"
            f"먼저 baseline 2D 학습 후 실행해야 함: "
            f"python save_ex_init_pth.py "
            f"--model {args.model} --num_classes {num_classes}"
        )

state_dict = torch.load(init_path, map_location=DEVICE)
model.load_state_dict(state_dict, strict=True)

print(f"Loaded init with strict=True from: {init_path}")

model = model.to(DEVICE)

if USE_EX_MODEL and hasattr(model, "extra_node_radius"):
    print(f"Extra-node invalid radius r = {model.extra_node_radius():.6f}")


# ------ Loss / Optimizer / Scheduler ------
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)


# ------ Save CSV ------
def save_csv(
    epoch, mode, files, l1, l2, labels,
    preds=None, preds_full=None, preds_class=None
):
    data = {
        "filename": files,
        "l1": l1,
        "l2": l2,
        "label": labels
    }

    # Protocol B primary prediction: real K-class argmax.
    if preds is not None:
        data["pred"] = preds
    # Auxiliary diagnostics retained for A/B comparison.
    if preds_full is not None:
        data["pred_full"] = preds_full
    if preds_class is not None:
        data["pred_class"] = preds_class

    df = pd.DataFrame(data)

    save_path = os.path.join(result_dir, f"{mode}_epoch_{epoch}.csv")
    df.to_csv(save_path, index=False)
    print(f"Saved: {save_path}")


# ------ PCS Loss ------
def compute_similarity_loss(model, labels, temperature_sim):
    """
    Prototype-based cosine-similarity loss.

    s_k(h_i) = cos(w_k, h_i)
    PCS = CrossEntropy([s_1/T_sim, ..., s_K/T_sim], label)

    EX models already provide get_similarity_logits(), so the original
    EX+PCS computation is preserved. For pcs_only, the conventional 2D
    models do not provide that method, so the semantic classifier weight
    is obtained directly from fc2 (VGG16) or fc (the other backbones).
    """

    # Original EX+PCS path: unchanged.
    if hasattr(model, "get_similarity_logits"):
        similarity_logits = model.get_similarity_logits(
            temperature=temperature_sim
        )

    # PCS-only path for conventional 2D models.
    else:
        h = model.vectors

        if hasattr(model, "fc2"):
            # VGG16_2D
            w = model.fc2.weight
        elif hasattr(model, "fc"):
            # ResNet50 / EfficientNet-B0 / ViT / Swin-T / ConvNeXt-T
            w = model.fc.weight
        else:
            raise AttributeError(
                "Semantic classifier layer not found. "
                "Expected model.fc2 or model.fc."
            )

        h_norm = F.normalize(h, p=2, dim=1, eps=1e-12)
        w_norm = F.normalize(w, p=2, dim=1, eps=1e-12)

        cosine_sim = torch.matmul(h_norm, w_norm.t())
        similarity_logits = cosine_sim / temperature_sim

    return F.cross_entropy(similarity_logits, labels)


# ------ Simple Feature-Norm Regularizer ------
def compute_feature_norm_loss(model, target_radius):
    """
    Simple normalized feature-norm regularizer.

    L_norm = mean(ReLU(1 - ||h_i||_2 / target_radius)^2)
    """
    h = model.vectors
    feature_norm = torch.norm(h, p=2, dim=1)

    norm_deficit = torch.relu(
        1.0 - feature_norm / target_radius
    )

    return norm_deficit.pow(2).mean()


# ------ Mode-specific Loss ------
def compute_mode_losses(model, outputs, labels):
    zero = torch.tensor(0.0, device=DEVICE)

    if args.mode == 'baseline':
        # Original conventional 2D objective: unchanged.
        ce_loss = criterion(outputs, labels)
        sim_loss = zero
        norm_loss = zero
        loss = ce_loss

    elif args.mode == 'ex_only':
        # eXtra-node classification objective only; PCS removed.
        ce_loss = criterion(outputs / args.temperature_ex, labels)
        sim_loss = zero
        norm_loss = zero
        loss = ce_loss

    elif args.mode == 'pcs_only':
        # Conventional 2D semantic CE + PCS; no eXtra-node logit.
        ce_loss = criterion(outputs, labels)
        sim_loss = compute_similarity_loss(
            model=model,
            labels=labels,
            temperature_sim=args.temperature_sim
        )
        norm_loss = zero
        loss = ce_loss + args.lambda_sim * sim_loss

    elif args.mode == 'ex_pcs':
        # Original proposed objective: unchanged.
        ce_loss = criterion(outputs / args.temperature_ex, labels)
        sim_loss = compute_similarity_loss(
            model=model,
            labels=labels,
            temperature_sim=args.temperature_sim
        )
        norm_loss = zero
        loss = ce_loss + args.lambda_sim * sim_loss

    elif args.mode == 'norm':
        # Conventional 2D semantic CE + simple feature-norm regularizer.
        ce_loss = criterion(outputs, labels)
        sim_loss = zero
        norm_loss = compute_feature_norm_loss(
            model=model,
            target_radius=NORM_TARGET_RADIUS
        )
        loss = ce_loss + args.lambda_norm * norm_loss

    else:
        raise RuntimeError(f"Unhandled mode: {args.mode}")

    return loss, ce_loss, sim_loss, norm_loss


# ------ Log File ------
log_path = os.path.join(result_dir, "log.txt")
log_file = open(log_path, "w", encoding="utf-8")

log_file.write("========== Training Config ==========\n")
log_file.write(f"Base Model: {args.model}\n")
log_file.write(f"Mode: {args.mode}\n")
log_file.write(f"Use Extra Node: {USE_EX_MODEL}\n")
log_file.write(f"Use PCS: {USE_PCS}\n")
log_file.write(f"Use Norm Regularizer: {USE_NORM}\n")
log_file.write("Prediction Protocol: B (real K-class logits for primary prediction)\n")
log_file.write("Best Epoch Metric: Class ACC\n")
log_file.write(f"Number of Classes: {num_classes}\n")
log_file.write(f"Train Samples: {len(trainset)}\n")
log_file.write(f"Test Samples: {len(testset)}\n")

# Training
log_file.write(f"Batch Size: {BATCH_SIZE}\n")
log_file.write(f"Epochs: {args.epochs}\n")
log_file.write("Optimizer: AdamW\n")
log_file.write(f"Learning Rate: {args.lr}\n")
log_file.write(f"Random Seed: {args.seed if args.seed is not None else 'unseeded (not fixed)'}\n")
log_file.write("Weight Decay: 1e-4\n")
log_file.write("Scheduler: CosineAnnealingLR\n")

# Initial weight
log_file.write(f"Init Path: {init_path}\n")

if USE_EX_MODEL:
    log_file.write(f"ExtraNode m: {float(model.m):g}\n")
    log_file.write(f"ExtraNode a: {float(model.a):g}\n")

    if hasattr(model, "extra_node_radius"):
        log_file.write(f"ExtraNode Radius sqrt(m/a): {model.extra_node_radius():.6f}\n")

    log_file.write(f"Temperature EX: {args.temperature_ex}\n")

if USE_PCS:
    log_file.write(f"Lambda Similarity: {args.lambda_sim}\n")
    log_file.write(f"Temperature Similarity: {args.temperature_sim}\n")

if USE_NORM:
    log_file.write(f"Lambda Norm: {args.lambda_norm}\n")
    log_file.write(f"Norm m: {float(args.m):g}\n")
    log_file.write(f"Norm a: {float(args.a):g}\n")
    log_file.write(f"Norm Target Radius sqrt(m/a): {NORM_TARGET_RADIUS:.6f}\n")
    log_file.write(
        "Norm Loss: mean(ReLU(1 - ||h||_2 / target_radius)^2)\n"
    )

# Device
log_file.write(f"Device: {DEVICE}\n")

if torch.cuda.is_available():
    log_file.write(f"GPU: {torch.cuda.get_device_name(0)}\n")

log_file.write("=====================================\n\n")
log_file.flush()


# ------ Training Loop ------
start_time = time.time()

# Keep the original checkpoint-selection procedure unchanged.
best_test_acc = -1.0
best_epoch = 0
best_model_path = os.path.join(result_dir, "best_model.pth")
best_train_csv_path = os.path.join(result_dir, "best_train.csv")
best_test_csv_path = os.path.join(result_dir, "best_test.csv")

for epoch in range(args.epochs):

    # =========================
    # Train
    # =========================
    model.train()

    running_total_loss = 0.0
    running_ce_loss = 0.0
    running_sim_loss = 0.0
    running_norm_loss = 0.0

    train_files = []
    train_l1 = []
    train_l2 = []
    train_labels = []
    train_preds = []
    train_preds_full = []
    train_preds_class = []

    correct_train = 0
    total_train = 0

    for images, labels, filenames in trainloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss, ce_loss, sim_loss, norm_loss = compute_mode_losses(
            model=model,
            outputs=outputs,
            labels=labels
        )

        loss.backward()
        optimizer.step()

        preds_full = torch.argmax(outputs, dim=1)
        preds_class = torch.argmax(outputs[:, :num_classes], dim=1)
        preds = preds_class  # Protocol B primary prediction

        running_total_loss += loss.item()
        running_ce_loss += ce_loss.item()
        running_sim_loss += sim_loss.item()
        running_norm_loss += norm_loss.item()

        z = model.vectors.detach().cpu()
        labels_cpu = labels.detach().cpu()
        preds_cpu = preds.detach().cpu()
        preds_full_cpu = preds_full.detach().cpu()
        preds_class_cpu = preds_class.detach().cpu()

        for i in range(len(filenames)):
            train_files.append(filenames[i])
            train_l1.append(z[i, 0].item())
            train_l2.append(z[i, 1].item())
            train_labels.append(labels_cpu[i].item())
            train_preds.append(preds_cpu[i].item())
            train_preds_full.append(preds_full_cpu[i].item())
            train_preds_class.append(preds_class_cpu[i].item())

        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)

    train_acc = correct_train / total_train
    epoch_total_loss = running_total_loss / len(trainloader)
    epoch_ce_loss = running_ce_loss / len(trainloader)
    epoch_sim_loss = running_sim_loss / len(trainloader)
    epoch_norm_loss = running_norm_loss / len(trainloader)

    if args.mode == 'baseline':
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Train Loss: {epoch_total_loss:.6f} | "
            f"Train Acc: {train_acc:.6f}\n"
        )

    elif args.mode == 'ex_only':
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Train EX CE Loss: {epoch_ce_loss:.6f} | "
            f"Train Class Acc: {train_acc:.6f}\n"
        )

    elif args.mode in {'pcs_only', 'ex_pcs'}:
        ce_name = "EX CE Loss" if args.mode == 'ex_pcs' else "CE Loss"
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Train Total Loss: {epoch_total_loss:.6f} | "
            f"Train {ce_name}: {epoch_ce_loss:.6f} | "
            f"Train Similarity Loss: {epoch_sim_loss:.6f} | "
            f"Train Class Acc: {train_acc:.6f}\n"
        )

    elif args.mode == 'norm':
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Train Total Loss: {epoch_total_loss:.6f} | "
            f"Train CE Loss: {epoch_ce_loss:.6f} | "
            f"Train Norm Loss: {epoch_norm_loss:.6f} | "
            f"Train Class Acc: {train_acc:.6f}\n"
        )

    log_file.flush()

    save_csv(
        epoch=epoch + 1,
        mode="train",
        files=train_files,
        l1=train_l1,
        l2=train_l2,
        labels=train_labels,
        preds=train_preds,
        preds_full=train_preds_full,
        preds_class=train_preds_class
    )

    # =========================
    # Test
    # =========================
    model.eval()

    test_files = []
    test_l1 = []
    test_l2 = []
    test_labels = []
    test_preds = []
    test_preds_full = []
    test_preds_class = []

    correct_test = 0
    total_test = 0

    test_total_loss = 0.0
    test_ce_loss = 0.0
    test_sim_loss = 0.0
    test_norm_loss = 0.0

    with torch.no_grad():
        for images, labels, filenames in testloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss, ce_loss, sim_loss, norm_loss = compute_mode_losses(
                model=model,
                outputs=outputs,
                labels=labels
            )

            preds_full = torch.argmax(outputs, dim=1)
            preds_class = torch.argmax(outputs[:, :num_classes], dim=1)
            preds = preds_class  # Protocol B primary prediction

            test_total_loss += loss.item()
            test_ce_loss += ce_loss.item()
            test_sim_loss += sim_loss.item()
            test_norm_loss += norm_loss.item()

            z = model.vectors.detach().cpu()
            labels_cpu = labels.detach().cpu()
            preds_cpu = preds.detach().cpu()
            preds_full_cpu = preds_full.detach().cpu()
            preds_class_cpu = preds_class.detach().cpu()

            for i in range(len(filenames)):
                test_files.append(filenames[i])
                test_l1.append(z[i, 0].item())
                test_l2.append(z[i, 1].item())
                test_labels.append(labels_cpu[i].item())
                test_preds.append(preds_cpu[i].item())
                test_preds_full.append(preds_full_cpu[i].item())
                test_preds_class.append(preds_class_cpu[i].item())

            correct_test += (preds == labels).sum().item()
            total_test += labels.size(0)

    test_acc = correct_test / total_test
    epoch_test_total_loss = test_total_loss / len(testloader)
    epoch_test_ce_loss = test_ce_loss / len(testloader)
    epoch_test_sim_loss = test_sim_loss / len(testloader)
    epoch_test_norm_loss = test_norm_loss / len(testloader)

    if args.mode == 'baseline':
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Test Loss: {epoch_test_total_loss:.6f} | "
            f"Test Acc: {test_acc:.6f}\n\n"
        )

    elif args.mode == 'ex_only':
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Test EX CE Loss: {epoch_test_ce_loss:.6f} | "
            f"Test Class Acc: {test_acc:.6f}\n\n"
        )

    elif args.mode in {'pcs_only', 'ex_pcs'}:
        ce_name = "EX CE Loss" if args.mode == 'ex_pcs' else "CE Loss"
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Test Total Loss: {epoch_test_total_loss:.6f} | "
            f"Test {ce_name}: {epoch_test_ce_loss:.6f} | "
            f"Test Similarity Loss: {epoch_test_sim_loss:.6f} | "
            f"Test Class Acc: {test_acc:.6f}\n\n"
        )

    elif args.mode == 'norm':
        log_file.write(
            f"[Epoch {epoch + 1}/{args.epochs}] "
            f"Test Total Loss: {epoch_test_total_loss:.6f} | "
            f"Test CE Loss: {epoch_test_ce_loss:.6f} | "
            f"Test Norm Loss: {epoch_test_norm_loss:.6f} | "
            f"Test Class Acc: {test_acc:.6f}\n\n"
        )

    log_file.flush()

    save_csv(
        epoch=epoch + 1,
        mode="test",
        files=test_files,
        l1=test_l1,
        l2=test_l2,
        labels=test_labels,
        preds=test_preds,
        preds_full=test_preds_full,
        preds_class=test_preds_class
    )

    # Save best model using the same criterion as the original script.
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        best_epoch = epoch + 1

        if USE_EX_MODEL:
            checkpoint = {
                "state_dict": model.state_dict(),
                "m": float(model.m),
                "a": float(model.a)
            }
            torch.save(checkpoint, best_model_path)
        else:
            torch.save(model.state_dict(), best_model_path)

    scheduler.step()


# ------ Copy Best CSV ------
best_train_src = os.path.join(result_dir, f"train_epoch_{best_epoch}.csv")
best_test_src = os.path.join(result_dir, f"test_epoch_{best_epoch}.csv")

shutil.copy(best_train_src, best_train_csv_path)
shutil.copy(best_test_src, best_test_csv_path)

log_file.write(f"Best Train CSV: {best_train_csv_path}\n")
log_file.write(f"Best Test CSV: {best_test_csv_path}\n")

log_file.write(f"Best Epoch: {best_epoch}\n")
log_file.write(f"Best Test Acc: {best_test_acc:.6f}\n")
log_file.write(f"Best model saved at: {best_model_path}\n")

end_time = time.time()
total_time = end_time - start_time
log_file.write(f"Total Training Time: {total_time:.2f} seconds\n")

log_file.close()

print("Training Finished.")
print(f"Mode: {args.mode}")
print(f"Best Epoch: {best_epoch}")
print(f"Best Test Acc: {best_test_acc:.6f}")
print(f"Best Model Path: {best_model_path}")
