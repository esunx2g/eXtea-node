import argparse
import os
import random
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from util.noise_adv import (
    ADV_ATTACK_CONFIG,
    apply_adversarial_attack,
    train_universal_perturbation,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULT_ROOT = "embedding_results"
SAVE_ROOT = "noise_adv_results"

ADV_ATTACKS = [
    "fgsm",
    "pgd",
    "fda",
    "uap",
    "deepfool",
]

DEFAULT_BATCH_SIZE = 64
NUM_SECTIONS = 20
ADV_SEED = 42

# eXtra-node similarity objective
LAMBDA_SIM = 1.0
TEMPERATURE_EX = 1.0
TEMPERATURE_SIM = 0.25


class ImageFolderWithPaths(ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        filename = os.path.basename(path)
        return image, label, filename


base_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

normalize_transform = transforms.Normalize(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained embedding models with adversarial examples."
    )
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
        help="Dataset split to evaluate. Default: both",
    )
    parser.add_argument(
        "--attacks",
        nargs="+",
        choices=ADV_ATTACKS,
        default=ADV_ATTACKS,
        help="Attacks to run. Default: all five attacks",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size for data loading. DeepFool is still processed image by image; UAP is trained on train batches.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help=(
            "Print attack progress every N batches. "
            "Use 0 to disable progress output. Default: 10"
        ),
    )
    parser.add_argument(
        "--result-root",
        default=RESULT_ROOT,
        help=f"Model result root. Default: {RESULT_ROOT}",
    )
    parser.add_argument(
        "--save-root",
        default=SAVE_ROOT,
        help=f"Adversarial result root. Default: {SAVE_ROOT}",
    )
    parser.add_argument(
        "--train-seeds",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Evaluate only training runs stored in seed<N> subfolders, e.g. "
            "--train-seeds 42 123 2026. If omitted, both legacy unseeded runs "
            "and all seeded runs are evaluated."
        ),
    )
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


ABLATION_MODES = ("baseline", "ex_only", "pcs_only", "ex_pcs", "norm")
MODEL_KEYS = ("vgg16", "resnet50", "efficientNetB0", "vit", "swin", "convNext")
NUMBER_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


SEED_DIR_RE = re.compile(r"^seed(-?\d+)$")


def extract_training_seed(experiment_name):
    """Return the training seed encoded by a seed<N> path component, or None."""
    for part in experiment_name.split(os.sep):
        match = SEED_DIR_RE.fullmatch(part)
        if match:
            return int(match.group(1))
    return None


def parse_experiment_folder(folder_name):
    """Map embedding_trainNtest result folders to architecture + ablation mode."""
    for model_key in MODEL_KEYS:
        mapping = {
            f"{model_key}_2D": "baseline",
            f"{model_key}_ex_only": "ex_only",
            f"{model_key}_pcs_only": "pcs_only",
            f"{model_key}_ex": "ex_pcs",
            f"{model_key}_norm": "norm",
        }
        if folder_name in mapping:
            mode = mapping[folder_name]
            use_ex_model = mode in {"ex_only", "ex_pcs"}
            base_model_name = f"{model_key}_{'ex' if use_ex_model else '2D'}"
            return {
                "model_key": model_key,
                "mode": mode,
                "use_ex_model": use_ex_model,
                "base_model_name": base_model_name,
            }
    return None


def is_ex_model(base_model_name):
    return base_model_name.endswith("_ex")


def build_model(base_model_name, num_classes, m=None, a=None):
    if base_model_name == "vgg16_2D":
        from model.vgg16_2D import VGG16_2D
        return VGG16_2D(num_classes=num_classes)

    if base_model_name == "vgg16_ex":
        from model.vgg16_ex import VGG16_EX
        return VGG16_EX(num_classes=num_classes, m=m, a=a)

    if base_model_name == "resnet50_2D":
        from model.resnet50_2D import ResNet50_2D
        return ResNet50_2D(num_classes=num_classes)

    if base_model_name == "resnet50_ex":
        from model.resnet50_ex import ResNet50_EX
        return ResNet50_EX(num_classes=num_classes, m=m, a=a)

    if base_model_name == "efficientNetB0_2D":
        from model.efficientNetB0_2D import EfficientNetB0_2D
        return EfficientNetB0_2D(num_classes=num_classes)

    if base_model_name == "efficientNetB0_ex":
        from model.efficientNetB0_ex import EfficientNetB0_EX
        return EfficientNetB0_EX(num_classes=num_classes, m=m, a=a)

    if base_model_name == "vit_2D":
        from model.vit_2D import ViT_2D
        return ViT_2D(num_classes=num_classes)

    if base_model_name == "vit_ex":
        from model.vit_ex import ViT_EX
        return ViT_EX(num_classes=num_classes, m=m, a=a)

    if base_model_name == "swin_2D":
        from model.swin_2D import Swin_2D
        return Swin_2D(num_classes=num_classes)

    if base_model_name == "swin_ex":
        from model.swin_ex import Swin_EX
        return Swin_EX(num_classes=num_classes, m=m, a=a)

    if base_model_name == "convNext_2D":
        from model.convNext_2D import ConvNeXtT_2D
        return ConvNeXtT_2D(num_classes=num_classes)

    if base_model_name == "convNext_ex":
        from model.convNext_ex import ConvNeXtT_EX
        return ConvNeXtT_EX(num_classes=num_classes, m=m, a=a)

    raise ValueError(f"Unknown base model name: {base_model_name}")


def load_eval_config(model_dir, experiment_name, mode, checkpoint):
    """Recover training-time hyperparameters from log.txt, checkpoint, or folder name."""
    config = {
        "temperature_ex": TEMPERATURE_EX,
        "lambda_sim": LAMBDA_SIM,
        "temperature_sim": TEMPERATURE_SIM,
        "lambda_norm": 1.0,
        "m": None,
        "a": None,
        "norm_target_radius": None,
    }

    log_path = os.path.join(model_dir, "log.txt")
    if os.path.exists(log_path):
        key_map = {
            "Temperature EX": "temperature_ex",
            "Lambda Similarity": "lambda_sim",
            "Temperature Similarity": "temperature_sim",
            "Lambda Norm": "lambda_norm",
            "Norm m": "m",
            "Norm a": "a",
            "ExtraNode m": "m",
            "ExtraNode a": "a",
        }
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                for prefix, key in key_map.items():
                    marker = prefix + ":"
                    if line.startswith(marker):
                        try:
                            config[key] = float(line.split(":", 1)[1].strip())
                        except ValueError:
                            pass

    if mode in {"ex_only", "ex_pcs"} and isinstance(checkpoint, dict):
        if "m" in checkpoint:
            config["m"] = float(checkpoint["m"])
        if "a" in checkpoint:
            config["a"] = float(checkpoint["a"])

    ma_match = re.search(rf"m({NUMBER_RE})a({NUMBER_RE})", experiment_name)
    if ma_match:
        if config["m"] is None:
            config["m"] = float(ma_match.group(1))
        if config["a"] is None:
            config["a"] = float(ma_match.group(2))

    pcs_match = re.search(rf"lambda({NUMBER_RE})t({NUMBER_RE})", experiment_name)
    if mode == "pcs_only" and pcs_match:
        config["lambda_sim"] = float(pcs_match.group(1))
        config["temperature_sim"] = float(pcs_match.group(2))

    if mode == "norm":
        norm_match = re.search(rf"lambda({NUMBER_RE})", experiment_name)
        if norm_match:
            config["lambda_norm"] = float(norm_match.group(1))

        if config["m"] is None or config["a"] is None:
            raise ValueError(
                f"Could not recover m/a for norm experiment: {experiment_name}"
            )
        if config["m"] <= 0 or config["a"] <= 0:
            raise ValueError(f"Invalid norm m/a for experiment: {experiment_name}")
        config["norm_target_radius"] = (config["m"] / config["a"]) ** 0.5

    if mode in {"ex_only", "ex_pcs"}:
        if config["m"] is None or config["a"] is None:
            raise ValueError(
                f"Could not recover eXtra-node m/a for experiment: {experiment_name}"
            )

    return config


def compute_similarity_loss(model, labels, temperature_sim):
    """PCS loss for either eXtra-node or conventional 2D models."""
    if hasattr(model, "get_similarity_logits"):
        similarity_logits = model.get_similarity_logits(temperature=temperature_sim)
    else:
        if model.vectors is None:
            raise RuntimeError("model.vectors is None. forward() must be called first.")

        h = model.vectors
        if hasattr(model, "fc2"):
            w = model.fc2.weight
        elif hasattr(model, "fc"):
            w = model.fc.weight
        else:
            raise AttributeError("Semantic classifier layer not found (expected fc2 or fc).")

        h_norm = F.normalize(h, p=2, dim=1, eps=1e-12)
        w_norm = F.normalize(w, p=2, dim=1, eps=1e-12)
        cosine_sim = torch.matmul(h_norm, w_norm.t())
        similarity_logits = cosine_sim / temperature_sim

    return F.cross_entropy(similarity_logits, labels)


def compute_feature_norm_loss(model, target_radius):
    h = model.vectors
    feature_norm = torch.norm(h, p=2, dim=1)
    norm_deficit = torch.relu(1.0 - feature_norm / target_radius)
    return norm_deficit.pow(2).mean()


def compute_eval_loss(model, outputs, labels, mode, criterion, eval_config):
    zero = torch.tensor(0.0, device=DEVICE)

    if mode == "baseline":
        ce_loss = criterion(outputs, labels)
        sim_loss = zero
        norm_loss = zero
        total_loss = ce_loss

    elif mode == "ex_only":
        ce_loss = criterion(outputs / eval_config["temperature_ex"], labels)
        sim_loss = zero
        norm_loss = zero
        total_loss = ce_loss

    elif mode == "pcs_only":
        ce_loss = criterion(outputs, labels)
        sim_loss = compute_similarity_loss(
            model=model,
            labels=labels,
            temperature_sim=eval_config["temperature_sim"],
        )
        norm_loss = zero
        total_loss = ce_loss + eval_config["lambda_sim"] * sim_loss

    elif mode == "ex_pcs":
        ce_loss = criterion(outputs / eval_config["temperature_ex"], labels)
        sim_loss = compute_similarity_loss(
            model=model,
            labels=labels,
            temperature_sim=eval_config["temperature_sim"],
        )
        norm_loss = zero
        total_loss = ce_loss + eval_config["lambda_sim"] * sim_loss

    elif mode == "norm":
        ce_loss = criterion(outputs, labels)
        sim_loss = zero
        norm_loss = compute_feature_norm_loss(
            model=model,
            target_radius=eval_config["norm_target_radius"],
        )
        total_loss = ce_loss + eval_config["lambda_norm"] * norm_loss

    else:
        raise ValueError(f"Unknown ablation mode: {mode}")

    return total_loss, ce_loss, sim_loss, norm_loss


def make_adversarial_batch(
    images,
    labels,
    attack_name,
    model,
    num_classes,
    universal_delta=None,
):
    images = images.to(DEVICE, non_blocking=True)
    labels = labels.to(DEVICE, non_blocking=True)

    with torch.enable_grad():
        attack_overrides = {}
        if attack_name == "uap":
            attack_overrides["universal_delta"] = universal_delta

        adversarial_images = apply_adversarial_attack(
            images=images,
            attack_name=attack_name,
            model=model,
            labels=labels,
            normalize_fn=normalize_transform,
            num_real_classes=num_classes,
            **attack_overrides,
        )

    return normalize_transform(adversarial_images.detach())


def assign_sections(radius_values, num_sections=20):
    radius_values = np.asarray(radius_values, dtype=np.float64)
    r_max = float(radius_values.max())

    if np.isclose(r_max, 0.0):
        sections = np.ones(len(radius_values), dtype=int)
        starts = np.zeros(len(radius_values), dtype=np.float64)
        ends = np.zeros(len(radius_values), dtype=np.float64)
        return sections, starts, ends, r_max

    bins = np.linspace(0.0, r_max, num_sections + 1, dtype=np.float64)

    idx = np.asarray(
        pd.cut(
            radius_values,
            bins=bins,
            labels=False,
            include_lowest=True,
        ),
        dtype=float,
    )

    idx = np.where(np.isnan(idx), num_sections - 1, idx).astype(int)
    idx = np.clip(idx, 0, num_sections - 1)

    sections = idx + 1
    starts = bins[idx]
    ends = bins[idx + 1]

    return sections, starts, ends, r_max


def load_clean_sections(csv_path):
    clean_df = pd.read_csv(csv_path)

    clean_radius = np.sqrt(
        clean_df["l1"].to_numpy() ** 2
        + clean_df["l2"].to_numpy() ** 2
    )

    sections, starts, ends, r_max = assign_sections(
        clean_radius,
        NUM_SECTIONS,
    )

    clean_df["scale_section"] = sections
    clean_df["scale_start"] = starts
    clean_df["scale_end"] = ends

    keep_cols = [
        "label",
        "filename",
        "scale_section",
        "scale_start",
        "scale_end",
    ]

    return clean_df[keep_cols].copy(), r_max


def run_adversarial_inference(
    model,
    loader,
    attack_name,
    criterion,
    mode,
    eval_config,
    clean_section_df,
    num_classes,
    universal_delta=None,
    progress_every=10,
    split_key="data",
):
    rows = []

    total_loss = 0.0
    total_ce_loss = 0.0
    total_sim_loss = 0.0
    total_norm_loss = 0.0
    total_samples = 0
    correct = 0

    set_seed(ADV_SEED)

    num_batches = len(loader)
    dataset_size = len(loader.dataset)

    for batch_index, (images, labels, filenames) in enumerate(loader, start=1):
        labels = labels.to(DEVICE, non_blocking=True)

        adversarial_batch = make_adversarial_batch(
            images=images,
            labels=labels,
            attack_name=attack_name,
            model=model,
            num_classes=num_classes,
            universal_delta=universal_delta,
        )

        with torch.no_grad():
            outputs = model(adversarial_batch)
            preds_full = torch.argmax(outputs, dim=1)
            preds_class = torch.argmax(outputs[:, :num_classes], dim=1)
            preds = preds_class  # Protocol B primary prediction

            loss, ce_loss, sim_loss, norm_loss = compute_eval_loss(
                model=model,
                outputs=outputs,
                labels=labels,
                mode=mode,
                criterion=criterion,
                eval_config=eval_config,
            )

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_ce_loss += ce_loss.item() * batch_size
            total_sim_loss += sim_loss.item() * batch_size
            total_norm_loss += norm_loss.item() * batch_size
            total_samples += batch_size
            correct += (preds == labels).sum().item()

            z = model.vectors.detach().cpu().numpy()
            labels_cpu = labels.detach().cpu().numpy()
            preds_cpu = preds.detach().cpu().numpy()
            preds_full_cpu = preds_full.detach().cpu().numpy()
            preds_class_cpu = preds_class.detach().cpu().numpy()

        for i, filename in enumerate(filenames):
            rows.append({
                "filename": filename,
                "l1": float(z[i, 0]),
                "l2": float(z[i, 1]),
                "label": int(labels_cpu[i]),
                "pred": int(preds_cpu[i]),
                "pred_full": int(preds_full_cpu[i]),
                "pred_class": int(preds_class_cpu[i]),
            })

        should_report = (
            progress_every > 0
            and (
                batch_index == 1
                or batch_index % progress_every == 0
                or batch_index == num_batches
            )
        )
        if should_report:
            print(
                f"  [{split_key}] {attack_name}: "
                f"batch {batch_index}/{num_batches} | "
                f"samples {total_samples}/{dataset_size}"
            )

    if total_samples == 0:
        raise RuntimeError("The selected data loader contains no samples.")

    df = pd.DataFrame(rows)
    df = df.merge(
        clean_section_df,
        on=["label", "filename"],
        how="left",
        validate="many_to_one",
    )

    if df["scale_section"].isna().any():
        missing = int(df["scale_section"].isna().sum())
        raise RuntimeError(
            f"{missing} adversarial rows could not be matched to clean sections."
        )

    avg_loss = total_loss / total_samples
    avg_ce_loss = total_ce_loss / total_samples
    avg_sim_loss = total_sim_loss / total_samples
    avg_norm_loss = total_norm_loss / total_samples
    acc = correct / total_samples

    section_logs = []

    for sec in range(1, NUM_SECTIONS + 1):
        sec_df = df[df["scale_section"] == sec]
        sec_total = len(sec_df)

        if sec_total > 0:
            sec_correct = int((sec_df["label"] == sec_df["pred"]).sum())
            sec_acc = sec_correct / sec_total
            sec_start = float(sec_df["scale_start"].iloc[0])
            sec_end = float(sec_df["scale_end"].iloc[0])
        else:
            sec_correct = 0
            sec_acc = None
            sec_start = None
            sec_end = None

        section_logs.append(
            (sec, sec_start, sec_end, sec_total, sec_correct, sec_acc)
        )

    return df, avg_loss, avg_ce_loss, avg_sim_loss, avg_norm_loss, acc, section_logs


def get_selected_splits(split_name, trainloader, testloader):
    if split_name == "train":
        return [("Train", trainloader, "train")]

    if split_name == "test":
        return [("Test", testloader, "test")]

    return [
        ("Train", trainloader, "train"),
        ("Test", testloader, "test"),
    ]


def write_attack_config(log_file, attack_name):
    config_text = ", ".join(
        f"{key}={value}" for key, value in ADV_ATTACK_CONFIG[attack_name].items()
    )
    log_file.write(f"Attack Config [{attack_name}]: {config_text}\n")


def main():
    args = parse_args()

    if args.progress_every < 0:
        raise ValueError("--progress-every must be >= 0")

    # Always preserve the benchmark order regardless of CLI argument order.
    args.attacks = [name for name in ADV_ATTACKS if name in args.attacks]

    trainset = ImageFolderWithPaths("./data/train", transform=base_transform)
    testset = ImageFolderWithPaths("./data/test", transform=base_transform)

    trainloader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    testloader = DataLoader(
        testset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    num_classes = len(trainset.classes)
    os.makedirs(args.save_root, exist_ok=True)

    print("CUDA available:", torch.cuda.is_available())
    print("DEVICE:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Number of classes:", num_classes)
    print("Adversarial seed:", ADV_SEED)
    print("Selected attacks:", ", ".join(args.attacks))
    print("Selected split:", args.split)
    if args.train_seeds is None:
        print("Training seed filter: all runs (legacy + seeded)")
    else:
        print("Training seed filter:", args.train_seeds)

    selected_splits = get_selected_splits(args.split, trainloader, testloader)

    for model_dir, _, files in os.walk(args.result_root):
        if "best_model.pth" not in files:
            continue

        experiment_name = os.path.relpath(model_dir, args.result_root)
        training_seed = extract_training_seed(experiment_name)

        if args.train_seeds is not None:
            if training_seed is None or training_seed not in args.train_seeds:
                continue

        model_folder_name = experiment_name.split(os.sep)[0]
        experiment_info = parse_experiment_folder(model_folder_name)

        if experiment_info is None:
            print("Skip unknown result folder:", experiment_name)
            continue

        mode = experiment_info["mode"]
        base_model_name = experiment_info["base_model_name"]

        pth_path = os.path.join(model_dir, "best_model.pth")
        train_clean_csv = os.path.join(model_dir, "best_train.csv")
        test_clean_csv = os.path.join(model_dir, "best_test.csv")

        required_clean_csvs = []
        if args.split in ("train", "both"):
            required_clean_csvs.append(train_clean_csv)
        if args.split in ("test", "both"):
            required_clean_csvs.append(test_clean_csv)

        if any(not os.path.exists(path) for path in required_clean_csvs):
            print("No required clean csv files:", experiment_name)
            continue

        print("\nTesting experiment:", experiment_name)
        print("Base model:", base_model_name)
        print("Ablation mode:", mode)
        print("Training seed:", training_seed if training_seed is not None else "legacy/unseeded")

        # Mirror the full embedding_results relative path, including seed<N>.
        save_model_root = os.path.join(args.save_root, experiment_name)
        os.makedirs(save_model_root, exist_ok=True)

        checkpoint = torch.load(pth_path, map_location=DEVICE)
        eval_config = load_eval_config(
            model_dir=model_dir,
            experiment_name=experiment_name,
            mode=mode,
            checkpoint=checkpoint,
        )

        if experiment_info["use_ex_model"]:
            model = build_model(
                base_model_name=base_model_name,
                num_classes=num_classes,
                m=eval_config["m"],
                a=eval_config["a"],
            )
            state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        else:
            model = build_model(
                base_model_name=base_model_name,
                num_classes=num_classes,
            )
            state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

        model.load_state_dict(state_dict, strict=True)
        model = model.to(DEVICE)
        model.eval()

        criterion = nn.CrossEntropyLoss()

        clean_section_data = {}
        clean_radius_max = {}

        if args.split in ("train", "both"):
            clean_section_data["train"], clean_radius_max["train"] = (
                load_clean_sections(train_clean_csv)
            )

        if args.split in ("test", "both"):
            clean_section_data["test"], clean_radius_max["test"] = (
                load_clean_sections(test_clean_csv)
            )

        log_path = os.path.join(save_model_root, "log.txt")

        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write(f"Experiment Folder: {experiment_name}\n")
            log_file.write(f"Base Model: {base_model_name}\n")
            log_file.write(f"Ablation Mode: {mode}\n")
            log_file.write(
                f"Training Seed: {training_seed if training_seed is not None else 'legacy/unseeded'}\n"
            )
            log_file.write(f"Device: {DEVICE}\n")
            log_file.write(f"Loaded PTH: {pth_path}\n")
            log_file.write(f"Use Extra Node: {experiment_info['use_ex_model']}\n")
            log_file.write(f"Lambda Similarity: {eval_config['lambda_sim']}\n")
            log_file.write(f"Temperature EX: {eval_config['temperature_ex']}\n")
            log_file.write(f"Temperature Similarity: {eval_config['temperature_sim']}\n")
            if mode == "norm":
                log_file.write(f"Lambda Norm: {eval_config['lambda_norm']}\n")
                log_file.write(f"Norm m: {eval_config['m']}\n")
                log_file.write(f"Norm a: {eval_config['a']}\n")
                log_file.write(f"Norm Target Radius: {eval_config['norm_target_radius']:.6f}\n")
            log_file.write(f"Adversarial Seed: {ADV_SEED}\n")
            log_file.write("Attack Setting: untargeted adversarial evaluation\n")
            log_file.write("Prediction Protocol: B (real K-class logits)\n")
            log_file.write("Attack Logit Protocol: B for FGSM/PGD/UAP/DeepFool; FDA is feature-based\n")
            log_file.write(
                "FDA: untargeted final-embedding disruption using model.vectors\n"
            )
            if "uap" in args.attacks:
                log_file.write(
                    "UAP: one train-set-learned universal L-infinity perturbation; "
                    "optimization uses real-class logits\n"
                )
            log_file.write("Input Range: [0, 1] before ImageNet normalization\n")

            for attack_name in args.attacks:
                write_attack_config(log_file, attack_name)

            if experiment_info["use_ex_model"]:
                log_file.write(f"ExtraNode m: {float(model.m):g}\n")
                log_file.write(f"ExtraNode a: {float(model.a):g}\n")

            if experiment_info["use_ex_model"] and hasattr(model, "extra_node_radius"):
                log_file.write(
                    f"Extra-node invalid radius r: "
                    f"{model.extra_node_radius():.6f}\n"
                )

            log_file.write(
                "Section Criterion: clean embedding radius from "
                "embedding_results csv\n\n"
            )

            for _, _, split_key in selected_splits:
                log_file.write(
                    f"{split_key.capitalize()} Clean Distance Summary: "
                    f"min=0.000000 | "
                    f"max={clean_radius_max[split_key]:.6f} | "
                    f"num_sections={NUM_SECTIONS}\n"
                )

            log_file.write("\n")

            for attack_name in args.attacks:
                print(" Attack:", attack_name)

                universal_delta = None
                if attack_name == "uap":
                    set_seed(ADV_SEED)
                    universal_delta = train_universal_perturbation(
                        model=model,
                        loader=trainloader,
                        normalize_fn=normalize_transform,
                        num_real_classes=num_classes,
                        device=DEVICE,
                        progress_every=args.progress_every,
                        **ADV_ATTACK_CONFIG["uap"],
                    )

                for split_display, loader, split_key in selected_splits:
                    save_dir = os.path.join(save_model_root, split_key)
                    os.makedirs(save_dir, exist_ok=True)

                    (
                        df,
                        loss,
                        ce_loss,
                        sim_loss,
                        norm_loss,
                        acc,
                        section_logs,
                    ) = run_adversarial_inference(
                        model=model,
                        loader=loader,
                        attack_name=attack_name,
                        criterion=criterion,
                        mode=mode,
                        eval_config=eval_config,
                        clean_section_df=clean_section_data[split_key],
                        num_classes=num_classes,
                        universal_delta=universal_delta,
                        progress_every=args.progress_every,
                        split_key=split_key,
                    )

                    csv_path = os.path.join(save_dir, f"{attack_name}.csv")
                    df.to_csv(csv_path, index=False)

                    if mode in {"pcs_only", "ex_pcs"}:
                        log_file.write(
                            f"[Attack: {attack_name}] {split_display} Total Loss: {loss:.6f} | "
                            f"{split_display} CE Loss: {ce_loss:.6f} | "
                            f"{split_display} Similarity Loss: {sim_loss:.6f} | "
                            f"{split_display} Acc: {acc:.6f}\n"
                        )
                    elif mode == "norm":
                        log_file.write(
                            f"[Attack: {attack_name}] {split_display} Total Loss: {loss:.6f} | "
                            f"{split_display} CE Loss: {ce_loss:.6f} | "
                            f"{split_display} Norm Loss: {norm_loss:.6f} | "
                            f"{split_display} Acc: {acc:.6f}\n"
                        )
                    else:
                        log_file.write(
                            f"[Attack: {attack_name}] {split_display} Loss: {loss:.6f} | "
                            f"{split_display} Acc: {acc:.6f}\n"
                        )

                    for (
                        sec,
                        sec_start,
                        sec_end,
                        sec_total,
                        sec_correct,
                        sec_acc,
                    ) in section_logs:
                        if sec_acc is None:
                            log_file.write(
                                f"  {split_display} Clean Section {sec}: "
                                f"d_range=None | total=0 | correct=0 | acc=None\n"
                            )
                        else:
                            log_file.write(
                                f"  {split_display} Clean Section {sec}: "
                                f"d_range=[{sec_start:.6f}, {sec_end:.6f}] | "
                                f"total={sec_total} | "
                                f"correct={sec_correct} | "
                                f"acc={sec_acc:.6f}\n"
                            )

                    log_file.write("\n")
                    log_file.flush()

                    if mode in {"pcs_only", "ex_pcs"}:
                        print(
                            f"[{split_key}] {attack_name} total_loss: {loss:.6f} | "
                            f"ce: {ce_loss:.6f} | sim: {sim_loss:.6f} | acc: {acc:.6f}"
                        )
                    elif mode == "norm":
                        print(
                            f"[{split_key}] {attack_name} total_loss: {loss:.6f} | "
                            f"ce: {ce_loss:.6f} | norm: {norm_loss:.6f} | acc: {acc:.6f}"
                        )
                    else:
                        print(
                            f"[{split_key}] {attack_name} loss: {loss:.6f} | acc: {acc:.6f}"
                        )

    print("\nAdversarial testing finished.")


if __name__ == "__main__":
    main()