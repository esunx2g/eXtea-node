import argparse
import gc
import os
import random
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from util.noise_adv import (
    pgd_attack,
    fda_attack,
    train_universal_perturbation,
    uap_attack,
    deepfool_attack,
)


# ============================================================
# robustness evaluation
#
# Original settings are included as the first point of each
# convergence series, followed by stronger optimization settings.
#
#   1) PGD convergence: steps + multi-restart
#   2) FDA convergence: more optimization steps
#   3) UAP convergence: more training epochs
#   4) DeepFool convergence: larger max_iter
#   5) Standard AutoAttack
#
# Final accuracy evaluation is TEST SET ONLY.
# The TRAIN split is loaded only to optimize the UAP, exactly as
# in the original UAP protocol.
#
# Evaluated model pair:
#   2D baseline + proposed EX+PCS
#
# Training-run policy:
#   2D baseline -> always unseeded/
#   EX+PCS      -> selected by --seed
#
# --seed selects the TRAINING checkpoint only.
# Adversarial attack randomness remains fixed by ADV_SEED = 42.
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULT_ROOT = "embedding_results"
SAVE_ROOT = "strong_adv_results"
TRAIN_ROOT = "./data/train"
TEST_ROOT = "./data/test"

ADV_SEED = 42
DEFAULT_BATCH_SIZE = 64
DEFAULT_AA_BATCH_SIZE = 32


# ============================================================
# PGD
# Original paper: eps=4/255, alpha=0.5/255, steps=3, R1
# ============================================================

PGD_EPS = 4 / 255
PGD_ALPHA = 0.5 / 255

PGD_CONFIGS = [
    {"name": "pgd_s3_r1", "steps": 3, "restarts": 1},
    {"name": "pgd_s10_r1", "steps": 10, "restarts": 1},
    {"name": "pgd_s20_r1", "steps": 20, "restarts": 1},
    {"name": "pgd_s50_r1", "steps": 50, "restarts": 1},
    {"name": "pgd_s20_r5", "steps": 20, "restarts": 5},
    {"name": "pgd_s20_r10", "steps": 20, "restarts": 10},
]


# ============================================================
# FDA
# Keep eps/alpha/objective identical to the original experiment.
# Only the number of optimization steps is increased.
# ============================================================

FDA_EPS = 4 / 255
FDA_ALPHA = 0.5 / 255
FDA_COSINE_WEIGHT = 1.0

FDA_CONFIGS = [
    {"name": "fda_s3", "steps": 3},
    {"name": "fda_s10", "steps": 10},
    {"name": "fda_s20", "steps": 20},
    {"name": "fda_s50", "steps": 50},
]


# ============================================================
# UAP
# Keep eps/alpha/random-start identical to the original experiment.
# Only the optimization duration (epochs) is increased.
# ============================================================

UAP_EPS = 8 / 255
UAP_ALPHA = 1 / 255
UAP_RANDOM_START = False

UAP_CONFIGS = [
    {"name": "uap_e5", "epochs": 5},
    {"name": "uap_e10", "epochs": 10},
    {"name": "uap_e20", "epochs": 20},
]


# ============================================================
# DeepFool
# Keep overshoot/top-k/max-RMS identical to the original experiment.
# Only max_iter is increased.
# ============================================================

DEEPFOOL_OVERSHOOT = 0.001
DEEPFOOL_TOP_K = 5
DEEPFOOL_MAX_RMS = 1 / 255

DEEPFOOL_CONFIGS = [
    {"name": "deepfool_i5", "max_iter": 5},
    {"name": "deepfool_i20", "max_iter": 20},
    {"name": "deepfool_i50", "max_iter": 50},
]


# ============================================================
# AutoAttack
# ============================================================

AUTOATTACK_EPS = 4 / 255
AUTOATTACK_NORM = "Linf"
AUTOATTACK_VERSION = "standard"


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


def parse_training_run(value):
    value = value.strip().lower()

    if value in {"unseed", "unseeded"}:
        return "unseeded"

    try:
        seed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "--seed must be 'unseed' or an integer, e.g. 42 or 2026."
        )

    if seed < 0:
        raise argparse.ArgumentTypeError("--seed must be >= 0.")

    return f"seed{seed}"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Strong_adv robustness evaluation: "
            "stronger PGD/FDA/UAP/DeepFool convergence checks + AutoAttack."
        )
    )

    parser.add_argument(
        "--seed",
        type=parse_training_run,
        dest="training_run",
        required=True,
        help=(
            "Training run for the proposed EX+PCS model. "
            "Use 'unseed' for unseeded/ or an integer such as 42 for seed42/. "
            "The 2D baseline always uses unseeded/."
        ),
    )

    parser.add_argument(
        "--result-root",
        default=RESULT_ROOT,
        help=f"Trained-model result root. Default: {RESULT_ROOT}",
    )
    parser.add_argument(
        "--save-root",
        default=SAVE_ROOT,
        help=f"Output root. Default: {SAVE_ROOT}",
    )
    parser.add_argument(
        "--train-root",
        default=TRAIN_ROOT,
        help=f"Train dataset root used only for UAP optimization. Default: {TRAIN_ROOT}",
    )
    parser.add_argument(
        "--test-root",
        default=TEST_ROOT,
        help=f"Test dataset root. Default: {TEST_ROOT}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for PGD/FDA/UAP/DeepFool evaluation. Default: {DEFAULT_BATCH_SIZE}",
    )
    parser.add_argument(
        "--autoattack-batch-size",
        type=int,
        default=DEFAULT_AA_BATCH_SIZE,
        help=(
            "Batch size used internally by AutoAttack. "
            f"Default: {DEFAULT_AA_BATCH_SIZE}"
        ),
    )

    parser.add_argument("--skip-pgd", action="store_true")
    parser.add_argument("--skip-fda", action="store_true")
    parser.add_argument("--skip-uap", action="store_true")
    parser.add_argument("--skip-deepfool", action="store_true")
    parser.add_argument("--skip-autoattack", action="store_true")

    # Each selector chooses:
    #   1) the common unseeded 2D baseline
    #   2) the EX+PCS model with the requested (m, a) and --seed run
    parser.add_argument(
        "--vgg16",
        nargs=2,
        type=float,
        metavar=("M", "A"),
        default=None,
        help="Run VGG16 baseline + EX+PCS model selected by M A.",
    )
    parser.add_argument(
        "--resnet50",
        nargs=2,
        type=float,
        metavar=("M", "A"),
        default=None,
        help="Run ResNet50 baseline + EX+PCS model selected by M A.",
    )
    parser.add_argument(
        "--efficientnetb0",
        nargs=2,
        type=float,
        metavar=("M", "A"),
        default=None,
        help="Run EfficientNet-B0 baseline + EX+PCS model selected by M A.",
    )
    parser.add_argument(
        "--vit",
        nargs=2,
        type=float,
        metavar=("M", "A"),
        default=None,
        help="Run ViT baseline + EX+PCS model selected by M A.",
    )
    parser.add_argument(
        "--swin",
        nargs=2,
        type=float,
        metavar=("M", "A"),
        default=None,
        help="Run Swin-T baseline + EX+PCS model selected by M A.",
    )
    parser.add_argument(
        "--convnext",
        nargs=2,
        type=float,
        metavar=("M", "A"),
        default=None,
        help="Run ConvNeXt-T baseline + EX+PCS model selected by M A.",
    )

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_experiment_name(name):
    return os.path.normpath(name.replace("/", os.sep).replace("\\", os.sep))


MODEL_SELECTOR_SPECS = {
    "vgg16": ("vgg16_2D", "vgg16_ex"),
    "resnet50": ("resnet50_2D", "resnet50_ex"),
    "efficientnetb0": ("efficientNetB0_2D", "efficientNetB0_ex"),
    "vit": ("vit_2D", "vit_ex"),
    "swin": ("swin_2D", "swin_ex"),
    "convnext": ("convNext_2D", "convNext_ex"),
}


def parse_ma_from_experiment_path(experiment_name):
    """
    Parse m/a from paths such as:
        convNext_ex/m200.0a0.01/unseeded
        convNext_ex/m200.0a0.01/seed42
    """
    normalized = normalize_experiment_name(experiment_name)
    parts = normalized.split(os.sep)

    for part in parts[1:]:
        match = re.fullmatch(
            r"m([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
            r"a([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
            part,
        )
        if match is not None:
            return float(match.group(1)), float(match.group(2))

    return None


def resolve_backbone_pair(
    discovered,
    selector_name,
    m_value,
    a_value,
    training_run,
):
    baseline_root, ex_root = MODEL_SELECTOR_SPECS[selector_name]

    baseline_target = os.path.join(baseline_root, "unseeded")
    baseline_matches = [
        exp
        for exp in discovered
        if normalize_experiment_name(exp)
        == normalize_experiment_name(baseline_target)
    ]

    if len(baseline_matches) != 1:
        raise RuntimeError(
            f"Expected exactly one baseline experiment '{baseline_target}', "
            f"but found {len(baseline_matches)}."
        )

    ex_matches = []
    available = []

    for exp in discovered:
        normalized = normalize_experiment_name(exp)
        parts = normalized.split(os.sep)

        if not parts or parts[0] != ex_root:
            continue

        if parts[-1].lower() != training_run.lower():
            continue

        parsed = parse_ma_from_experiment_path(exp)
        if parsed is None:
            continue

        found_m, found_a = parsed
        available.append((exp, found_m, found_a))

        if np.isclose(found_m, m_value, rtol=1e-9, atol=1e-12) and np.isclose(
            found_a,
            a_value,
            rtol=1e-9,
            atol=1e-12,
        ):
            ex_matches.append(exp)

    if len(ex_matches) != 1:
        available_text = "\n".join(
            f"    {exp}  (m={m:g}, a={a:g})"
            for exp, m, a in available
        )

        if not available_text:
            available_text = "    <none found>"

        raise RuntimeError(
            f"Could not uniquely resolve {selector_name} EX+PCS model "
            f"for m={m_value:g}, a={a_value:g}, run={training_run}. "
            f"Matches: {len(ex_matches)}\n"
            f"Available {ex_root}/{training_run} experiments:\n"
            f"{available_text}"
        )

    return [baseline_matches[0], ex_matches[0]]


def resolve_experiments_from_args(args, discovered):
    model_selections = {
        name: getattr(args, name)
        for name in MODEL_SELECTOR_SPECS
        if getattr(args, name) is not None
    }

    if not model_selections:
        raise ValueError(
            "Select at least one backbone with "
            "--vgg16/--resnet50/--efficientnetb0/--vit/--swin/--convnext."
        )

    selected = []

    for selector_name, values in model_selections.items():
        m_value, a_value = values

        selected.extend(
            resolve_backbone_pair(
                discovered=discovered,
                selector_name=selector_name,
                m_value=m_value,
                a_value=a_value,
                training_run=args.training_run,
            )
        )

    unique = []
    seen = set()

    for exp in selected:
        key = normalize_experiment_name(exp)

        if key not in seen:
            seen.add(key)
            unique.append(exp)

    return unique


def discover_experiments(result_root):
    experiments = []
    for model_dir, _, files in os.walk(result_root):
        if "best_model.pth" not in files:
            continue
        rel = os.path.relpath(model_dir, result_root)
        # Keep only the 2D baseline and proposed EX+PCS result folders.
        if get_experiment_info(rel) is None:
            continue
        experiments.append(rel)
    return sorted(experiments)


MODEL_KEYS = ("vgg16", "resnet50", "efficientNetB0", "vit", "swin", "convNext")


def get_experiment_info(experiment_name):
    """
    Supported folders:
        {model}_2D/... -> baseline
        {model}_ex/... -> proposed EX+PCS
    """
    folder_name = normalize_experiment_name(experiment_name).split(os.sep)[0]

    for model_key in MODEL_KEYS:
        mapping = {
            f"{model_key}_2D": ("baseline", f"{model_key}_2D"),
            f"{model_key}_ex": ("ex_pcs", f"{model_key}_ex"),
        }

        if folder_name in mapping:
            mode, base_model_name = mapping[folder_name]

            return {
                "model_key": model_key,
                "mode": mode,
                "base_model_name": base_model_name,
                "use_ex_model": mode == "ex_pcs",
            }

    return None


def get_base_model_name(experiment_name):
    info = get_experiment_info(experiment_name)
    return None if info is None else info["base_model_name"]


def get_ablation_mode(experiment_name):
    info = get_experiment_info(experiment_name)
    return None if info is None else info["mode"]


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


def load_trained_model(result_root, experiment_name, num_classes):
    base_model_name = get_base_model_name(experiment_name)
    if base_model_name is None:
        raise ValueError(
            f"Unsupported experiment folder: {experiment_name}. "
            "Expected *_2D or *_ex."
        )

    pth_path = os.path.join(result_root, experiment_name, "best_model.pth")
    checkpoint = torch.load(pth_path, map_location=DEVICE)

    if is_ex_model(base_model_name):
        if not isinstance(checkpoint, dict):
            raise TypeError(
                f"Expected EX checkpoint dictionary for {experiment_name}, "
                f"received {type(checkpoint).__name__}."
            )
        if "m" not in checkpoint or "a" not in checkpoint or "state_dict" not in checkpoint:
            raise KeyError(
                f"EX checkpoint must contain m, a, and state_dict: {pth_path}"
            )
        model = build_model(
            base_model_name=base_model_name,
            num_classes=num_classes,
            m=float(checkpoint["m"]),
            a=float(checkpoint["a"]),
        )
        state_dict = checkpoint["state_dict"]
    else:
        model = build_model(
            base_model_name=base_model_name,
            num_classes=num_classes,
        )
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)
    model.eval()
    return model, base_model_name, pth_path


def semantic_logits(model, normalized_images, num_classes):
    outputs = model(normalized_images)
    if not torch.is_tensor(outputs):
        raise TypeError(
            "Model forward output must be a tensor, "
            f"received {type(outputs).__name__}."
        )
    if outputs.size(-1) < num_classes:
        raise ValueError(
            f"Model returned {outputs.size(-1)} logits for {num_classes} classes."
        )
    return outputs[..., :num_classes]


class AutoAttackModel(nn.Module):
    def __init__(self, model, num_classes):
        super().__init__()
        self.model = model
        self.num_classes = num_classes

    def forward(self, x):
        return semantic_logits(
            self.model,
            normalize_transform(x),
            self.num_classes,
        )


def evaluate_clean(model, loader, num_classes):
    rows = []
    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for images, labels, filenames in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, dtype=torch.long, non_blocking=True)

            logits = semantic_logits(
                model,
                normalize_transform(images),
                num_classes,
            )
            preds = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            for filename, label, pred in zip(
                filenames,
                labels.cpu().tolist(),
                preds.cpu().tolist(),
            ):
                rows.append({
                    "filename": filename,
                    "label": int(label),
                    "pred": int(pred),
                    "correct": int(label == pred),
                })

    return correct / total, pd.DataFrame(rows)


def batch_norm_metrics(adv, clean):
    delta = adv.detach() - clean.detach()
    flat = delta.flatten(start_dim=1)

    linf = flat.abs().max(dim=1).values
    l2 = flat.norm(p=2, dim=1)
    rms = flat.pow(2).mean(dim=1).sqrt()

    return linf, l2, rms


def result_from_accumulation(rows, correct, total, linf_all, l2_all, rms_all):
    return {
        "accuracy": correct / total,
        "mean_linf": float(np.mean(linf_all)),
        "max_linf": float(np.max(linf_all)),
        "mean_l2": float(np.mean(l2_all)),
        "max_l2": float(np.max(l2_all)),
        "mean_rms": float(np.mean(rms_all)),
        "max_rms": float(np.max(rms_all)),
        "rows": pd.DataFrame(rows),
    }


def add_rows(
    rows,
    filenames,
    labels,
    preds,
    linf,
    l2,
    rms,
):
    labels_cpu = labels.cpu().tolist()
    preds_cpu = preds.cpu().tolist()
    linf_cpu = linf.cpu().tolist()
    l2_cpu = l2.cpu().tolist()
    rms_cpu = rms.cpu().tolist()

    for filename, label, pred, li, l2v, rv in zip(
        filenames,
        labels_cpu,
        preds_cpu,
        linf_cpu,
        l2_cpu,
        rms_cpu,
    ):
        rows.append({
            "filename": filename,
            "label": int(label),
            "pred": int(pred),
            "correct": int(label == pred),
            "linf": float(li),
            "l2": float(l2v),
            "rms": float(rv),
        })


def evaluate_pgd(
    model,
    loader,
    num_classes,
    steps,
    restarts,
    eps=PGD_EPS,
    alpha=PGD_ALPHA,
):
    set_seed(ADV_SEED)
    model.eval()

    rows = []
    correct = total = 0
    linf_all, l2_all, rms_all = [], [], []
    num_batches = len(loader)

    for batch_index, (images, labels, filenames) in enumerate(loader, start=1):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, dtype=torch.long, non_blocking=True)

        with torch.enable_grad():
            adv = pgd_attack(
                model=model,
                images=images,
                labels=labels,
                normalize_fn=normalize_transform,
                num_real_classes=num_classes,
                eps=eps,
                alpha=alpha,
                steps=steps,
                random_start=True,
                restarts=restarts,
            )

        with torch.no_grad():
            logits = semantic_logits(model, normalize_transform(adv), num_classes)
            preds = logits.argmax(dim=1)

        linf, l2, rms = batch_norm_metrics(adv, images)

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        linf_all.extend(linf.cpu().tolist())
        l2_all.extend(l2.cpu().tolist())
        rms_all.extend(rms.cpu().tolist())

        add_rows(rows, filenames, labels, preds, linf, l2, rms)

        print(
            f"      [PGD] batch {batch_index}/{num_batches} | "
            f"samples {total}/{len(loader.dataset)}"
        )

    return result_from_accumulation(
        rows, correct, total, linf_all, l2_all, rms_all
    )


def evaluate_fda(
    model,
    loader,
    num_classes,
    steps,
    eps=FDA_EPS,
    alpha=FDA_ALPHA,
):
    set_seed(ADV_SEED)
    model.eval()

    rows = []
    correct = total = 0
    linf_all, l2_all, rms_all = [], [], []
    num_batches = len(loader)

    for batch_index, (images, labels, filenames) in enumerate(loader, start=1):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, dtype=torch.long, non_blocking=True)

        with torch.enable_grad():
            adv = fda_attack(
                model=model,
                images=images,
                labels=labels,
                normalize_fn=normalize_transform,
                eps=eps,
                alpha=alpha,
                steps=steps,
                random_start=True,
                cosine_weight=FDA_COSINE_WEIGHT,
            )

        with torch.no_grad():
            logits = semantic_logits(model, normalize_transform(adv), num_classes)
            preds = logits.argmax(dim=1)

        linf, l2, rms = batch_norm_metrics(adv, images)

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        linf_all.extend(linf.cpu().tolist())
        l2_all.extend(l2.cpu().tolist())
        rms_all.extend(rms.cpu().tolist())

        add_rows(rows, filenames, labels, preds, linf, l2, rms)

        print(
            f"      [FDA] batch {batch_index}/{num_batches} | "
            f"samples {total}/{len(loader.dataset)}"
        )

    return result_from_accumulation(
        rows, correct, total, linf_all, l2_all, rms_all
    )


def evaluate_uap(
    model,
    trainloader,
    testloader,
    num_classes,
    epochs,
):
    # Each epoch setting is independently trained from the same initial seed.
    set_seed(ADV_SEED)
    model.eval()

    with torch.enable_grad():
        universal_delta = train_universal_perturbation(
            model=model,
            loader=trainloader,
            normalize_fn=normalize_transform,
            num_real_classes=num_classes,
            device=DEVICE,
            eps=UAP_EPS,
            alpha=UAP_ALPHA,
            epochs=epochs,
            random_start=UAP_RANDOM_START,
            progress_every=10,
        )

    rows = []
    correct = total = 0
    linf_all, l2_all, rms_all = [], [], []
    num_batches = len(testloader)

    for batch_index, (images, labels, filenames) in enumerate(testloader, start=1):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, dtype=torch.long, non_blocking=True)

        adv = uap_attack(
            images=images,
            universal_delta=universal_delta,
        )

        with torch.no_grad():
            logits = semantic_logits(model, normalize_transform(adv), num_classes)
            preds = logits.argmax(dim=1)

        linf, l2, rms = batch_norm_metrics(adv, images)

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        linf_all.extend(linf.cpu().tolist())
        l2_all.extend(l2.cpu().tolist())
        rms_all.extend(rms.cpu().tolist())

        add_rows(rows, filenames, labels, preds, linf, l2, rms)

        print(
            f"      [UAP-test] batch {batch_index}/{num_batches} | "
            f"samples {total}/{len(testloader.dataset)}"
        )

    result = result_from_accumulation(
        rows, correct, total, linf_all, l2_all, rms_all
    )
    result["delta_linf"] = float(
        universal_delta.detach().abs().max().cpu().item()
    )
    result["delta_l2"] = float(
        universal_delta.detach().flatten().norm(p=2).cpu().item()
    )
    result["delta_rms"] = float(
        universal_delta.detach().pow(2).mean().sqrt().cpu().item()
    )
    del universal_delta
    return result


def evaluate_deepfool(
    model,
    loader,
    num_classes,
    max_iter,
):
    set_seed(ADV_SEED)
    model.eval()

    rows = []
    correct = total = 0
    linf_all, l2_all, rms_all = [], [], []
    num_batches = len(loader)

    for batch_index, (images, labels, filenames) in enumerate(loader, start=1):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, dtype=torch.long, non_blocking=True)

        with torch.enable_grad():
            adv = deepfool_attack(
                model=model,
                images=images,
                labels=labels,
                normalize_fn=normalize_transform,
                num_real_classes=num_classes,
                max_iter=max_iter,
                overshoot=DEEPFOOL_OVERSHOOT,
                top_k=DEEPFOOL_TOP_K,
                max_rms=DEEPFOOL_MAX_RMS,
            )

        with torch.no_grad():
            logits = semantic_logits(model, normalize_transform(adv), num_classes)
            preds = logits.argmax(dim=1)

        linf, l2, rms = batch_norm_metrics(adv, images)

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        linf_all.extend(linf.cpu().tolist())
        l2_all.extend(l2.cpu().tolist())
        rms_all.extend(rms.cpu().tolist())

        add_rows(rows, filenames, labels, preds, linf, l2, rms)

        print(
            f"      [DeepFool] batch {batch_index}/{num_batches} | "
            f"samples {total}/{len(loader.dataset)}"
        )

    return result_from_accumulation(
        rows, correct, total, linf_all, l2_all, rms_all
    )


def load_test_tensor(loader):
    images_all = []
    labels_all = []
    filenames_all = []

    for images, labels, filenames in loader:
        images_all.append(images.cpu())
        labels_all.append(labels.cpu())
        filenames_all.extend(list(filenames))

    x_test = torch.cat(images_all, dim=0)
    y_test = torch.cat(labels_all, dim=0).long()
    return x_test, y_test, filenames_all


def evaluate_autoattack(
    model,
    num_classes,
    x_test,
    y_test,
    filenames,
    batch_size,
    AutoAttack,
):
    set_seed(ADV_SEED)
    model.eval()

    wrapped_model = AutoAttackModel(model, num_classes).to(DEVICE)
    wrapped_model.eval()

    adversary = AutoAttack(
        wrapped_model,
        norm=AUTOATTACK_NORM,
        eps=AUTOATTACK_EPS,
        version=AUTOATTACK_VERSION,
        device=DEVICE,
        seed=ADV_SEED,
        verbose=True,
    )

    x_adv = adversary.run_standard_evaluation(
        x_test,
        y_test,
        bs=batch_size,
    )

    preds_all = []
    linf_all, l2_all, rms_all = [], [], []

    for start in range(0, len(x_test), batch_size):
        end = min(start + batch_size, len(x_test))
        adv_batch = x_adv[start:end].to(DEVICE)
        clean_batch = x_test[start:end].to(DEVICE)

        with torch.no_grad():
            logits = wrapped_model(adv_batch)
            preds = logits.argmax(dim=1)

        linf, l2, rms = batch_norm_metrics(adv_batch, clean_batch)

        preds_all.extend(preds.cpu().tolist())
        linf_all.extend(linf.cpu().tolist())
        l2_all.extend(l2.cpu().tolist())
        rms_all.extend(rms.cpu().tolist())

    labels_list = y_test.tolist()
    correct = sum(int(p == y) for p, y in zip(preds_all, labels_list))
    accuracy = correct / len(labels_list)

    rows = pd.DataFrame({
        "filename": filenames,
        "label": labels_list,
        "pred": preds_all,
        "correct": [int(p == y) for p, y in zip(preds_all, labels_list)],
        "linf": linf_all,
        "l2": l2_all,
        "rms": rms_all,
    })

    return {
        "accuracy": accuracy,
        "mean_linf": float(np.mean(linf_all)),
        "max_linf": float(np.max(linf_all)),
        "mean_l2": float(np.mean(l2_all)),
        "max_l2": float(np.max(l2_all)),
        "mean_rms": float(np.mean(rms_all)),
        "max_rms": float(np.max(rms_all)),
        "rows": rows,
    }


def write_model_log(path, experiment_name, pth_path, clean_acc):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Experiment: {experiment_name}\n")
        f.write(f"Ablation Mode: {get_ablation_mode(experiment_name)}\n")
        f.write(f"Loaded PTH: {pth_path}\n")
        f.write("Final evaluation split: test only\n")
        f.write("UAP optimization split: train only\n")
        f.write(f"Adversarial seed: {ADV_SEED}\n")
        f.write("Prediction protocol: first K real semantic logits only\n")
        f.write(f"Clean accuracy: {clean_acc:.6f}\n")

        f.write("\n[PGD]\n")
        f.write("norm: Linf\n")
        f.write(f"epsilon: {PGD_EPS:.10f} (= 4/255)\n")
        f.write(f"alpha: {PGD_ALPHA:.10f} (= 0.5/255)\n")

        f.write("\n[FDA]\n")
        f.write("norm constraint: Linf\n")
        f.write(f"epsilon: {FDA_EPS:.10f} (= 4/255)\n")
        f.write(f"alpha: {FDA_ALPHA:.10f} (= 0.5/255)\n")
        f.write(f"cosine_weight: {FDA_COSINE_WEIGHT}\n")

        f.write("\n[UAP]\n")
        f.write("norm constraint: Linf\n")
        f.write(f"epsilon: {UAP_EPS:.10f} (= 8/255)\n")
        f.write(f"alpha: {UAP_ALPHA:.10f} (= 1/255)\n")
        f.write(f"random_start: {UAP_RANDOM_START}\n")

        f.write("\n[DeepFool]\n")
        f.write("search: L2-based boundary search\n")
        f.write(f"overshoot: {DEEPFOOL_OVERSHOOT}\n")
        f.write(f"top_k: {DEEPFOOL_TOP_K}\n")
        f.write(f"max_rms: {DEEPFOOL_MAX_RMS:.10f} (= 1/255)\n")

        f.write("\n[AutoAttack]\n")
        f.write(f"norm: {AUTOATTACK_NORM}\n")
        f.write(f"epsilon: {AUTOATTACK_EPS:.10f} (= 4/255)\n")
        f.write(f"version: {AUTOATTACK_VERSION}\n\n")


def append_log(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def save_global_summary(summary_rows, save_root):
    os.makedirs(save_root, exist_ok=True)
    path = os.path.join(save_root, "summary.csv")
    pd.DataFrame(summary_rows).to_csv(path, index=False)
    return path


def make_summary_row(
    experiment,
    evaluation,
    attack,
    result,
    norm,
    epsilon=np.nan,
    alpha=np.nan,
    steps=np.nan,
    restarts=np.nan,
    epochs=np.nan,
    max_iter=np.nan,
):
    return {
        "experiment": experiment,
        "ablation_mode": get_ablation_mode(experiment),
        "evaluation": evaluation,
        "attack": attack,
        "norm": norm,
        "epsilon": epsilon,
        "alpha": alpha,
        "steps": steps,
        "restarts": restarts,
        "epochs": epochs,
        "max_iter": max_iter,
        "accuracy": result["accuracy"],
        "mean_linf": result.get("mean_linf", np.nan),
        "max_linf": result.get("max_linf", np.nan),
        "mean_l2": result.get("mean_l2", np.nan),
        "max_l2": result.get("max_l2", np.nan),
        "mean_rms": result.get("mean_rms", np.nan),
        "max_rms": result.get("max_rms", np.nan),
        "uap_delta_linf": result.get("delta_linf", np.nan),
        "uap_delta_l2": result.get("delta_l2", np.nan),
        "uap_delta_rms": result.get("delta_rms", np.nan),
    }


def append_result_log(log_path, name, extra_text, result):
    append_log(
        log_path,
        (
            f"{name}: {extra_text} | "
            f"acc={result['accuracy']:.6f} | "
            f"mean_linf={result['mean_linf']:.8f} | "
            f"max_linf={result['max_linf']:.8f} | "
            f"mean_l2={result['mean_l2']:.8f} | "
            f"max_l2={result['max_l2']:.8f} | "
            f"mean_rms={result['mean_rms']:.8f} | "
            f"max_rms={result['max_rms']:.8f}"
        ),
    )


def main():
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.autoattack_batch_size < 1:
        raise ValueError("--autoattack-batch-size must be >= 1")
    discovered = discover_experiments(args.result_root)
    if not discovered:
        raise RuntimeError(
            f"No best_model.pth was found under: {args.result_root}"
        )

    experiments = resolve_experiments_from_args(args, discovered)

    print("2D baseline training run: unseeded")
    print("Proposed EX+PCS training run:", args.training_run)

    AutoAttack = None
    if not args.skip_autoattack:
        try:
            from autoattack import AutoAttack as _AutoAttack
            AutoAttack = _AutoAttack
        except ImportError as exc:
            raise ImportError(
                "AutoAttack is not importable. Install the official AutoAttack "
                "package first, or use --skip-autoattack."
            ) from exc

    set_seed(ADV_SEED)

    testset = ImageFolderWithPaths(
        args.test_root,
        transform=base_transform,
    )
    num_classes = len(testset.classes)

    testloader = DataLoader(
        testset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    trainloader = None
    if not args.skip_uap:
        trainset = ImageFolderWithPaths(
            args.train_root,
            transform=base_transform,
        )

        if trainset.classes != testset.classes:
            raise RuntimeError(
                "Train/test class ordering does not match. "
                "UAP optimization must use the same semantic class mapping."
            )

        trainloader = DataLoader(
            trainset,
            batch_size=args.batch_size,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
        )

    print("CUDA available:", torch.cuda.is_available())
    print("DEVICE:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Test samples:", len(testset))
    if trainloader is not None:
        print("UAP train samples:", len(trainloader.dataset))
    print("Number of classes:", num_classes)
    print("Experiments:", len(experiments))
    print("Selected experiments:")
    for exp in experiments:
        info = get_experiment_info(exp)
        if info is None:
            print("  ", exp, "[unsupported]")
        else:
            print(
                f"   {exp} | mode={info['mode']} | "
                f"model={info['base_model_name']}"
            )

    os.makedirs(args.save_root, exist_ok=True)

    x_test = y_test = aa_filenames = None
    if not args.skip_autoattack:
        print("\nLoading test tensors for AutoAttack...")
        x_test, y_test, aa_filenames = load_test_tensor(testloader)
        print("AutoAttack tensor shape:", tuple(x_test.shape))

    summary_rows = []

    for exp_index, experiment_name in enumerate(experiments, start=1):
        print("\n" + "=" * 78)
        print(f"[{exp_index}/{len(experiments)}] Experiment: {experiment_name}")
        print("=" * 78)

        model, base_model_name, pth_path = load_trained_model(
            result_root=args.result_root,
            experiment_name=experiment_name,
            num_classes=num_classes,
        )
        print("Base model:", base_model_name)
        print("Ablation mode:", get_ablation_mode(experiment_name))
        print("Loaded:", pth_path)

        model_save_dir = os.path.join(args.save_root, experiment_name)
        os.makedirs(model_save_dir, exist_ok=True)
        log_path = os.path.join(model_save_dir, "log.txt")

        clean_acc, clean_df = evaluate_clean(model, testloader, num_classes)
        clean_df.to_csv(
            os.path.join(model_save_dir, "clean.csv"),
            index=False,
        )
        write_model_log(
            log_path,
            experiment_name,
            pth_path,
            clean_acc,
        )

        print(f"Clean accuracy: {clean_acc:.6f}")
        clean_result = {
            "accuracy": clean_acc,
            "mean_linf": 0.0,
            "max_linf": 0.0,
            "mean_l2": 0.0,
            "max_l2": 0.0,
            "mean_rms": 0.0,
            "max_rms": 0.0,
        }
        summary_rows.append(
            make_summary_row(
                experiment_name,
                "clean",
                "clean",
                clean_result,
                norm="none",
                epsilon=0.0,
                alpha=0.0,
                steps=0,
                restarts=0,
                epochs=0,
                max_iter=0,
            )
        )

        # --------------------------------------------------------
        # PGD
        # --------------------------------------------------------
        if not args.skip_pgd:
            print("\n--- PGD convergence / restart check ---")

            for cfg in PGD_CONFIGS:
                name = cfg["name"]
                steps = cfg["steps"]
                restarts = cfg["restarts"]

                print(
                    f"\n  {name}: eps=4/255, alpha=0.5/255, "
                    f"steps={steps}, restarts={restarts}"
                )

                result = evaluate_pgd(
                    model=model,
                    loader=testloader,
                    num_classes=num_classes,
                    steps=steps,
                    restarts=restarts,
                )

                result["rows"].to_csv(
                    os.path.join(model_save_dir, f"{name}.csv"),
                    index=False,
                )

                print(
                    f"  {name} accuracy: {result['accuracy']:.6f} | "
                    f"max Linf: {result['max_linf']:.8f}"
                )

                append_result_log(
                    log_path,
                    name,
                    (
                        f"eps=4/255 | alpha=0.5/255 | "
                        f"steps={steps} | restarts={restarts}"
                    ),
                    result,
                )

                summary_rows.append(
                    make_summary_row(
                        experiment_name,
                        name,
                        "pgd",
                        result,
                        norm="Linf",
                        epsilon=PGD_EPS,
                        alpha=PGD_ALPHA,
                        steps=steps,
                        restarts=restarts,
                    )
                )
                save_global_summary(summary_rows, args.save_root)

                del result
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # --------------------------------------------------------
        # FDA
        # --------------------------------------------------------
        if not args.skip_fda:
            print("\n--- FDA step-convergence check ---")

            for cfg in FDA_CONFIGS:
                name = cfg["name"]
                steps = cfg["steps"]

                print(
                    f"\n  {name}: eps=4/255, alpha=0.5/255, steps={steps}"
                )

                result = evaluate_fda(
                    model=model,
                    loader=testloader,
                    num_classes=num_classes,
                    steps=steps,
                )

                result["rows"].to_csv(
                    os.path.join(model_save_dir, f"{name}.csv"),
                    index=False,
                )

                print(
                    f"  {name} accuracy: {result['accuracy']:.6f} | "
                    f"max Linf: {result['max_linf']:.8f}"
                )

                append_result_log(
                    log_path,
                    name,
                    (
                        f"eps=4/255 | alpha=0.5/255 | "
                        f"steps={steps} | cosine_weight={FDA_COSINE_WEIGHT}"
                    ),
                    result,
                )

                summary_rows.append(
                    make_summary_row(
                        experiment_name,
                        name,
                        "fda",
                        result,
                        norm="Linf",
                        epsilon=FDA_EPS,
                        alpha=FDA_ALPHA,
                        steps=steps,
                        restarts=1,
                    )
                )
                save_global_summary(summary_rows, args.save_root)

                del result
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # --------------------------------------------------------
        # UAP
        # --------------------------------------------------------
        if not args.skip_uap:
            print("\n--- UAP optimization-duration check ---")

            for cfg in UAP_CONFIGS:
                name = cfg["name"]
                epochs = cfg["epochs"]

                print(
                    f"\n  {name}: eps=8/255, alpha=1/255, epochs={epochs}"
                )

                result = evaluate_uap(
                    model=model,
                    trainloader=trainloader,
                    testloader=testloader,
                    num_classes=num_classes,
                    epochs=epochs,
                )

                result["rows"].to_csv(
                    os.path.join(model_save_dir, f"{name}.csv"),
                    index=False,
                )

                print(
                    f"  {name} accuracy: {result['accuracy']:.6f} | "
                    f"delta Linf: {result['delta_linf']:.8f}"
                )

                append_result_log(
                    log_path,
                    name,
                    (
                        f"eps=8/255 | alpha=1/255 | epochs={epochs} | "
                        f"delta_linf={result['delta_linf']:.8f} | "
                        f"delta_l2={result['delta_l2']:.8f} | "
                        f"delta_rms={result['delta_rms']:.8f}"
                    ),
                    result,
                )

                summary_rows.append(
                    make_summary_row(
                        experiment_name,
                        name,
                        "uap",
                        result,
                        norm="Linf",
                        epsilon=UAP_EPS,
                        alpha=UAP_ALPHA,
                        epochs=epochs,
                    )
                )
                save_global_summary(summary_rows, args.save_root)

                del result
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # --------------------------------------------------------
        # DeepFool
        # --------------------------------------------------------
        if not args.skip_deepfool:
            print("\n--- DeepFool max-iteration check ---")

            for cfg in DEEPFOOL_CONFIGS:
                name = cfg["name"]
                max_iter = cfg["max_iter"]

                print(
                    f"\n  {name}: max_iter={max_iter}, "
                    f"overshoot={DEEPFOOL_OVERSHOOT}, "
                    f"top_k={DEEPFOOL_TOP_K}, max_rms=1/255"
                )

                result = evaluate_deepfool(
                    model=model,
                    loader=testloader,
                    num_classes=num_classes,
                    max_iter=max_iter,
                )

                result["rows"].to_csv(
                    os.path.join(model_save_dir, f"{name}.csv"),
                    index=False,
                )

                print(
                    f"  {name} accuracy: {result['accuracy']:.6f} | "
                    f"max RMS: {result['max_rms']:.8f}"
                )

                append_result_log(
                    log_path,
                    name,
                    (
                        f"max_iter={max_iter} | "
                        f"overshoot={DEEPFOOL_OVERSHOOT} | "
                        f"top_k={DEEPFOOL_TOP_K} | max_rms=1/255"
                    ),
                    result,
                )

                summary_rows.append(
                    make_summary_row(
                        experiment_name,
                        name,
                        "deepfool",
                        result,
                        norm="L2-search / RMS-cap",
                        max_iter=max_iter,
                    )
                )
                save_global_summary(summary_rows, args.save_root)

                del result
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # --------------------------------------------------------
        # AutoAttack
        # --------------------------------------------------------
        if not args.skip_autoattack:
            print("\n--- AutoAttack standard evaluation ---")

            result = evaluate_autoattack(
                model=model,
                num_classes=num_classes,
                x_test=x_test,
                y_test=y_test,
                filenames=aa_filenames,
                batch_size=args.autoattack_batch_size,
                AutoAttack=AutoAttack,
            )

            result["rows"].to_csv(
                os.path.join(model_save_dir, "autoattack_standard.csv"),
                index=False,
            )

            print(
                f"AutoAttack accuracy: {result['accuracy']:.6f} | "
                f"max Linf: {result['max_linf']:.8f}"
            )

            append_result_log(
                log_path,
                "AutoAttack-standard",
                "norm=Linf | eps=4/255",
                result,
            )

            summary_rows.append(
                make_summary_row(
                    experiment_name,
                    "autoattack_standard",
                    "autoattack",
                    result,
                    norm="Linf",
                    epsilon=AUTOATTACK_EPS,
                )
            )
            save_global_summary(summary_rows, args.save_root)

            del result
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        exp_rows = [
            r for r in summary_rows
            if r["experiment"] == experiment_name
        ]
        pd.DataFrame(exp_rows).to_csv(
            os.path.join(model_save_dir, "summary.csv"),
            index=False,
        )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = save_global_summary(summary_rows, args.save_root)
    print("\nFinished.")
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
