from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================
SELECTED_MA = {
    "vgg16": {"m": 800, "a": 0.001},
    "resnet50": {"m": 100, "a": 0.001},
    "efficientNetB0": {"m": 120, "a": 0.001},
    "vit": {"m": 10, "a": 0.01},
    "swin": {"m": 90, "a": 0.001},
    "convNext": {"m": 200, "a": 0.01},
}

DISPLAY_NAMES = {
    "vgg16": "VGG16",
    "resnet50": "ResNet50",
    "efficientNetB0": "EfficientNet-B0",
    "vit": "ViT",
    "swin": "Swin-T",
    "convNext": "ConvNeXt-T",
}

ADV_ATTACKS = ["fgsm", "pgd", "fda", "uap", "deepfool"]
ADV_DISPLAY = {
    "fgsm": "FGSM",
    "pgd": "PGD",
    "fda": "FDA",
    "uap": "UAP",
    "deepfool": "DeepFool",
}

CLASS_NAMES = {
    0: "bear", 1: "cat", 2: "dog", 3: "elephant", 4: "lion",
    5: "monkey", 6: "panda", 7: "shark", 8: "tiger", 9: "zebra",
}

CLASS_COLORS = {
    0: "#e41a1c", 1: "#377eb8", 2: "#4daf4a", 3: "#984ea3", 4: "#ff7f00",
    5: "#ffff33", 6: "#a65628", 7: "#f781bf", 8: "#999999", 9: "#17becf",
}

METHODS = ["2D", "Norm", "eXtra only", "PCS only", "eXtra+PCS"]

METHOD_SLUGS = {
    "2D": "2d",
    "Norm": "norm",
    "eXtra only": "extra_only",
    "PCS only": "pcs_only",
    "eXtra+PCS": "extra_pcs",
}

METHOD_COLORS = {
    "2D": "#4C78A8",
    "Norm": "#54A24B",
    "eXtra only": "#E45756",
    "PCS only": "#B279A2",
    "eXtra+PCS": "#F58518",
}

SELECTED_LAMBDA_SIM = 1.0
SELECTED_TEMPERATURE_SIM = 0.25
SELECTED_LAMBDA_NORM = 1.0
EPS = 1e-8


# ============================================================
# CLI / path helpers
# ============================================================
def parse_training_run(value: str) -> str:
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
            "Ablation analysis for 2D / Norm / eXtra-only / "
            "PCS-only / eXtra+PCS. No multi-seed statistics are performed."
        )
    )
    parser.add_argument(
        "--seed",
        type=parse_training_run,
        dest="training_run",
        required=True,
        help=(
            "Training run to analyze. Use 'unseed' for unseeded/ "
            "or an integer such as 42 for seed42/. "
            "The 2D baseline always uses unseeded/."
        ),
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root containing embedding_results/ and noise_adv_results/.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
        help="Split used for quantitative analysis. Feature-space figures always use train.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Default: <project-root>/paper_results/ablation",
    )
    parser.add_argument(
        "--figure-format",
        choices=["pdf", "png", "both"],
        default="png",
    )
    return parser.parse_args()


def auto_project_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "embedding_results").is_dir():
            raise FileNotFoundError(f"embedding_results/ not found under: {root}")
        return root

    script_dir = Path(__file__).resolve().parent
    for candidate in (script_dir, script_dir.parent, Path.cwd().resolve()):
        if (candidate / "embedding_results").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not auto-detect project root. Use --project-root <path>."
    )


def read_csv_required(path: Path, required: Iterable[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return df


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_2d_classifier(path: Path) -> Optional[Dict]:
    ckpt = load_checkpoint(path)
    if not isinstance(ckpt, dict):
        return None

    state = ckpt
    for key in ("model_state_dict", "state_dict"):
        if isinstance(ckpt.get(key), dict):
            state = ckpt[key]
            break

    suffixes = ["fc.weight", "fc2.weight", "classifier.weight", "head.weight"]
    candidates = []

    for key, weight in state.items():
        if not isinstance(weight, torch.Tensor) or not key.endswith("weight"):
            continue
        if weight.ndim != 2 or weight.shape[1] != 2:
            continue

        bias = state.get(key[:-6] + "bias")
        if not isinstance(bias, torch.Tensor) or bias.shape != (weight.shape[0],):
            continue

        priority = next(
            (i for i, suffix in enumerate(suffixes) if key.lower().endswith(suffix)),
            99,
        )
        candidates.append((priority, key, weight, bias))

    if not candidates:
        print(f"[WARN] 2D classifier not found: {path}")
        return None

    _, key, weight, bias = sorted(candidates, key=lambda x: (x[0], x[1]))[0]
    return {
        "weight": weight.detach().cpu().numpy().astype(np.float64),
        "bias": bias.detach().cpu().numpy().astype(np.float64),
        "num_classes": int(weight.shape[0]),
        "weight_key": key,
    }


# ============================================================
# Resolve the single-run ablation folders
# ============================================================
def _parse_float_pattern(text: str, pattern: str) -> Optional[Tuple[float, ...]]:
    match = re.fullmatch(pattern, text)
    if match is None:
        return None
    return tuple(float(x) for x in match.groups())


def _require_run_dir(config_dir: Path, run_name: str) -> Path:
    run_dir = config_dir / run_name

    required = [
        run_dir / "best_model.pth",
        run_dir / "best_train.csv",
        run_dir / "best_test.csv",
    ]

    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Run result is incomplete: {run_dir}\nMissing:\n  "
            + "\n  ".join(missing)
        )

    return run_dir


def find_selected_ma_experiment(
    embed_root: Path,
    folder_name: str,
    target_m: float,
    target_a: float,
) -> Path:
    root = embed_root / folder_name
    if not root.exists():
        raise FileNotFoundError(f"Experiment folder not found: {root}")

    pattern = (
        r"m([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"a([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    )

    matches = []
    available = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        parsed = _parse_float_pattern(child.name, pattern)
        if parsed is None:
            continue
        m, a = parsed
        available.append((child.name, m, a))
        if np.isclose(m, target_m, rtol=1e-9, atol=1e-12) and np.isclose(
            a, target_a, rtol=1e-9, atol=1e-12
        ):
            matches.append(child)

    if len(matches) != 1:
        text = "\n".join(
            f"  - {name}: m={m:g}, a={a:g}" for name, m, a in available
        ) or "  (none)"
        raise RuntimeError(
            f"Could not uniquely resolve {folder_name}: "
            f"m={target_m:g}, a={target_a:g}. Matches={len(matches)}\n"
            f"Available configs:\n{text}"
        )

    return matches[0]


def find_selected_pcs_experiment(
    embed_root: Path,
    model_key: str,
    target_lambda: float,
    target_temperature: float,
) -> Path:
    root = embed_root / f"{model_key}_pcs_only"
    if not root.exists():
        raise FileNotFoundError(f"PCS-only folder not found: {root}")

    pattern = (
        r"lambda([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"t([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    )

    matches = []
    available = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        parsed = _parse_float_pattern(child.name, pattern)
        if parsed is None:
            continue
        lam, temp = parsed
        available.append((child.name, lam, temp))
        if np.isclose(lam, target_lambda, rtol=1e-9, atol=1e-12) and np.isclose(
            temp, target_temperature, rtol=1e-9, atol=1e-12
        ):
            matches.append(child)

    if len(matches) != 1:
        text = "\n".join(
            f"  - {name}: lambda={lam:g}, T={temp:g}"
            for name, lam, temp in available
        ) or "  (none)"
        raise RuntimeError(
            f"Could not uniquely resolve PCS-only config for {model_key}: "
            f"lambda={target_lambda:g}, T={target_temperature:g}. "
            f"Matches={len(matches)}\nAvailable configs:\n{text}"
        )

    return matches[0]


def find_selected_norm_experiment(
    embed_root: Path,
    model_key: str,
    target_m: float,
    target_a: float,
    target_lambda: float,
) -> Path:
    root = embed_root / f"{model_key}_norm"
    if not root.exists():
        raise FileNotFoundError(f"Norm folder not found: {root}")

    pattern = (
        r"m([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"a([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"lambda([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    )

    matches = []
    available = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        parsed = _parse_float_pattern(child.name, pattern)
        if parsed is None:
            continue
        m, a, lam = parsed
        available.append((child.name, m, a, lam))
        if (
            np.isclose(m, target_m, rtol=1e-9, atol=1e-12)
            and np.isclose(a, target_a, rtol=1e-9, atol=1e-12)
            and np.isclose(lam, target_lambda, rtol=1e-9, atol=1e-12)
        ):
            matches.append(child)

    if len(matches) != 1:
        text = "\n".join(
            f"  - {name}: m={m:g}, a={a:g}, lambda={lam:g}"
            for name, m, a, lam in available
        ) or "  (none)"
        raise RuntimeError(
            f"Could not uniquely resolve norm config for {model_key}: "
            f"m={target_m:g}, a={target_a:g}, lambda={target_lambda:g}. "
            f"Matches={len(matches)}\nAvailable configs:\n{text}"
        )

    return matches[0]


def resolve_method_dirs(
    embed_root: Path,
    model_key: str,
    m: float,
    a: float,
    training_run: str,
) -> Dict[str, Path]:
    baseline_cfg = embed_root / f"{model_key}_2D"
    norm_cfg = find_selected_norm_experiment(
        embed_root, model_key, m, a, SELECTED_LAMBDA_NORM
    )
    ex_only_cfg = find_selected_ma_experiment(
        embed_root, f"{model_key}_ex_only", m, a
    )
    pcs_cfg = find_selected_pcs_experiment(
        embed_root, model_key, SELECTED_LAMBDA_SIM, SELECTED_TEMPERATURE_SIM
    )
    ex_pcs_cfg = find_selected_ma_experiment(
        embed_root, f"{model_key}_ex", m, a
    )

    return {
        "2D": _require_run_dir(baseline_cfg, "unseeded"),
        "Norm": _require_run_dir(norm_cfg, training_run),
        "eXtra only": _require_run_dir(ex_only_cfg, training_run),
        "PCS only": _require_run_dir(pcs_cfg, training_run),
        "eXtra+PCS": _require_run_dir(ex_pcs_cfg, training_run),
    }


# ============================================================
# Metrics
# ============================================================
def clean_accuracy_from_csv(path: Path) -> float:
    df = read_csv_required(path, {"label", "pred"})
    return float(
        (df["label"].astype(int) == df["pred"].astype(int)).mean()
    )


def clean_feature_geometry_metrics(
    clean_path: Path,
    classifier: Optional[Dict],
) -> Dict[str, float]:
    df = read_csv_required(clean_path, {"label", "l1", "l2"}).copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["label", "l1", "l2"]
    )

    if df.empty:
        return {
            "n_samples": 0,
            "mean_clean_norm": np.nan,
            "mean_feature_to_prototype_cosine": np.nan,
        }

    labels = df["label"].to_numpy(dtype=np.int64)
    features = df[["l1", "l2"]].to_numpy(dtype=np.float64)
    feature_norms = np.linalg.norm(features, axis=1)

    prototype_cosine = np.full(len(df), np.nan, dtype=np.float64)

    if classifier is not None:
        weights = np.asarray(classifier["weight"], dtype=np.float64)
        valid_label = (labels >= 0) & (labels < weights.shape[0])
        valid_feature = feature_norms > EPS
        valid = valid_label & valid_feature

        if np.any(valid):
            target_weights = weights[labels[valid]]
            weight_norms = np.linalg.norm(target_weights, axis=1)
            valid_weight = weight_norms > EPS

            valid_indices = np.flatnonzero(valid)
            use_indices = valid_indices[valid_weight]

            if len(use_indices):
                tw = target_weights[valid_weight]
                fn = feature_norms[use_indices]
                wn = weight_norms[valid_weight]
                dots = np.sum(features[use_indices] * tw, axis=1)
                prototype_cosine[use_indices] = np.clip(
                    dots / (fn * wn), -1.0, 1.0
                )

    return {
        "n_samples": int(len(df)),
        "mean_clean_norm": float(np.mean(feature_norms)),
        "mean_feature_to_prototype_cosine": (
            float(np.nanmean(prototype_cosine))
            if np.isfinite(prototype_cosine).any()
            else np.nan
        ),
    }


def prepare_clean(path: Path) -> pd.DataFrame:
    df = read_csv_required(path, {"filename", "label", "l1", "l2"})
    return df[["filename", "label", "l1", "l2"]].rename(
        columns={"l1": "clean_l1", "l2": "clean_l2"}
    )


def prepare_perturbed(path: Path) -> pd.DataFrame:
    df = read_csv_required(path, {"filename", "label", "pred", "l1", "l2"})
    return df[["filename", "label", "pred", "l1", "l2"]].rename(
        columns={"l1": "pert_l1", "l2": "pert_l2"}
    )


def add_directional_metrics(df: pd.DataFrame) -> pd.DataFrame:
    clean = df[["clean_l1", "clean_l2"]].to_numpy(dtype=np.float64)
    pert = df[["pert_l1", "pert_l2"]].to_numpy(dtype=np.float64)

    clean_norm = np.linalg.norm(clean, axis=1)
    pert_norm = np.linalg.norm(pert, axis=1)
    denom = clean_norm * pert_norm

    cosine = np.full(len(df), np.nan, dtype=np.float64)
    valid = denom > EPS
    cosine[valid] = np.clip(
        np.sum(clean[valid] * pert[valid], axis=1) / denom[valid],
        -1.0,
        1.0,
    )

    out = df.copy()
    out["cosine_similarity"] = cosine
    out["is_correct"] = (
        out["label"].astype(int) == out["pred"].astype(int)
    ).astype(int)
    return out


def mean_or_nan(series: pd.Series) -> float:
    return float(series.mean()) if len(series) else np.nan


def evaluate_one(
    clean_df: pd.DataFrame,
    perturbed_path: Path,
    backbone: str,
    method: str,
    perturbation: str,
) -> Tuple[Dict, pd.DataFrame]:
    pert = prepare_perturbed(perturbed_path)

    merged = pd.merge(
        clean_df,
        pert,
        on=["filename", "label"],
        how="inner",
        validate="one_to_one",
    )

    if merged.empty:
        raise RuntimeError(f"No matched samples: {perturbed_path}")

    merged = add_directional_metrics(merged)
    merged.insert(0, "backbone", backbone)
    merged.insert(1, "method", method)
    merged.insert(2, "perturbation", perturbation)

    correct = merged.loc[
        merged["is_correct"] == 1, "cosine_similarity"
    ]
    wrong = merged.loc[
        merged["is_correct"] == 0, "cosine_similarity"
    ]

    summary = {
        "backbone": backbone,
        "method": method,
        "perturbation": perturbation,
        "n_samples": int(len(merged)),
        "accuracy": float(merged["is_correct"].mean()),
        "mean_cosine_similarity": float(
            merged["cosine_similarity"].mean()
        ),
        "mean_cosine_similarity_correct": mean_or_nan(correct),
        "mean_cosine_similarity_wrong": mean_or_nan(wrong),
    }
    return summary, merged


def _sample_std(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.std(values, ddof=1)) if len(values) > 1 else np.nan


def weight_norm_margin_metrics(
    clean_path: Path,
    classifier: Optional[Dict],
) -> Dict[str, float]:
    if classifier is None:
        return {
            "n_samples": np.nan,
            "clean_accuracy": np.nan,
            "mean_feature_norm": np.nan,
            "std_feature_norm_within_run": np.nan,
            "mean_classifier_weight_norm": np.nan,
            "std_classifier_weight_norm_across_classes": np.nan,
            "min_classifier_weight_norm": np.nan,
            "max_classifier_weight_norm": np.nan,
            "mean_semantic_logit_margin": np.nan,
            "std_semantic_logit_margin_within_run": np.nan,
            "median_semantic_logit_margin": np.nan,
            "positive_margin_rate": np.nan,
            "feature_weight_norm_product": np.nan,
        }

    df = read_csv_required(clean_path, {"label", "l1", "l2"}).copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["label", "l1", "l2"]
    )

    labels = df["label"].to_numpy(dtype=np.int64)
    features = df[["l1", "l2"]].to_numpy(dtype=np.float64)
    weights = np.asarray(classifier["weight"], dtype=np.float64)
    bias = np.asarray(classifier["bias"], dtype=np.float64)

    if weights.ndim != 2 or weights.shape[1] != 2:
        raise ValueError(
            f"Expected classifier weight shape [K,2], got {weights.shape}"
        )

    logits = features @ weights.T + bias[None, :]
    true_logits = logits[np.arange(len(labels)), labels]

    competitor_logits = logits.copy()
    competitor_logits[np.arange(len(labels)), labels] = -np.inf
    margins = true_logits - np.max(competitor_logits, axis=1)
    preds = np.argmax(logits, axis=1)

    feature_norms = np.linalg.norm(features, axis=1)
    weight_norms = np.linalg.norm(weights, axis=1)

    mean_feature_norm = float(np.mean(feature_norms))
    mean_weight_norm = float(np.mean(weight_norms))

    return {
        "n_samples": int(len(df)),
        "clean_accuracy": float(np.mean(preds == labels)),
        "mean_feature_norm": mean_feature_norm,
        "std_feature_norm_within_run": _sample_std(feature_norms),
        "mean_classifier_weight_norm": mean_weight_norm,
        "std_classifier_weight_norm_across_classes": _sample_std(weight_norms),
        "min_classifier_weight_norm": float(np.min(weight_norms)),
        "max_classifier_weight_norm": float(np.max(weight_norms)),
        "mean_semantic_logit_margin": float(np.mean(margins)),
        "std_semantic_logit_margin_within_run": _sample_std(margins),
        "median_semantic_logit_margin": float(np.median(margins)),
        "positive_margin_rate": float(np.mean(margins > 0.0)),
        "feature_weight_norm_product": (
            mean_feature_norm * mean_weight_norm
        ),
    }


def make_weight_norm_margin_comparison(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for model_key in SELECTED_MA:
        backbone = DISPLAY_NAMES[model_key]
        sub = df[df["backbone"] == backbone]
        base = sub[sub["method"] == "2D"]
        proposed = sub[sub["method"] == "eXtra+PCS"]

        if base.empty or proposed.empty:
            continue

        b = base.iloc[0]
        p = proposed.iloc[0]

        rows.append({
            "backbone": backbone,
            "feature_norm_ratio_proposed_over_2D": (
                p["mean_feature_norm"] / b["mean_feature_norm"]
                if abs(b["mean_feature_norm"]) > EPS else np.nan
            ),
            "weight_norm_ratio_proposed_over_2D": (
                p["mean_classifier_weight_norm"]
                / b["mean_classifier_weight_norm"]
                if abs(b["mean_classifier_weight_norm"]) > EPS
                else np.nan
            ),
            "feature_x_weight_product_ratio": (
                p["feature_weight_norm_product"]
                / b["feature_weight_norm_product"]
                if abs(b["feature_weight_norm_product"]) > EPS
                else np.nan
            ),
            "semantic_margin_difference_proposed_minus_2D": (
                p["mean_semantic_logit_margin"]
                - b["mean_semantic_logit_margin"]
            ),
            "clean_accuracy_difference_pp": 100.0 * (
                p["clean_accuracy"] - b["clean_accuracy"]
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# Plot helpers
# ============================================================
def set_paper_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig, base_path: Path, figure_format: str):
    base_path.parent.mkdir(parents=True, exist_ok=True)

    if figure_format in {"pdf", "both"}:
        fig.savefig(
            base_path.with_suffix(".pdf"),
            bbox_inches="tight",
        )

    if figure_format in {"png", "both"}:
        fig.savefig(
            base_path.with_suffix(".png"),
            dpi=400,
            bbox_inches="tight",
        )

    plt.close(fig)


def save_legend_only(
    handles,
    labels,
    base_path: Path,
    figure_format: str,
    ncol: Optional[int] = None,
    figsize: Optional[Tuple[float, float]] = None,
    expand: bool = False,
    markerscale: float = 1.0,
):
    if not handles or not labels:
        return

    ncol = ncol or len(labels)
    if figsize is None:
        figsize = (max(4.0, 1.15 * ncol), 0.65)

    legend_fig = plt.figure(figsize=figsize)

    kwargs = dict(
        handles=handles,
        labels=labels,
        loc="center",
        ncol=ncol,
        frameon=True,
        markerscale=markerscale,
        fontsize=12,
        columnspacing=1.0,
        handletextpad=0.4,
        borderaxespad=0.0,
    )

    if expand:
        kwargs["mode"] = "expand"
        kwargs["bbox_to_anchor"] = (0.02, 0.12, 0.96, 0.76)

    legend_fig.legend(**kwargs)
    save_figure(legend_fig, base_path, figure_format)


def plot_clean_feature_space_2x3(
    selected_run_info: Dict[str, Dict],
    method: str,
    out_base: Path,
    figure_format: str,
):
    model_order = [
        "vgg16", "resnet50", "efficientNetB0",
        "vit", "swin", "convNext",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.8))
    axes = axes.flatten()
    panel_letters = [chr(ord("a") + i) for i in range(6)]

    legend_handles = []
    legend_labels = []

    for idx, (model_key, ax) in enumerate(zip(model_order, axes)):
        exp_dir = selected_run_info[model_key]["method_dirs"][method]
        csv_path = exp_dir / "best_train.csv"

        df = read_csv_required(csv_path, {"label", "l1", "l2"})
        df = df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["label", "l1", "l2"]
        )
        df["label"] = df["label"].astype(int)

        for class_id in sorted(df["label"].unique()):
            class_df = df[df["label"] == class_id]
            class_name = CLASS_NAMES.get(class_id, f"class {class_id}")

            scatter = ax.scatter(
                class_df["l1"],
                class_df["l2"],
                s=7,
                alpha=0.75,
                color=CLASS_COLORS.get(class_id),
                edgecolors="none",
                label=class_name,
            )

            if idx == 0 and class_name not in legend_labels:
                legend_handles.append(scatter)
                legend_labels.append(class_name)

        ax.set_title(
            f"({panel_letters[idx]}) {DISPLAY_NAMES[model_key]}",
            pad=8,
            fontsize=18,
        )
        ax.set_xlabel(r"$h_1$")
        ax.set_ylabel(r"$h_2$")
        ax.grid(True, alpha=0.22)
        ax.margins(x=0.05, y=0.05)

    save_legend_only(
        legend_handles,
        legend_labels,
        out_base.with_name(out_base.name + "_legend"),
        figure_format,
        ncol=10,
        figsize=(11.5, 0.65),
        expand=True,
        markerscale=1.4,
    )

    fig.suptitle(
        method,
        y=0.985,
        fontsize=22,
        fontweight="bold",
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.86,
        bottom=0.11,
        wspace=0.28,
        hspace=0.55,
    )

    save_figure(fig, out_base, figure_format)


def plot_attack_comparison_2x3(
    summary: pd.DataFrame,
    out_base: Path,
    figure_format: str,
    value_column: str,
    ylabel: str,
    ylim: Tuple[float, float],
    scale: float = 1.0,
):
    fig, axes = plt.subplots(
        2, 3, figsize=(12.5, 7.4), sharey=True
    )
    axes = axes.flatten()

    x = np.arange(len(ADV_ATTACKS))
    n_methods = len(METHODS)
    group_width = 0.82
    width = group_width / n_methods
    offsets = (
        np.arange(n_methods) - (n_methods - 1) / 2.0
    ) * width

    for ax, model_key in zip(axes, SELECTED_MA):
        backbone = DISPLAY_NAMES[model_key]
        sub = summary[summary["backbone"] == backbone]

        for method_idx, method in enumerate(METHODS):
            vals = []

            for attack in ADV_ATTACKS:
                hit = sub[
                    (sub["perturbation"] == attack)
                    & (sub["method"] == method)
                ]
                vals.append(
                    scale * hit[value_column].iloc[0]
                    if len(hit) else np.nan
                )

            ax.bar(
                x + offsets[method_idx],
                vals,
                width,
                label=method,
                color=METHOD_COLORS.get(method),
            )

        ax.set_title(backbone, fontsize=18)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [ADV_DISPLAY[a] for a in ADV_ATTACKS],
            rotation=20,
            ha="right",
        )
        ax.tick_params(axis="both", labelsize=12)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel(ylabel, fontsize=14)
    axes[3].set_ylabel(ylabel, fontsize=14)

    handles, labels = axes[0].get_legend_handles_labels()
    save_legend_only(
        handles,
        labels,
        out_base.with_name(out_base.name + "_legend"),
        figure_format,
        ncol=len(METHODS),
        figsize=(8.5, 0.65),
    )

    fig.subplots_adjust(
        bottom=0.12,
        wspace=0.22,
        hspace=0.35,
    )
    save_figure(fig, out_base, figure_format)


def plot_adversarial_cosine_2x3(
    summary: pd.DataFrame,
    out_base: Path,
    figure_format: str,
):
    plot_attack_comparison_2x3(
        summary,
        out_base,
        figure_format,
        value_column="mean_cosine_similarity",
        ylabel="Mean clean-to-perturbed cosine similarity",
        ylim=(-0.2, 1.05),
    )


def plot_robust_accuracy_2x3(
    summary: pd.DataFrame,
    out_base: Path,
    figure_format: str,
):
    plot_attack_comparison_2x3(
        summary,
        out_base,
        figure_format,
        value_column="accuracy",
        ylabel="Post-attack accuracy (%)",
        ylim=(0, 100),
        scale=100.0,
    )


def plot_correct_vs_wrong_cosine_2x3(
    samples: pd.DataFrame,
    out_base: Path,
    figure_format: str,
    method: str,
    csv_path: Optional[Path] = None,
):
    sub = samples[samples["method"] == method].copy()

    if sub.empty:
        print(f"[WARN] No samples for method={method}")
        return

    grouped = (
        sub.groupby(
            ["backbone", "perturbation", "is_correct"],
            as_index=False,
            observed=True,
        )
        .agg(
            mean_cosine_similarity=("cosine_similarity", "mean"),
            n_samples=("cosine_similarity", "count"),
        )
    )

    model_order = [DISPLAY_NAMES[k] for k in SELECTED_MA]

    if csv_path is not None:
        rows = []

        for backbone in model_order:
            model_sub = grouped[grouped["backbone"] == backbone]

            for attack in ADV_ATTACKS:
                correct = model_sub[
                    (model_sub["perturbation"] == attack)
                    & (model_sub["is_correct"] == 1)
                ]
                wrong = model_sub[
                    (model_sub["perturbation"] == attack)
                    & (model_sub["is_correct"] == 0)
                ]

                rows.append({
                    "Model": backbone,
                    "Method": method,
                    "Attack": ADV_DISPLAY[attack],
                    "Correctly classified": (
                        correct["mean_cosine_similarity"].iloc[0]
                        if len(correct) else np.nan
                    ),
                    "Misclassified": (
                        wrong["mean_cosine_similarity"].iloc[0]
                        if len(wrong) else np.nan
                    ),
                    "N correct": (
                        int(correct["n_samples"].iloc[0])
                        if len(correct) else 0
                    ),
                    "N misclassified": (
                        int(wrong["n_samples"].iloc[0])
                        if len(wrong) else 0
                    ),
                })

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    fig, axes = plt.subplots(
        2, 3, figsize=(11.5, 7.2), sharey=True
    )
    axes = axes.flatten()
    x = np.arange(len(ADV_ATTACKS))
    width = 0.36

    legend_handles = []
    legend_labels = []

    for idx, (ax, backbone) in enumerate(zip(axes, model_order)):
        model_sub = grouped[grouped["backbone"] == backbone]
        correct_vals = []
        wrong_vals = []

        for attack in ADV_ATTACKS:
            correct = model_sub[
                (model_sub["perturbation"] == attack)
                & (model_sub["is_correct"] == 1)
            ]
            wrong = model_sub[
                (model_sub["perturbation"] == attack)
                & (model_sub["is_correct"] == 0)
            ]

            correct_vals.append(
                correct["mean_cosine_similarity"].iloc[0]
                if len(correct) else np.nan
            )
            wrong_vals.append(
                wrong["mean_cosine_similarity"].iloc[0]
                if len(wrong) else np.nan
            )

        bars_correct = ax.bar(
            x - width / 2,
            correct_vals,
            width,
            label="Correctly classified",
        )
        bars_wrong = ax.bar(
            x + width / 2,
            wrong_vals,
            width,
            label="Misclassified",
        )

        if idx == 0:
            legend_handles = [bars_correct, bars_wrong]
            legend_labels = [
                "Correctly classified",
                "Misclassified",
            ]

        ax.set_title(backbone, fontsize=18)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [ADV_DISPLAY[a] for a in ADV_ATTACKS],
            rotation=20,
            ha="right",
        )
        ax.tick_params(axis="both", labelsize=12)
        ax.set_ylim(-0.2, 1.05)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel(
        "Mean clean-to-perturbed cosine similarity",
        fontsize=14,
    )
    axes[3].set_ylabel(
        "Mean clean-to-perturbed cosine similarity",
        fontsize=14,
    )

    save_legend_only(
        legend_handles,
        legend_labels,
        out_base.with_name(out_base.name + "_legend"),
        figure_format,
        ncol=2,
        figsize=(5.4, 0.65),
    )

    fig.suptitle(
        method,
        y=0.99,
        fontsize=16,
        fontweight="bold",
    )
    fig.subplots_adjust(
        bottom=0.12,
        top=0.92,
        wspace=0.22,
        hspace=0.35,
    )
    save_figure(fig, out_base, figure_format)


def save_table_figure(
    table: pd.DataFrame,
    out_base: Path,
    figure_format: str,
    figsize: Tuple[float, float],
    font_size: float = 8.5,
):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    tbl = ax.table(
        cellText=table.values,
        colLabels=table.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1.0, 1.35)
    tbl.auto_set_column_width(
        col=list(range(len(table.columns)))
    )

    for col_idx in range(len(table.columns)):
        tbl[(0, col_idx)].get_text().set_weight("bold")

    fig.tight_layout(pad=0.4)
    save_figure(fig, out_base, figure_format)


def make_clean_geometry_table(
    clean_geometry: pd.DataFrame,
    csv_path: Path,
    fig_base: Path,
    figure_format: str,
):
    rows = []

    for model_key in SELECTED_MA:
        backbone = DISPLAY_NAMES[model_key]
        model_sub = clean_geometry[
            clean_geometry["backbone"] == backbone
        ]

        for method in METHODS:
            hit = model_sub[model_sub["method"] == method]
            if hit.empty:
                continue

            rows.append({
                "Model": backbone,
                "Method": method,
                "Mean clean feature norm": float(
                    hit["mean_clean_norm"].iloc[0]
                ),
                "Mean clean feature-to-prototype cosine similarity": float(
                    hit["mean_feature_to_prototype_cosine"].iloc[0]
                ),
            })

    table = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)

    visual = table.copy()
    visual["Mean clean feature norm"] = visual[
        "Mean clean feature norm"
    ].map(lambda x: f"{x:.3f}")

    visual[
        "Mean clean feature-to-prototype cosine similarity"
    ] = visual[
        "Mean clean feature-to-prototype cosine similarity"
    ].map(lambda x: f"{x:.4f}")

    visual = visual.rename(columns={
        "Mean clean feature-to-prototype cosine similarity":
        "Mean F.P. cosine similarity"
    })

    fig_height = max(5.0, 0.27 * (len(visual) + 2))
    save_table_figure(
        visual,
        fig_base,
        figure_format,
        (10.8, fig_height),
        7.8,
    )


def make_accuracy_table(
    summary: pd.DataFrame,
    clean_accuracy: pd.DataFrame,
    csv_path: Path,
    fig_base: Path,
    figure_format: str,
):
    rows = []

    for model_key in SELECTED_MA:
        backbone = DISPLAY_NAMES[model_key]

        for method in METHODS:
            row = {
                "Model": backbone,
                "Method": method,
            }

            clean_hit = clean_accuracy[
                (clean_accuracy["backbone"] == backbone)
                & (clean_accuracy["method"] == method)
            ]
            row["Clean"] = (
                100.0 * float(
                    clean_hit["clean_accuracy"].iloc[0]
                )
                if len(clean_hit) else np.nan
            )

            for attack in ADV_ATTACKS:
                hit = summary[
                    (summary["backbone"] == backbone)
                    & (summary["method"] == method)
                    & (summary["perturbation"] == attack)
                ]
                row[ADV_DISPLAY[attack]] = (
                    100.0 * float(hit["accuracy"].iloc[0])
                    if len(hit) else np.nan
                )

            rows.append(row)

    table = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)

    metric_cols = [
        "Clean",
        *[ADV_DISPLAY[a] for a in ADV_ATTACKS],
    ]
    visual = table[
        ["Model", "Method", *metric_cols]
    ].copy()

    for col in metric_cols:
        visual[col] = visual[col].map(
            lambda x: "-" if pd.isna(x) else f"{x:.2f}"
        )

    fig_height = max(5.0, 0.27 * (len(visual) + 2))
    save_table_figure(
        visual,
        fig_base,
        figure_format,
        (12.3, fig_height),
        7.4,
    )


# ============================================================
# Main ablation analysis
# ============================================================
def main():
    args = parse_args()

    project_root = auto_project_root(args.project_root)
    embed_root = project_root / "embedding_results"
    adv_root = project_root / "noise_adv_results"

    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else project_root / "paper_results" / "ablation"
    )

    feature_space_dir = output_root / "feature_space"
    geometry_dir = output_root / "geometry"
    robustness_dir = output_root / "robustness"
    weight_dir = output_root / "weight_norm_margin_results"

    for path in (
        feature_space_dir,
        geometry_dir,
        robustness_dir,
        weight_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)

    set_paper_style()

    summary_rows: List[Dict] = []
    sample_frames: List[pd.DataFrame] = []
    clean_geometry_rows: List[Dict] = []
    clean_accuracy_rows: List[Dict] = []
    weight_rows: List[Dict] = []
    selected_run_info: Dict[str, Dict] = {}

    print("=" * 88)
    print("Ablation analysis")
    print("Methods: 2D / Norm / eXtra only / PCS only / eXtra+PCS")
    print("2D baseline run: unseeded")
    print("Other method run:", args.training_run)
    print("No seed statistics are performed here.")
    print("=" * 88)

    for model_key, cfg in SELECTED_MA.items():
        backbone = DISPLAY_NAMES[model_key]
        m = float(cfg["m"])
        a = float(cfg["a"])

        method_dirs = resolve_method_dirs(
            embed_root,
            model_key,
            m,
            a,
            args.training_run,
        )

        selected_run_info[model_key] = {
            "backbone": backbone,
            "m": m,
            "a": a,
            "method_dirs": method_dirs,
        }

        print(f"\n[{backbone}] m={m:g}, a={a:g}")
        for method in METHODS:
            print(f"  {method:11s}: {method_dirs[method]}")

        for method in METHODS:
            exp_dir = method_dirs[method]
            classifier = load_2d_classifier(
                exp_dir / "best_model.pth"
            )
            clean_path = exp_dir / f"best_{args.split}.csv"
            clean_df = prepare_clean(clean_path)

            clean_geometry_rows.append({
                "backbone": backbone,
                "method": method,
                "experiment": str(
                    exp_dir.relative_to(embed_root)
                ),
                **clean_feature_geometry_metrics(
                    clean_path,
                    classifier,
                ),
            })

            clean_accuracy_rows.append({
                "backbone": backbone,
                "method": method,
                "clean_accuracy": clean_accuracy_from_csv(
                    clean_path
                ),
                "experiment": str(
                    exp_dir.relative_to(embed_root)
                ),
            })

            if method in {"2D", "eXtra+PCS"}:
                weight_rows.append({
                    "backbone": backbone,
                    "model_key": model_key,
                    "method": method,
                    "experiment": str(
                        exp_dir.relative_to(embed_root)
                    ),
                    "split": args.split,
                    **weight_norm_margin_metrics(
                        clean_path,
                        classifier,
                    ),
                })

            rel = exp_dir.relative_to(embed_root)
            perturb_root = adv_root / rel / args.split

            for perturbation in ADV_ATTACKS:
                path = perturb_root / f"{perturbation}.csv"

                if not path.exists():
                    print(
                        f"  [SKIP] {backbone} / {method} / "
                        f"{perturbation}: {path} not found"
                    )
                    continue

                summary, samples = evaluate_one(
                    clean_df,
                    path,
                    backbone,
                    method,
                    perturbation,
                )
                summary["experiment"] = str(rel)

                summary_rows.append(summary)
                sample_frames.append(samples)

    if not clean_geometry_rows:
        raise RuntimeError("No clean-geometry results.")

    if not summary_rows:
        raise RuntimeError(
            "No adversarial results. Check noise_adv_results paths."
        )

    backbone_order = [
        DISPLAY_NAMES[k] for k in SELECTED_MA
    ]

    summary_df = pd.DataFrame(summary_rows)
    clean_geometry_df = pd.DataFrame(clean_geometry_rows)
    clean_accuracy_df = pd.DataFrame(clean_accuracy_rows)
    weight_df = pd.DataFrame(weight_rows)
    samples_df = pd.concat(
        sample_frames,
        ignore_index=True,
    )

    for df in (
        summary_df,
        clean_geometry_df,
        clean_accuracy_df,
        weight_df,
        samples_df,
    ):
        if "backbone" in df.columns:
            df["backbone"] = pd.Categorical(
                df["backbone"],
                categories=backbone_order,
                ordered=True,
            )

        if "method" in df.columns:
            df["method"] = pd.Categorical(
                df["method"],
                categories=METHODS,
                ordered=True,
            )

    summary_df["perturbation"] = pd.Categorical(
        summary_df["perturbation"],
        categories=ADV_ATTACKS,
        ordered=True,
    )

    samples_df["perturbation"] = pd.Categorical(
        samples_df["perturbation"],
        categories=ADV_ATTACKS,
        ordered=True,
    )

    summary_df = summary_df.sort_values(
        ["backbone", "method", "perturbation"]
    ).reset_index(drop=True)

    clean_geometry_df = clean_geometry_df.sort_values(
        ["backbone", "method"]
    ).reset_index(drop=True)

    clean_accuracy_df = clean_accuracy_df.sort_values(
        ["backbone", "method"]
    ).reset_index(drop=True)

    weight_df = weight_df.sort_values(
        ["backbone", "method"]
    ).reset_index(drop=True)

    samples_df = samples_df.sort_values(
        ["backbone", "method", "perturbation"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Feature-space figures
    # --------------------------------------------------------
    for method in METHODS:
        slug = METHOD_SLUGS[method]
        plot_clean_feature_space_2x3(
            selected_run_info,
            method,
            feature_space_dir / f"clean_feature_space_{slug}",
            args.figure_format,
        )

    # --------------------------------------------------------
    # Geometry
    # --------------------------------------------------------
    make_clean_geometry_table(
        clean_geometry_df,
        geometry_dir / "table1_clean_geometry_all_methods.csv",
        geometry_dir / "table1_clean_geometry_all_methods",
        args.figure_format,
    )

    plot_adversarial_cosine_2x3(
        summary_df,
        geometry_dir / "adversarial_cosine_all_methods",
        args.figure_format,
    )

    for method in METHODS:
        slug = METHOD_SLUGS[method]
        plot_correct_vs_wrong_cosine_2x3(
            samples_df,
            geometry_dir / f"correct_vs_wrong_cosine_{slug}",
            args.figure_format,
            method,
            geometry_dir / f"correct_vs_wrong_cosine_{slug}.csv",
        )

    # --------------------------------------------------------
    # Accuracy / robustness
    # --------------------------------------------------------
    plot_robust_accuracy_2x3(
        summary_df,
        robustness_dir / "robust_accuracy_all_methods",
        args.figure_format,
    )

    make_accuracy_table(
        summary_df,
        clean_accuracy_df,
        robustness_dir / "table2_accuracy_all_methods.csv",
        robustness_dir / "table2_accuracy_all_methods",
        args.figure_format,
    )

    # --------------------------------------------------------
    # Classifier scale / semantic margin
    # --------------------------------------------------------
    weight_df.to_csv(
        weight_dir / f"weight_norm_margin_{args.split}.csv",
        index=False,
    )

    compact_cols = [
        "backbone",
        "method",
        "mean_feature_norm",
        "mean_classifier_weight_norm",
        "mean_semantic_logit_margin",
        "clean_accuracy",
    ]

    weight_df[compact_cols].to_csv(
        weight_dir / f"weight_norm_margin_table_{args.split}.csv",
        index=False,
    )

    make_weight_norm_margin_comparison(
        weight_df
    ).to_csv(
        weight_dir / f"weight_norm_margin_comparison_{args.split}.csv",
        index=False,
    )

    print("\n" + "=" * 88)
    print("Done.")
    print(f"Output: {output_root}")
    print("No multi-seed statistics, raw/, state_analysis/, or appendix outputs are generated.")
    print("=" * 88)


if __name__ == "__main__":
    main()
