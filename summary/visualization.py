import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


CLASS_NAMES = {
    0: "bear",
    1: "cat",
    2: "dog",
    3: "elephant",
    4: "lion",
    5: "monkey",
    6: "panda",
    7: "shark",
    8: "tiger",
    9: "zebra",
}

NUM_CLASSES = len(CLASS_NAMES)
EXTRA_NODE_INDEX = NUM_CLASSES


CLASS_COLORS = {
    0: "#e41a1c",   # red
    1: "#377eb8",   # blue
    2: "#4daf4a",   # green
    3: "#984ea3",   # purple
    4: "#ff7f00",   # orange
    5: "#ffff33",   # yellow
    6: "#a65628",   # brown
    7: "#f781bf",   # pink
    8: "#999999",   # gray
    9: "#17becf",   # cyan
}


ADV_ATTACKS = [
    "fgsm",
    "pgd",
    "fda",
    "uap",
    "deepfool",
]


ABLATION_MODES = (
    "baseline",
    "ex_only",
    "pcs_only",
    "ex_pcs",
    "norm",
)


# ============================================================
# Ablation-folder handling
#
# embedding_trainNtest.py result folders:
#   baseline : {model}_2D
#   ex_only  : {model}_ex_only/m...a...
#   pcs_only : {model}_pcs_only/lambda...t...
#   ex_pcs   : {model}_ex/m...a...
#   norm     : {model}_norm/m...a...lambda...
# ============================================================

def get_ablation_mode(relative_path):
    """Infer the current ablation mode from the first result-folder name."""
    normalized = os.path.normpath(relative_path)
    first = normalized.split(os.sep)[0]

    # More specific suffixes must be checked before '_ex'.
    if first.endswith("_ex_only"):
        return "ex_only"
    if first.endswith("_pcs_only"):
        return "pcs_only"
    if first.endswith("_norm"):
        return "norm"
    if first.endswith("_ex"):
        return "ex_pcs"
    if first.endswith("_2D"):
        return "baseline"

    return None


def mode_uses_extra_node(ablation_mode):
    return ablation_mode in {"ex_only", "ex_pcs"}


def selected_splits(split):
    if split == "train":
        return ["train"]
    if split == "test":
        return ["test"]
    return ["train", "test"]


def detect_embedding_split(filename):
    """
    Detect the data split from embedding CSV names.

    Supports both per-epoch files and selected-best files:
      train_epoch_*.csv / test_epoch_*.csv
      best_train.csv / best_test.csv
    """
    lower = filename.lower()

    if lower.startswith("train_") or lower.startswith("best_train"):
        return "train"

    if lower.startswith("test_") or lower.startswith("best_test"):
        return "test"

    return None


# ============================================================
# Plotting
# ============================================================

def visualize(df, save_path, mode, show_extra_black=False):
    """
    Plot the 2D latent embedding.

    Primary prediction plots always use the Protocol-B `pred` column
    (argmax over the K semantic logits only).

    For eXtra-node models, the optional *_pred_extra_black plot keeps the
    Protocol-B semantic coloring and overlays a black x on samples whose
    full K+1 argmax (`pred_full`) selects the eXtra node.
    """
    required_cols = {"l1", "l2", "label"}

    if not required_cols.issubset(df.columns):
        print(f"Skip: missing required columns for {save_path}")
        return

    l1 = df["l1"].to_numpy()
    l2 = df["l2"].to_numpy()

    if mode in ["train_gt", "test_gt"]:
        labels = df["label"].to_numpy()

    elif mode in ["train_pred", "test_pred"]:
        if "pred" not in df.columns:
            print(f"Skip: 'pred' column missing for {save_path}")
            return

        # Protocol B: semantic K-class prediction.
        labels = df["pred"].to_numpy()

    else:
        print(f"Skip: unknown mode={mode}")
        return

    plt.figure(figsize=(7, 7))

    for c in range(NUM_CLASSES):
        mask = labels == c

        if np.sum(mask) == 0:
            continue

        plt.scatter(
            l1[mask],
            l2[mask],
            color=CLASS_COLORS[c],
            alpha=0.7,
            s=25,
            label=CLASS_NAMES[c],
        )

    if show_extra_black and mode in ["train_pred", "test_pred"]:
        if "pred_full" not in df.columns:
            print(
                f"Note: 'pred_full' missing; extra-node overlay omitted for {save_path}"
            )
        else:
            full_preds = df["pred_full"].to_numpy()
            extra_mask = full_preds == EXTRA_NODE_INDEX

            if np.sum(extra_mask) > 0:
                plt.scatter(
                    l1[extra_mask],
                    l2[extra_mask],
                    color="black",
                    alpha=0.9,
                    s=35,
                    marker="x",
                    linewidths=1.2,
                    label="extra_node (full argmax)",
                )

    plt.xlabel("l1")
    plt.ylabel("l2")
    plt.title(mode)
    plt.legend(loc="best", fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_prediction_versions(
    df,
    save_dir,
    base_name,
    mode,
    supports_extra_node=False,
):
    os.makedirs(save_dir, exist_ok=True)

    # Primary Protocol-B prediction visualization.
    save_path = os.path.join(
        save_dir,
        f"{base_name}_pred.png",
    )
    visualize(
        df,
        save_path,
        mode,
        show_extra_black=False,
    )

    # Only EX-containing ablations have an actual eXtra-node logit.
    if supports_extra_node and "pred_full" in df.columns:
        save_path_black = os.path.join(
            save_dir,
            f"{base_name}_pred_extra_black.png",
        )
        visualize(
            df,
            save_path_black,
            mode,
            show_extra_black=True,
        )


# ============================================================
# embedding_results visualization
# ============================================================

def process_embedding_results(result_root, save_root, split="both"):
    """
    Supported current result structure, including all ablations:

    embedding_results/
      {model}_2D/...
      {model}_ex/m...a.../...
      {model}_ex_only/m...a.../...
      {model}_pcs_only/lambda...t.../...
      {model}_norm/m...a...lambda.../...

    CSV files may include:
      train_epoch_*.csv, test_epoch_*.csv,
      best_train.csv, best_test.csv
    """
    allowed_splits = set(selected_splits(split))

    for model_path, _, files in os.walk(result_root):
        csv_files = [
            file
            for file in files
            if file.endswith(".csv")
        ]

        if not csv_files:
            continue

        relative_path = os.path.relpath(
            model_path,
            result_root,
        )
        ablation_mode = get_ablation_mode(relative_path)
        supports_extra_node = mode_uses_extra_node(ablation_mode)

        mode_text = ablation_mode if ablation_mode is not None else "unknown"
        print(
            f"[embedding] Processing model: {relative_path} "
            f"| ablation={mode_text}"
        )

        save_model_root = os.path.join(
            save_root,
            "embedding",
            relative_path,
        )
        os.makedirs(save_model_root, exist_ok=True)

        for file in sorted(csv_files):
            data_split = detect_embedding_split(file)

            # Ignore unrelated CSVs such as summary/helper files.
            if data_split is None:
                continue

            if data_split not in allowed_splits:
                continue

            csv_path = os.path.join(model_path, file)
            df = pd.read_csv(csv_path)
            stem = os.path.splitext(file)[0]

            save_dir_gt = os.path.join(
                save_model_root,
                f"{data_split}_gt",
            )
            os.makedirs(save_dir_gt, exist_ok=True)

            save_path_gt = os.path.join(
                save_dir_gt,
                f"{stem}_gt.png",
            )
            visualize(
                df,
                save_path_gt,
                f"{data_split}_gt",
            )

            if "pred" in df.columns:
                save_dir_pred = os.path.join(
                    save_model_root,
                    f"{data_split}_pred",
                )
                save_prediction_versions(
                    df=df,
                    save_dir=save_dir_pred,
                    base_name=stem,
                    mode=f"{data_split}_pred",
                    supports_extra_node=supports_extra_node,
                )


# ============================================================
# noise_results visualization
# ============================================================

def process_noise_results(result_root, save_root, split="both"):
    """
    Supports all current ablation folders recursively, e.g.

    noise_results/
      {experiment_path}/
        train/*.csv
        test/*.csv
    """
    allowed_splits = selected_splits(split)

    for model_path, subdirs, _ in os.walk(result_root):
        if "train" not in subdirs and "test" not in subdirs:
            continue

        relative_path = os.path.relpath(
            model_path,
            result_root,
        )
        ablation_mode = get_ablation_mode(relative_path)
        supports_extra_node = mode_uses_extra_node(ablation_mode)
        mode_text = ablation_mode if ablation_mode is not None else "unknown"

        print(
            f"[noise] Processing model: {relative_path} "
            f"| ablation={mode_text}"
        )

        save_model_root = os.path.join(
            save_root,
            "noise",
            relative_path,
        )
        os.makedirs(save_model_root, exist_ok=True)

        for data_split in allowed_splits:
            split_path = os.path.join(model_path, data_split)

            if not os.path.isdir(split_path):
                continue

            save_gt_dir = os.path.join(
                save_model_root,
                f"{data_split}_gt",
            )
            os.makedirs(save_gt_dir, exist_ok=True)

            for file in sorted(os.listdir(split_path)):
                if not file.endswith(".csv"):
                    continue

                csv_path = os.path.join(split_path, file)
                df = pd.read_csv(csv_path)
                noise_name = os.path.splitext(file)[0]

                save_path_gt = os.path.join(
                    save_gt_dir,
                    f"{noise_name}_gt.png",
                )
                visualize(
                    df,
                    save_path_gt,
                    f"{data_split}_gt",
                )

                if "pred" in df.columns:
                    save_pred_dir = os.path.join(
                        save_model_root,
                        f"{data_split}_pred",
                    )
                    save_prediction_versions(
                        df=df,
                        save_dir=save_pred_dir,
                        base_name=noise_name,
                        mode=f"{data_split}_pred",
                        supports_extra_node=supports_extra_node,
                    )


# ============================================================
# noise_adv_results visualization
# ============================================================

def process_adversarial_results(result_root, save_root, split="both"):
    """
    Supports all current ablation folders recursively, e.g.

    noise_adv_results/
      {experiment_path}/
        train/{fgsm,pgd,fda,uap,deepfool}.csv
        test/{fgsm,pgd,fda,uap,deepfool}.csv
    """
    allowed_splits = selected_splits(split)

    for model_path, subdirs, _ in os.walk(result_root):
        if "train" not in subdirs and "test" not in subdirs:
            continue

        relative_path = os.path.relpath(
            model_path,
            result_root,
        )
        ablation_mode = get_ablation_mode(relative_path)
        supports_extra_node = mode_uses_extra_node(ablation_mode)
        mode_text = ablation_mode if ablation_mode is not None else "unknown"

        print(
            f"[adversarial] Processing model: {relative_path} "
            f"| ablation={mode_text}"
        )

        save_model_root = os.path.join(
            save_root,
            "adversarial",
            relative_path,
        )
        os.makedirs(save_model_root, exist_ok=True)

        for data_split in allowed_splits:
            split_path = os.path.join(model_path, data_split)

            if not os.path.isdir(split_path):
                continue

            save_gt_dir = os.path.join(
                save_model_root,
                f"{data_split}_gt",
            )
            os.makedirs(save_gt_dir, exist_ok=True)

            for attack_name in ADV_ATTACKS:
                csv_path = os.path.join(
                    split_path,
                    f"{attack_name}.csv",
                )

                if not os.path.isfile(csv_path):
                    continue

                df = pd.read_csv(csv_path)

                save_path_gt = os.path.join(
                    save_gt_dir,
                    f"{attack_name}_gt.png",
                )
                visualize(
                    df,
                    save_path_gt,
                    f"{data_split}_gt",
                )

                if "pred" in df.columns:
                    save_pred_dir = os.path.join(
                        save_model_root,
                        f"{data_split}_pred",
                    )
                    save_prediction_versions(
                        df=df,
                        save_dir=save_pred_dir,
                        base_name=attack_name,
                        mode=f"{data_split}_pred",
                        supports_extra_node=supports_extra_node,
                    )


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize 2D embeddings for baseline/ex_only/pcs_only/ex_pcs/norm "
            "experiments from clean, noise, and adversarial result folders."
        )
    )

    parser.add_argument(
        "--source",
        type=str,
        choices=["embedding", "noise", "adversarial", "all"],
        default="all",
        help="Result source to visualize. Default: all",
    )

    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
        help="Dataset split to visualize. Default: both",
    )

    parser.add_argument(
        "--embedding_root",
        type=str,
        default=os.path.join(PROJECT_ROOT, "embedding_results"),
    )

    parser.add_argument(
        "--noise_root",
        type=str,
        default=os.path.join(PROJECT_ROOT, "noise_results"),
    )

    parser.add_argument(
        "--adv_root",
        type=str,
        default=os.path.join(PROJECT_ROOT, "noise_adv_results"),
    )

    parser.add_argument(
        "--save_root",
        type=str,
        default=os.path.join(PROJECT_ROOT, "visualization"),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.save_root, exist_ok=True)

    print("Selected source:", args.source)
    print("Selected split:", args.split)

    if args.source in ["embedding", "all"]:
        if os.path.isdir(args.embedding_root):
            process_embedding_results(
                args.embedding_root,
                args.save_root,
                split=args.split,
            )
        else:
            print(f"Skip embedding: {args.embedding_root} not found")

    if args.source in ["noise", "all"]:
        if os.path.isdir(args.noise_root):
            process_noise_results(
                args.noise_root,
                args.save_root,
                split=args.split,
            )
        else:
            print(f"Skip noise: {args.noise_root} not found")

    if args.source in ["adversarial", "all"]:
        if os.path.isdir(args.adv_root):
            process_adversarial_results(
                args.adv_root,
                args.save_root,
                split=args.split,
            )
        else:
            print(f"Skip adversarial: {args.adv_root} not found")

    print("All visualization complete.")


if __name__ == "__main__":
    main()
