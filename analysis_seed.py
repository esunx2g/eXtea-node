from __future__ import annotations

import argparse
import re
from math import sqrt
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


try:
    from scipy.stats import t as student_t
except Exception:
    student_t = None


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

# ============================================================
# CLI
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Repeated-run analysis for eXtra+PCS accuracy and directional stability. "
            "Statistics use only explicit seed<N>/ runs; unseeded/ is excluded."
        )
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
        help="Evaluation split. Default: test",
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Default: <project-root>/paper_results/seed_accuracy",
    )

    return parser.parse_args()


def auto_project_root(explicit: Optional[str]) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "embedding_results").is_dir():
            raise FileNotFoundError(
                f"embedding_results/ not found under: {root}"
            )
        return root

    script_dir = Path(__file__).resolve().parent

    for candidate in (
        script_dir,
        script_dir.parent,
        Path.cwd().resolve(),
    ):
        if (candidate / "embedding_results").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not auto-detect project root. "
        "Use --project-root <path>."
    )


# ============================================================
# Folder resolution
# ============================================================
def _parse_float_pattern(
    text: str,
    pattern: str,
) -> Optional[Tuple[float, ...]]:
    match = re.fullmatch(pattern, text)

    if match is None:
        return None

    return tuple(
        float(x) for x in match.groups()
    )


def find_selected_ma_experiment(
    embed_root: Path,
    folder_name: str,
    target_m: float,
    target_a: float,
) -> Path:
    root = embed_root / folder_name

    if not root.exists():
        raise FileNotFoundError(
            f"Experiment folder not found: {root}"
        )

    pattern = (
        r"m([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"a([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    )

    matches = []
    available = []

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue

        parsed = _parse_float_pattern(
            child.name,
            pattern,
        )

        if parsed is None:
            continue

        m, a = parsed
        available.append(
            (child.name, m, a)
        )

        if np.isclose(
            m,
            target_m,
            rtol=1e-9,
            atol=1e-12,
        ) and np.isclose(
            a,
            target_a,
            rtol=1e-9,
            atol=1e-12,
        ):
            matches.append(child)

    if len(matches) != 1:
        text = "\n".join(
            f"  - {name}: m={m:g}, a={a:g}"
            for name, m, a in available
        ) or "  (none)"

        raise RuntimeError(
            f"Could not uniquely resolve {folder_name}: "
            f"m={target_m:g}, a={target_a:g}. "
            f"Matches={len(matches)}\n"
            f"Available configs:\n{text}"
        )

    return matches[0]


def discover_proposed_runs(
    proposed_cfg_dir: Path,
) -> List[Tuple[str, Optional[int], Path]]:
    """
    Discover all eXtra+PCS runs under one selected (m, a) configuration.

    Accepted run folders:
        unseeded/
        seed42/
        seed123/
        seed2026/
        ...

    unseeded is treated as one stochastic training run, but its numeric seed
    is unknown and is therefore stored as NaN in the output table.
    """
    runs = []

    unseeded_dir = proposed_cfg_dir / "unseeded"
    if unseeded_dir.is_dir():
        runs.append(("unseeded", None, unseeded_dir))

    seeded = []
    for child in proposed_cfg_dir.iterdir():
        if not child.is_dir():
            continue

        match = re.fullmatch(r"seed(\d+)", child.name)
        if match is None:
            continue

        seed = int(match.group(1))
        seeded.append((seed, child))

    for seed, child in sorted(seeded, key=lambda x: x[0]):
        runs.append((f"seed{seed}", seed, child))

    if not runs:
        raise FileNotFoundError(
            f"No unseeded/ or seed<N>/ eXtra+PCS runs found under: "
            f"{proposed_cfg_dir}"
        )

    for run_name, _, run_dir in runs:
        required = [
            run_dir / "best_model.pth",
            run_dir / "best_train.csv",
            run_dir / "best_test.csv",
        ]

        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"eXtra+PCS run is incomplete: {run_name}\n"
                f"Run directory: {run_dir}\n"
                "Missing:\n  "
                + "\n  ".join(missing)
            )

    return runs


# ============================================================
# Accuracy
# ============================================================
def read_csv_required(
    path: Path,
    required: Iterable[str],
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"CSV not found: {path}"
        )

    df = pd.read_csv(path)

    missing = (
        set(required)
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing columns in {path}: "
            f"{sorted(missing)}"
        )

    return df


def accuracy_from_csv(
    path: Path,
) -> Tuple[float, int]:
    df = read_csv_required(
        path,
        {"label", "pred"},
    )

    labels = df["label"].astype(int)
    preds = df["pred"].astype(int)

    return (
        float((labels == preds).mean()),
        int(len(df)),
    )


def ci95(
    mean: float,
    std: float,
    n: int,
) -> Tuple[float, float]:
    if n <= 1 or not np.isfinite(std):
        return np.nan, np.nan

    if student_t is not None:
        critical = float(
            student_t.ppf(
                0.975,
                df=n - 1,
            )
        )
    else:
        t95 = {
            1: 12.706204736,
            2: 4.302652729,
            3: 3.182446305,
            4: 2.776445105,
            5: 2.570581836,
            6: 2.446911851,
            7: 2.364624252,
            8: 2.306004135,
            9: 2.262157163,
            10: 2.228138852,
            11: 2.200985160,
            12: 2.178812830,
            13: 2.160368656,
            14: 2.144786688,
            15: 2.131449546,
            16: 2.119905299,
            17: 2.109815578,
            18: 2.100922040,
            19: 2.093024054,
            20: 2.085963447,
            21: 2.079613845,
            22: 2.073873068,
            23: 2.068657610,
            24: 2.063898562,
            25: 2.059538553,
            26: 2.055529439,
            27: 2.051830516,
            28: 2.048407142,
            29: 2.045229642,
            30: 2.042272456,
        }

        critical = t95.get(
            n - 1,
            1.96,
        )

    half_width = (
        critical
        * std
        / sqrt(n)
    )

    return (
        mean - half_width,
        mean + half_width,
    )


def summarize_seed_values(
    values: np.ndarray,
) -> Tuple[int, float, float, float, float]:
    values = np.asarray(
        values,
        dtype=np.float64,
    )
    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n == 0:
        return (
            0,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    mean = float(
        np.mean(values)
    )

    std = (
        float(
            np.std(
                values,
                ddof=1,
            )
        )
        if n > 1
        else np.nan
    )

    low, high = ci95(
        mean,
        std,
        n,
    )

    return (
        n,
        mean,
        std,
        low,
        high,
    )


# ============================================================
# Directional stability
# ============================================================
def directional_stability(clean_path: Path, adv_path: Path) -> Tuple[float, int]:
    clean = read_csv_required(clean_path, {"filename", "label", "l1", "l2"})
    adv = read_csv_required(adv_path, {"filename", "label", "l1", "l2"})

    clean = clean[["filename", "label", "l1", "l2"]].rename(
        columns={"l1": "clean_l1", "l2": "clean_l2"}
    )
    adv = adv[["filename", "label", "l1", "l2"]].rename(
        columns={"l1": "adv_l1", "l2": "adv_l2"}
    )

    merged = pd.merge(clean, adv, on=["filename", "label"], how="inner", validate="one_to_one")
    if merged.empty:
        raise RuntimeError(f"No matched clean/adversarial samples: {adv_path}")

    h = merged[["clean_l1", "clean_l2"]].to_numpy(dtype=np.float64)
    h_adv = merged[["adv_l1", "adv_l2"]].to_numpy(dtype=np.float64)
    denom = np.linalg.norm(h, axis=1) * np.linalg.norm(h_adv, axis=1)
    valid = denom > 1e-12
    if not np.any(valid):
        raise RuntimeError(f"No valid feature vectors for directional stability: {adv_path}")

    cosine = np.sum(h[valid] * h_adv[valid], axis=1) / denom[valid]
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.mean(cosine)), int(np.sum(valid))


def save_table_image(df: pd.DataFrame, path: Path, title: str, font_size: int = 10):
    rows, cols = df.shape
    fig_w = max(10.0, 1.65 * cols)
    fig_h = max(2.8, 0.48 * rows + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=13, pad=14)
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.35)
    for (r, _), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()

    project_root = auto_project_root(
        args.project_root
    )

    embed_root = (
        project_root
        / "embedding_results"
    )

    adv_root = (
        project_root
        / "noise_adv_results"
    )

    output_root = (
        Path(
            args.output_root
        ).expanduser().resolve()
        if args.output_root
        else (
            project_root
            / "paper_results"
            / "seed_variability"
        )
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 88)
    print("eXtra+PCS repeated-run variability analysis")
    print("Statistics use explicit seed<N>/ runs only; unseeded/ is excluded")
    print("Split                  :", args.split)
    print("=" * 88)

    run_rows = []
    run_names_by_backbone = {}

    for model_key, cfg in SELECTED_MA.items():
        backbone = DISPLAY_NAMES[model_key]
        m = float(cfg["m"])
        a = float(cfg["a"])

        proposed_cfg_dir = find_selected_ma_experiment(
            embed_root,
            f"{model_key}_ex",
            m,
            a,
        )

        proposed_runs = discover_proposed_runs(
            proposed_cfg_dir
        )
        proposed_runs = [run for run in proposed_runs if run[1] is not None]

        if len(proposed_runs) < 2:
            raise ValueError(
                f"At least two eXtra+PCS runs are needed for {backbone} "
                "to estimate a standard deviation."
            )

        run_names_by_backbone[backbone] = [
            run_name
            for run_name, _, _ in proposed_runs
        ]

        print(
            f"\n[{backbone}] "
            + ", ".join(run_names_by_backbone[backbone])
        )

        for run_name, seed, proposed_dir in proposed_runs:
            proposed_rel = proposed_dir.relative_to(
                embed_root
            )

            # Clean
            clean_path = (
                proposed_dir
                / f"best_{args.split}.csv"
            )

            clean_acc, clean_n = accuracy_from_csv(
                clean_path
            )

            run_rows.append({
                "backbone": backbone,
                "condition": "Clean",
                "attack": "clean",
                "model": "eXtra+PCS",
                "run": run_name,
                "seed": np.nan if seed is None else seed,
                "n_samples": clean_n,
                "accuracy": clean_acc,
                "directional_stability": np.nan,
                "experiment": str(proposed_rel),
            })

            # Attacks
            for attack in ADV_ATTACKS:
                path = (
                    adv_root
                    / proposed_rel
                    / args.split
                    / f"{attack}.csv"
                )

                acc, n_samples = accuracy_from_csv(
                    path
                )
                stability, stability_n = directional_stability(clean_path, path)

                run_rows.append({
                    "backbone": backbone,
                    "condition": ADV_DISPLAY[attack],
                    "attack": attack,
                    "model": "eXtra+PCS",
                    "run": run_name,
                    "seed": np.nan if seed is None else seed,
                    "n_samples": n_samples,
                    "accuracy": acc,
                    "directional_stability": stability,
                    "stability_n_samples": stability_n,
                    "experiment": str(proposed_rel),
                })

    run_df = pd.DataFrame(
        run_rows
    )

    condition_order = [
        "Clean",
        *[
            ADV_DISPLAY[a]
            for a in ADV_ATTACKS
        ],
    ]

    run_df["backbone"] = pd.Categorical(
        run_df["backbone"],
        categories=[
            DISPLAY_NAMES[k]
            for k in SELECTED_MA
        ],
        ordered=True,
    )

    run_df["condition"] = pd.Categorical(
        run_df["condition"],
        categories=condition_order,
        ordered=True,
    )

    run_df = run_df.sort_values(
        [
            "backbone",
            "condition",
            "run",
        ]
    ).reset_index(
        drop=True
    )

    run_df.to_csv(
        output_root
        / "accuracy_seed_runs.csv",
        index=False,
    )

    # ========================================================
    # Summary across repeated eXtra+PCS runs
    # ========================================================
    summary_rows = []

    for model_key in SELECTED_MA:
        backbone = DISPLAY_NAMES[
            model_key
        ]

        for condition in condition_order:
            proposed = run_df[
                (run_df["backbone"] == backbone)
                & (run_df["condition"] == condition)
            ].copy()

            if proposed.empty:
                raise RuntimeError(
                    f"No eXtra+PCS results for "
                    f"{backbone} / {condition}."
                )

            values = (
                proposed["accuracy"]
                .astype(float)
                .to_numpy()
            )

            (
                n_runs,
                mean_acc,
                std_acc,
                ci_low,
                ci_high,
            ) = summarize_seed_values(
                values
            )

            stability_values = proposed["directional_stability"].astype(float).to_numpy()
            (
                n_stability_runs,
                mean_stability,
                std_stability,
                stability_ci_low,
                stability_ci_high,
            ) = summarize_seed_values(stability_values)

            row = {
                "backbone": backbone,
                "condition": condition,
                "n_runs": n_runs,
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "mean_percent": 100.0 * mean_acc,
                "std_pp": 100.0 * std_acc,
                "ci95_low_percent": 100.0 * ci_low,
                "ci95_high_percent": 100.0 * ci_high,
                "n_stability_runs": n_stability_runs,
                "mean_directional_stability": mean_stability,
                "std_directional_stability": std_stability,
                "directional_stability_ci95_low": stability_ci_low,
                "directional_stability_ci95_high": stability_ci_high,
            }

            for _, hit in proposed.iterrows():
                run_name = str(hit["run"])
                row[f"{run_name}_percent"] = (
                    100.0
                    * float(hit["accuracy"])
                )

            summary_rows.append(
                row
            )

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df["backbone"] = pd.Categorical(
        summary_df["backbone"],
        categories=[
            DISPLAY_NAMES[k]
            for k in SELECTED_MA
        ],
        ordered=True,
    )

    summary_df["condition"] = pd.Categorical(
        summary_df["condition"],
        categories=condition_order,
        ordered=True,
    )

    summary_df = summary_df.sort_values(
        ["backbone", "condition"]
    ).reset_index(
        drop=True
    )

    summary_df.to_csv(
        output_root
        / "accuracy_seed_summary.csv",
        index=False,
    )

    # ========================================================
    # Paper-facing image tables
    # ========================================================
    def pm(mean, std, digits=2):
        if not np.isfinite(mean):
            return "-"
        if not np.isfinite(std):
            return f"{mean:.{digits}f}"
        return f"{mean:.{digits}f} ± {std:.{digits}f}"

    accuracy_rows = []
    stability_rows = []
    for model_key in SELECTED_MA:
        backbone = DISPLAY_NAMES[model_key]
        model_summary = summary_df[summary_df["backbone"] == backbone]

        acc_row = {"Backbone": backbone}
        stab_row = {"Backbone": backbone}
        for condition in condition_order:
            hit = model_summary[model_summary["condition"] == condition]
            if hit.empty:
                continue
            r = hit.iloc[0]
            acc_row[condition] = pm(float(r["mean_percent"]), float(r["std_pp"]), 2)
            if condition != "Clean":
                stab_row[condition] = pm(
                    float(r["mean_directional_stability"]),
                    float(r["std_directional_stability"]),
                    4,
                )

        accuracy_rows.append(acc_row)
        stability_rows.append(stab_row)

    accuracy_table = pd.DataFrame(accuracy_rows)[["Backbone", *condition_order]]
    stability_conditions = [ADV_DISPLAY[a] for a in ADV_ATTACKS]
    stability_table = pd.DataFrame(stability_rows)[["Backbone", *stability_conditions]]

    accuracy_table.to_csv(output_root / "table_accuracy_mean_sd.csv", index=False)
    stability_table.to_csv(output_root / "table_directional_stability_mean_sd.csv", index=False)

    save_table_image(
        accuracy_table,
        output_root / "table_accuracy_mean_sd.png",
        "Repeated-run accuracy: mean ± sample SD across explicit seeds (%)",
        font_size=9,
    )
    save_table_image(
        stability_table,
        output_root / "table_directional_stability_mean_sd.png",
        "Repeated-run directional stability: mean ± sample SD across explicit seeds",
        font_size=9,
    )

    note = (
        "Statistical interpretation\n"
        "==========================\n"
        "Statistics include only explicit seed<N>/ eXtra+PCS runs.\n"
        "The unseeded/ run is intentionally excluded from mean, SD, and CI calculations.\n"
        "The reported SD is the sample SD across explicit seeded runs.\n"
        "Directional stability is the mean clean-to-adversarial cosine similarity "
        "computed from matched 2D features (l1, l2).\n"
        "The conventional 2D baseline is fixed and is not included in this variability analysis.\n"
    )
    (output_root / "README_seed_statistics.txt").write_text(note, encoding="utf-8")

    print("\n" + "=" * 88)
    print("Done.")
    print(
        "Per-run values :",
        output_root
        / "accuracy_seed_runs.csv",
    )
    print(
        "Full summary   :",
        output_root
        / "accuracy_seed_summary.csv",
    )
    print("Accuracy table  :", output_root / "table_accuracy_mean_sd.png")
    print("Stability table :", output_root / "table_directional_stability_mean_sd.png")
    print("Statistics use only explicit seed<N>/ eXtra+PCS runs.")
    print("=" * 88)


if __name__ == "__main__":
    main()
