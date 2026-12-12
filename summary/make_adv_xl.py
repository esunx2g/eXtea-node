import argparse
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image as PILImage, ImageChops
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
from openpyxl.drawing.xdr import XDRPositiveSize2D
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.units import pixels_to_EMU


NUM_SECTIONS = 20
ATTACKS = [
    ("FGSM", "fgsm"),
    ("PGD", "pgd"),
    ("FDA", "fda"),
    ("UAP", "uap"),
    ("DeepFool", "deepfool"),
]

TRANSITIONS = [
    ("10_to_11", "10 -> 11 | Pure adversarial robustness gain", "10", "11", True),
    ("11_to_10", "11 -> 10 | Pure adversarial robustness harm", "11", "10", False),
    ("00_to_11", "00 -> 11 | Clean correction + adversarial robustness gain", "00", "11", True),
    ("11_to_00", "11 -> 00 | Clean degradation + adversarial failure", "11", "00", False),
]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
EMBEDDING_ROOT = PROJECT_ROOT / "embedding_results"
ADV_ROOT = PROJECT_ROOT / "noise_adv_results"
VISUALIZATION_ROOT = PROJECT_ROOT / "visualization"

TEMP_IMAGE_PATHS = []

FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
MODEL_BLOCK_WIDTH = 16
BLOCK_GAP = 1
IMAGE_BLOCK_WIDTH = 8
IMAGE_MARGIN_PX = 6
IMAGE_TITLE_ROW = 2
IMAGE_ANCHOR_ROW = 3
RESULT_BOTTOM_ROW = 21
IMAGE_COLUMN_WIDTH = 9.5
PAIR_COLUMN_WIDTH = 8.0
SPLIT_COLUMN_WIDTH = 7.0
ACC_COLUMN_WIDTH = 8.5
STANDARD_ROW_HEIGHT = 18
HEADER_ROW_HEIGHT = 21
TITLE_ROW_HEIGHT = 26

COLOR_NAVY = "1F4E78"
COLOR_BLUE = "D9EAF7"
COLOR_YELLOW = "FFF2CC"
COLOR_GREEN = "E2F0D9"
COLOR_ORANGE = "FCE4D6"
COLOR_WHITE = "FFFFFF"
COLOR_LIGHT = "F7F9FC"
COLOR_GRAY = "E7E6E6"
COLOR_RED = "F4CCCC"
COLOR_GAIN = "C6E0B4"

THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center")
FILL_TITLE = PatternFill("solid", fgColor=COLOR_NAVY)
FILL_HEADER = PatternFill("solid", fgColor=COLOR_BLUE)
FILL_PARAM = PatternFill("solid", fgColor=COLOR_YELLOW)
FILL_ANALYSIS = PatternFill("solid", fgColor=COLOR_GREEN)
FILL_CALIB = PatternFill("solid", fgColor=COLOR_ORANGE)
FILL_LIGHT = PatternFill("solid", fgColor=COLOR_LIGHT)
FILL_GRAY = PatternFill("solid", fgColor=COLOR_GRAY)
FILL_GAIN = PatternFill("solid", fgColor=COLOR_GAIN)
FILL_HARM = PatternFill("solid", fgColor=COLOR_RED)
FONT = Font(name="Times New Roman", size=10)
FONT_BOLD = Font(name="Times New Roman", size=10, bold=True)
FONT_TITLE = Font(name="Times New Roman", size=14, bold=True, color=COLOR_WHITE)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
        help="세부 분석 및 이미지 첨부에 사용할 split",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="출력 xlsx 경로. 생략 시 summary_adv_<split>.xlsx",
    )
    return parser.parse_args()


def style(cell, fill=None, bold=False, alignment=CENTER, border=BORDER):
    cell.border = border
    cell.alignment = alignment
    cell.font = FONT_BOLD if bold else FONT
    if fill is not None:
        cell.fill = fill


def set_row_height(ws, row, height=STANDARD_ROW_HEIGHT):
    current = ws.row_dimensions[row].height
    if current is None or current < height:
        ws.row_dimensions[row].height = height


def merge_cell(ws, row, col1, col2, value, fill, bold=True, alignment=CENTER):
    ws.merge_cells(start_row=row, start_column=col1, end_row=row, end_column=col2)
    for col in range(col1, col2 + 1):
        style(ws.cell(row, col), fill, bold, alignment)
    ws.cell(row, col1).value = value


def merge_value(ws, row, col1, col2, value, fill=None, bold=False, fmt=None):
    merge_cell(ws, row, col1, col2, value, fill, bold=bold)
    if value != "-" and value is not None and fmt is not None:
        ws.cell(row, col1).number_format = fmt
    return ws.cell(row, col1)


def merge_vertical_area(ws, row1, row2, col1, col2, value, fill, bold=False):
    ws.merge_cells(start_row=row1, start_column=col1, end_row=row2, end_column=col2)
    for row in range(row1, row2 + 1):
        for col in range(col1, col2 + 1):
            style(ws.cell(row, col), fill, bold)
    ws.cell(row1, col1).value = value


def read_csv(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def make_keys(df):
    names = (
        df["filename"].astype(str).str.strip().str.replace("\\", "/", regex=False).str.lower()
    )
    return df["label"].astype(int).astype(str) + "|" + names


def natural_key(text):
    parts = re.split(r"(\d+(?:\.\d+)?)", text.lower())
    return tuple(
        (0, float(part)) if re.fullmatch(r"\d+(?:\.\d+)?", part) else (1, part)
        for part in parts if part
    )


def load_checkpoint(path):
    if not path.exists():
        return None
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(path, map_location="cpu")
    return data if isinstance(data, dict) else None


def extract_state_dict(path):
    checkpoint = load_checkpoint(path)
    if checkpoint is None:
        return None
    for key in ("state_dict", "model_state_dict"):
        if isinstance(checkpoint.get(key), dict):
            return checkpoint[key]
    return checkpoint


def load_classifier(path):
    state = extract_state_dict(path)
    if state is None:
        return None

    preferred = ["fc2.weight", "fc.weight", "classifier.weight", "head.weight"]
    candidates = []

    for key, weight in state.items():
        if not isinstance(weight, torch.Tensor):
            continue
        if not key.endswith("weight") or weight.ndim != 2 or weight.shape[1] != 2:
            continue
        bias = state.get(key[:-6] + "bias")
        if not isinstance(bias, torch.Tensor) or bias.shape != (weight.shape[0],):
            continue
        priority = next((i for i, suffix in enumerate(preferred) if key.lower().endswith(suffix)), 99)
        candidates.append((priority, key, weight, bias))

    if not candidates:
        return None

    _, key, weight, bias = min(candidates, key=lambda item: (item[0], item[1]))
    print(f"  classifier={key}, shape={tuple(weight.shape)}")
    return {
        "weight": weight.detach().cpu().numpy().astype(np.float64),
        "bias": bias.detach().cpu().numpy().astype(np.float64),
        "num_classes": int(weight.shape[0]),
    }


def parse_ma(embedding_dir, run_name):
    checkpoint = load_checkpoint(embedding_dir / "best_model.pth") or {}
    m = checkpoint.get("m")
    a = checkpoint.get("a")
    m = float(m) if m is not None else None
    a = float(a) if a is not None else None

    if m is None or a is None:
        text = (embedding_dir / "log.txt").read_text(encoding="utf-8", errors="replace") if (embedding_dir / "log.txt").exists() else ""
        if m is None:
            values = re.findall(rf"ExtraNode\s+m\s*:\s*({FLOAT_RE})", text, re.I)
            m = float(values[-1]) if values else None
        if a is None:
            values = re.findall(rf"ExtraNode\s+a\s*:\s*({FLOAT_RE})", text, re.I)
            a = float(values[-1]) if values else None

    match = re.search(rf"m\s*[_-]?\s*({FLOAT_RE})\s*[_-]?\s*a\s*[_-]?\s*({FLOAT_RE})", run_name, re.I)
    if match:
        m = float(match.group(1)) if m is None else m
        a = float(match.group(2)) if a is None else a

    radius = math.sqrt(m / a) if m and a and m > 0 and a > 0 else None
    return m, a, radius


def parse_best_epoch(embedding_dir):
    log_path = embedding_dir / "log.txt"
    if not log_path.exists():
        return None
    values = re.findall(r"Best\s+Epoch\s*:\s*(\d+)", log_path.read_text(encoding="utf-8", errors="replace"), re.I)
    return int(values[-1]) if values else None


def find_base_names():
    if not EMBEDDING_ROOT.is_dir():
        raise FileNotFoundError(f"폴더 없음: {EMBEDDING_ROOT}")
    names = [path.name[:-3] for path in EMBEDDING_ROOT.iterdir() if path.is_dir() and path.name.endswith("_2D")]
    return sorted(names, key=natural_key)


def find_ex_runs(base_name):
    root = EMBEDDING_ROOT / f"{base_name}_ex"
    return sorted([path.name for path in root.iterdir() if path.is_dir()], key=natural_key) if root.is_dir() else []


def csv_metrics(path, classifier=None):
    df = read_csv(path)
    required = {"l1", "l2", "label", "pred"}
    if df.empty or not required.issubset(df.columns):
        return {"full_acc": None, "class_acc": None, "extra_rate": None}

    labels = df["label"].to_numpy(dtype=np.int64)
    predictions = df["pred"].to_numpy(dtype=np.int64)
    full_acc = float(np.mean(predictions == labels))

    if classifier is None:
        return {"full_acc": full_acc, "class_acc": full_acc, "extra_rate": None}

    vectors = df[["l1", "l2"]].to_numpy(dtype=np.float64)
    logits = vectors @ classifier["weight"].T + classifier["bias"]
    class_predictions = np.argmax(logits, axis=1)
    return {
        "full_acc": full_acc,
        "class_acc": float(np.mean(class_predictions == labels)),
        "extra_rate": float(np.mean(predictions == classifier["num_classes"])),
    }


def find_clean_visualization(embedding_dir, visualization_dir, split):
    best_epoch = parse_best_epoch(embedding_dir)
    if best_epoch is None:
        return None, None

    if split == "train":
        image_path = visualization_dir / "train_gt" / f"train_epoch_{best_epoch}_gt.png"
    else:
        image_path = visualization_dir / "test_gt" / f"test_epoch_{best_epoch}_gt.png"

    return best_epoch, image_path if image_path.exists() else None


def load_result(base_name, split, run_name=None):
    is_ex = run_name is not None
    model_root = f"{base_name}_ex" if is_ex else f"{base_name}_2D"

    embedding_dir = (
        EMBEDDING_ROOT / model_root / run_name
        if is_ex
        else EMBEDDING_ROOT / model_root
    )

    adv_dir = (
        ADV_ROOT / model_root / run_name
        if is_ex
        else ADV_ROOT / model_root
    )

    visualization_dir = (
        VISUALIZATION_ROOT / "embedding" / model_root / run_name
        if is_ex
        else VISUALIZATION_ROOT / "embedding" / model_root
    )

    classifier = (
        load_classifier(embedding_dir / "best_model.pth")
        if is_ex
        else None
    )

    m, a, radius = (
        parse_ma(embedding_dir, run_name)
        if is_ex
        else (None, None, None)
    )

    best_epoch, image_path = find_clean_visualization(
        embedding_dir,
        visualization_dir,
        split,
    )

    return {
        "is_ex": is_ex,
        "m": m,
        "a": a,
        "radius": radius,
        "best_epoch": best_epoch,
        "image_path": image_path,
        "clean": {s: csv_metrics(embedding_dir / f"best_{s}.csv", classifier) for s in ("train", "test")},
        "attack": {
            attack_key: {s: csv_metrics(adv_dir / s / f"{attack_key}.csv", classifier) for s in ("train", "test")}
            for _, attack_key in ATTACKS
        },
    }


def radial_analysis(base_name, split, run_name=None):
    if run_name is None:
        model_name = f"{base_name}_2D"
        embedding_dir = EMBEDDING_ROOT / model_name
        adv_dir = ADV_ROOT / model_name / split
    else:
        model_name = f"{base_name}_ex/{run_name}"
        embedding_dir = EMBEDDING_ROOT / f"{base_name}_ex" / run_name
        adv_dir = ADV_ROOT / f"{base_name}_ex" / run_name / split

    clean = read_csv(embedding_dir / f"best_{split}.csv")

    required = {"filename", "l1", "l2", "label", "pred"}
    if clean.empty or not required.issubset(clean.columns):
        raise RuntimeError(f"필수 열 누락: {model_name} best_{split}.csv")

    clean["key"] = make_keys(clean)
    clean["clean_correct"] = clean["pred"].astype(int) == clean["label"].astype(int)
    clean["section"] = np.nan
    clean = clean.set_index("key", drop=False)

    ranges = {section: {"start": None, "end": None} for section in range(1, NUM_SECTIONS + 1)}
    rates = {attack_key: {section: None for section in range(1, NUM_SECTIONS + 1)} for _, attack_key in ATTACKS}

    correct_keys = clean.index[clean["clean_correct"]]
    for _, attack_key in ATTACKS:
        adv = read_csv(adv_dir / f"{attack_key}.csv")
        needed = {"filename", "label", "pred", "scale_section", "scale_start", "scale_end"}
        if adv.empty or not needed.issubset(adv.columns):
            continue

        adv["key"] = make_keys(adv)
        adv = adv[adv["key"].isin(clean.index)].copy()
        adv["scale_section"] = adv["scale_section"].astype(int)

        for section, group in adv.groupby("scale_section"):
            if 1 <= section <= NUM_SECTIONS:
                ranges[section]["start"] = float(group["scale_start"].iloc[0])
                ranges[section]["end"] = float(group["scale_end"].iloc[0])

        current_sections = adv.set_index("key")["scale_section"]
        previous = clean.loc[current_sections.index, "section"]
        mismatch = previous.notna() & (previous.astype(float) != current_sections.astype(float))
        if mismatch.any():
            raise RuntimeError(f"{model_name}: attack별 scale_section이 서로 다릅니다.")
        clean.loc[current_sections.index, "section"] = current_sections.astype(float)

        vulnerable = adv[adv["key"].isin(correct_keys)].copy()
        vulnerable["error"] = vulnerable["pred"].astype(int) != vulnerable["label"].astype(int)
        grouped = vulnerable.groupby("scale_section")["error"].agg(["count", "sum"])
        for section, group in grouped.iterrows():
            rates[attack_key][int(section)] = float(group["sum"] / group["count"])

    assigned = clean[clean["section"].notna()].copy()
    if assigned.empty:
        raise RuntimeError(f"{model_name}: scale_section이 포함된 adversarial CSV가 없습니다.")

    assigned["section"] = assigned["section"].astype(int)
    total_counts = assigned.groupby("section").size().to_dict()
    correct_counts = assigned[assigned["clean_correct"]].groupby("section").size().to_dict()

    return {
        "ranges": ranges,
        "rates": rates,
        "total_counts": {section: int(total_counts.get(section, 0)) for section in range(1, NUM_SECTIONS + 1)},
        "correct_counts": {section: int(correct_counts.get(section, 0)) for section in range(1, NUM_SECTIONS + 1)},
        "total_n": int(len(assigned)),
        "correct_n": int(assigned["clean_correct"].sum()),
    }


def state_code(clean_correct, adv_correct):
    return clean_correct.astype(int).astype(str) + adv_correct.astype(int).astype(str)


def transition_analysis(base_name, run_name, split):
    base_clean = read_csv(EMBEDDING_ROOT / f"{base_name}_2D" / f"best_{split}.csv")
    ex_clean = read_csv(EMBEDDING_ROOT / f"{base_name}_ex" / run_name / f"best_{split}.csv")
    required_clean = {"filename", "label", "pred"}
    if (
        base_clean.empty or ex_clean.empty
        or not required_clean.issubset(base_clean.columns)
        or not required_clean.issubset(ex_clean.columns)
    ):
        raise RuntimeError(f"{base_name}/{run_name}: clean CSV 필수 열이 없습니다.")

    base_clean["key"] = make_keys(base_clean)
    ex_clean["key"] = make_keys(ex_clean)
    base_clean = base_clean.set_index("key", drop=False)
    ex_clean = ex_clean.set_index("key", drop=False)

    per_section = {
        transition_key: {
            attack_key: {section: {"numerator": 0, "denominator": 0, "rate": None} for section in range(1, NUM_SECTIONS + 1)}
            for _, attack_key in ATTACKS
        }
        for transition_key, *_ in TRANSITIONS
    }
    overall = {
        transition_key: {attack_key: {"numerator": 0, "denominator": 0, "rate": None} for _, attack_key in ATTACKS}
        for transition_key, *_ in TRANSITIONS
    }

    for _, attack_key in ATTACKS:
        base_adv = read_csv(ADV_ROOT / f"{base_name}_2D" / split / f"{attack_key}.csv")
        ex_adv = read_csv(ADV_ROOT / f"{base_name}_ex" / run_name / split / f"{attack_key}.csv")
        needed_adv = {"filename", "label", "pred", "scale_section"}
        if (
            base_adv.empty or ex_adv.empty
            or not needed_adv.issubset(base_adv.columns)
            or not needed_adv.issubset(ex_adv.columns)
        ):
            continue

        base_adv["key"] = make_keys(base_adv)
        ex_adv["key"] = make_keys(ex_adv)
        base_adv = base_adv.set_index("key", drop=False)
        ex_adv = ex_adv.set_index("key", drop=False)

        common_keys = base_clean.index.intersection(ex_clean.index).intersection(base_adv.index).intersection(ex_adv.index)
        if common_keys.empty:
            continue

        labels = base_clean.loc[common_keys, "label"].astype(int)
        comparison = pd.DataFrame(index=common_keys)
        comparison["section"] = base_adv.loc[common_keys, "scale_section"].astype(int)
        comparison["base_state"] = state_code(
            base_clean.loc[common_keys, "pred"].astype(int) == labels,
            base_adv.loc[common_keys, "pred"].astype(int) == labels,
        )
        comparison["ex_state"] = state_code(
            ex_clean.loc[common_keys, "pred"].astype(int) == labels,
            ex_adv.loc[common_keys, "pred"].astype(int) == labels,
        )

        for transition_key, _, base_state, ex_state, _ in TRANSITIONS:
            eligible = comparison["base_state"] == base_state
            matched = eligible & (comparison["ex_state"] == ex_state)
            denominator = int(eligible.sum())
            numerator = int(matched.sum())
            overall[transition_key][attack_key] = {
                "numerator": numerator,
                "denominator": denominator,
                "rate": numerator / denominator if denominator else None,
            }
            for section in range(1, NUM_SECTIONS + 1):
                mask = comparison["section"] == section
                section_den = int((eligible & mask).sum())
                section_num = int((matched & mask).sum())
                per_section[transition_key][attack_key][section] = {
                    "numerator": section_num,
                    "denominator": section_den,
                    "rate": section_num / section_den if section_den else None,
                }

    return {"sections": per_section, "overall": overall}


def configure_model_columns(ws, start_col):
    # 이미지 영역은 유지하고, 우측 성능표만 촘촘하게 구성한다.
    for offset in range(IMAGE_BLOCK_WIDTH):
        ws.column_dimensions[get_column_letter(start_col + offset)].width = IMAGE_COLUMN_WIDTH

    metric_start = start_col + IMAGE_BLOCK_WIDTH
    for offset in range(4):
        ws.column_dimensions[get_column_letter(metric_start + offset)].width = PAIR_COLUMN_WIDTH

    ws.column_dimensions[get_column_letter(metric_start + 4)].width = SPLIT_COLUMN_WIDTH
    for offset in range(5, 8):
        ws.column_dimensions[get_column_letter(metric_start + offset)].width = ACC_COLUMN_WIDTH

    end_col = start_col + MODEL_BLOCK_WIDTH - 1
    ws.column_dimensions[get_column_letter(end_col + 1)].width = BLOCK_GAP


def column_width_to_pixels(width):
    return max(1, int(float(width) * 7 + 5))


def row_height_to_pixels(height):
    return max(1, int(round(float(height) * 96 / 72)))


def image_area_pixels(ws, row1, row2, col1, col2):
    width = sum(column_width_to_pixels(ws.column_dimensions[get_column_letter(col)].width or IMAGE_COLUMN_WIDTH) for col in range(col1, col2 + 1))
    height = sum(row_height_to_pixels(ws.row_dimensions[row].height or STANDARD_ROW_HEIGHT) for row in range(row1, row2 + 1))
    return width, height


def load_trimmed_image(path):
    with PILImage.open(path) as source:
        rgb = source.convert("RGB")
        diff = ImageChops.difference(rgb, PILImage.new("RGB", rgb.size, "white")).convert("L")
        mask = diff.point(lambda value: 255 if value > 8 else 0)
        bbox = mask.getbbox()
        if bbox is not None:
            padding = 8
            left = max(0, bbox[0] - padding)
            top = max(0, bbox[1] - padding)
            right = min(rgb.width, bbox[2] + padding)
            bottom = min(rgb.height, bbox[3] + padding)
            rgb = rgb.crop((left, top, right, bottom))

        temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        temp_path = Path(temp_file.name)
        temp_file.close()
        rgb.save(temp_path, format="PNG")

    TEMP_IMAGE_PATHS.append(temp_path)
    return XLImage(str(temp_path))


def add_centered_image(ws, image, row1, row2, col1, col2):
    area_width, area_height = image_area_pixels(ws, row1, row2, col1, col2)
    max_width = max(1, area_width - 2 * IMAGE_MARGIN_PX)
    max_height = max(1, area_height - 2 * IMAGE_MARGIN_PX)
    scale = min(max_width / image.width, max_height / image.height)
    image.width = max(1, int(round(image.width * scale)))
    image.height = max(1, int(round(image.height * scale)))
    offset_x = max(0, int(round((area_width - image.width) / 2)))
    offset_y = max(0, int(round((area_height - image.height) / 2)))
    image.anchor = OneCellAnchor(
        _from=AnchorMarker(
            col=col1 - 1,
            row=row1 - 1,
            colOff=pixels_to_EMU(offset_x),
            rowOff=pixels_to_EMU(offset_y),
        ),
        ext=XDRPositiveSize2D(cx=pixels_to_EMU(image.width), cy=pixels_to_EMU(image.height)),
    )
    ws.add_image(image)


def add_clean_image(ws, image_start_col, image_end_col, result, split):
    title = f"Clean {split} embedding | Best Epoch {result['best_epoch']}" if result["best_epoch"] is not None else f"Clean {split} embedding | Best Epoch unknown"
    merge_cell(ws, IMAGE_TITLE_ROW, image_start_col, image_end_col, title, FILL_ANALYSIS)
    set_row_height(ws, IMAGE_TITLE_ROW, HEADER_ROW_HEIGHT)

    if result["image_path"] is None:
        print(f"[IMAGE NOT FOUND] {title}")
        merge_vertical_area(ws, IMAGE_ANCHOR_ROW, RESULT_BOTTOM_ROW, image_start_col, image_end_col, "Existing visualization image not found", FILL_GRAY)
        return

    print(f"[IMAGE OK] {result['image_path']}")
    add_centered_image(ws, load_trimmed_image(result["image_path"]), IMAGE_ANCHOR_ROW, RESULT_BOTTOM_ROW, image_start_col, image_end_col)


def build_summary_rows(result):
    rows = [("embedding(best)", "-", s.title(), result["clean"][s]) for s in ("train", "test")]
    rows += [
        ("adversarial", display_name, s.title(), result["attack"][attack_key][s])
        for display_name, attack_key in ATTACKS for s in ("train", "test")
    ]
    return rows


def comparison_fill(value, baseline, default_fill):
    if value is None or baseline is None:
        return default_fill
    if value > baseline + 1e-12:
        return FILL_GAIN
    if value < baseline - 1e-12:
        return FILL_HARM
    return default_fill


def distribute_column_spans(start_col, total_width, item_count):
    """Distribute a fixed table width across a small number of attack columns."""
    base_width, remainder = divmod(total_width, item_count)
    spans = []
    current_col = start_col

    for index in range(item_count):
        width = base_width + (1 if index < remainder else 0)
        spans.append((current_col, current_col + width - 1))
        current_col += width

    return spans


def write_result_block(ws, start_col, title, result, split, baseline_result=None):
    end_col = start_col + MODEL_BLOCK_WIDTH - 1
    image_start_col, image_end_col = start_col, start_col + IMAGE_BLOCK_WIDTH - 1
    metric_start_col, metric_end_col = image_end_col + 1, end_col
    configure_model_columns(ws, start_col)

    merge_cell(ws, 1, start_col, end_col, title, FILL_TITLE)
    ws.cell(1, start_col).font = FONT_TITLE
    set_row_height(ws, 1, TITLE_ROW_HEIGHT)
    add_clean_image(ws, image_start_col, image_end_col, result, split)

    for row, (label, value) in enumerate((("m", result["m"]), ("a", result["a"]), ("r = sqrt(m/a)", result["radius"])), start=2):
        merge_cell(ws, row, metric_start_col, metric_start_col + 3, label if result["is_ex"] else "", FILL_PARAM)
        merge_cell(ws, row, metric_start_col + 4, metric_end_col, None, FILL_PARAM)
        merge_value(ws, row, metric_start_col + 4, metric_start_col + 4, value if result["is_ex"] else "-", None, fmt="0.######" if result["is_ex"] and value is not None else None)
        set_row_height(ws, row)

    headers = [
        ("Metric", metric_start_col, metric_start_col + 1),
        ("Attack", metric_start_col + 2, metric_start_col + 3),
        ("Split", metric_start_col + 4, metric_start_col + 4),
        ("Full ACC", metric_start_col + 5, metric_start_col + 5),
        ("Class ACC", metric_start_col + 6, metric_start_col + 6),
        ("Extra %", metric_start_col + 7, metric_start_col + 7),
    ]
    for text, col1, col2 in headers:
        merge_cell(ws, 5, col1, col2, text, FILL_HEADER)
    set_row_height(ws, 5, HEADER_ROW_HEIGHT)

    summary_rows = build_summary_rows(result)
    baseline_rows = build_summary_rows(baseline_result) if baseline_result is not None else [None] * len(summary_rows)

    row = 6
    for row_index, (metric_name, attack_name, split_name, metric) in enumerate(summary_rows):
        fill = FILL_LIGHT if row % 2 == 0 else None
        merge_value(ws, row, metric_start_col, metric_start_col + 1, metric_name, fill)
        merge_value(ws, row, metric_start_col + 2, metric_start_col + 3, attack_name, fill)
        merge_value(ws, row, metric_start_col + 4, metric_start_col + 4, split_name, fill)
        baseline_metric = baseline_rows[row_index][3] if baseline_rows[row_index] is not None else None
        for offset, key in enumerate(("full_acc", "class_acc", "extra_rate"), start=5):
            value = metric[key]
            cell_fill = fill
            if key in ("full_acc", "class_acc") and baseline_metric is not None:
                cell_fill = comparison_fill(value, baseline_metric[key], fill)
            merge_value(
                ws,
                row,
                metric_start_col + offset,
                metric_start_col + offset,
                value if value is not None else "-",
                cell_fill,
                fmt="0.00%" if value is not None else None,
            )
        set_row_height(ws, row)
        row += 1

    for row in range(IMAGE_ANCHOR_ROW, RESULT_BOTTOM_ROW + 1):
        set_row_height(ws, row)
    return RESULT_BOTTOM_ROW


def add_rate_color_scale(ws, cell_range, positive):
    start_color, end_color = (COLOR_RED, COLOR_GREEN) if positive else (COLOR_GREEN, COLOR_RED)
    ws.conditional_formatting.add(
        cell_range,
        ColorScaleRule(
            start_type="num", start_value=0, start_color=start_color,
            mid_type="num", mid_value=0.5, mid_color=COLOR_YELLOW,
            end_type="num", end_value=1, end_color=end_color,
        ),
    )


def write_analysis(ws, start_row, start_col, model_name, data, split):
    end_col = start_col + MODEL_BLOCK_WIDTH - 1
    merge_cell(ws, start_row, start_col, end_col, f"{model_name} radial adversarial vulnerability ({split})", FILL_ANALYSIS)
    set_row_height(ws, start_row, TITLE_ROW_HEIGHT)

    attack_spans = distribute_column_spans(
        start_col=start_col + 9,
        total_width=MODEL_BLOCK_WIDTH - 9,
        item_count=len(ATTACKS),
    )
    columns = [
        ("Section", start_col, start_col),
        ("Radius Start", start_col + 1, start_col + 2),
        ("Radius End", start_col + 3, start_col + 4),
        ("Total Vectors", start_col + 5, start_col + 5),
        ("Clean Correct / Total", start_col + 6, start_col + 7),
        ("Clean Correct %", start_col + 8, start_col + 8),
    ] + [
        (display_name, col1, col2)
        for (display_name, _), (col1, col2) in zip(ATTACKS, attack_spans)
    ]

    header_row = start_row + 1
    for text, col1, col2 in columns:
        merge_cell(ws, header_row, col1, col2, text, FILL_HEADER)
    set_row_height(ws, header_row, HEADER_ROW_HEIGHT)

    first_data_row = header_row + 1
    row = first_data_row
    for section in range(1, NUM_SECTIONS + 1):
        total = data["total_counts"][section]
        correct = data["correct_counts"][section]
        row_fill = FILL_LIGHT if section % 2 == 0 else None
        fill = FILL_GRAY if total == 0 else row_fill
        values = [
            (start_col, start_col, section, "0"),
            (start_col + 1, start_col + 2, data["ranges"][section]["start"] if data["ranges"][section]["start"] is not None else "-", "0.######" if data["ranges"][section]["start"] is not None else None),
            (start_col + 3, start_col + 4, data["ranges"][section]["end"] if data["ranges"][section]["end"] is not None else "-", "0.######" if data["ranges"][section]["end"] is not None else None),
            (start_col + 5, start_col + 5, total, "0"),
            (start_col + 6, start_col + 7, f"{correct} / {total}" if total else "-", None),
            (start_col + 8, start_col + 8, correct / total if total else "-", "0.00%" if total else None),
        ]
        for col1, col2, value, fmt in values:
            merge_value(ws, row, col1, col2, value, fill, fmt=fmt)
        for (_, attack_key), (col1, col2) in zip(ATTACKS, attack_spans):
            value = data["rates"][attack_key][section]
            merge_value(
                ws,
                row,
                col1,
                col2,
                value if value is not None else "-",
                fill,
                fmt="0.00%" if value is not None else None,
            )
        set_row_height(ws, row)
        row += 1

    last_data_row = row - 1
    clean_col = get_column_letter(start_col + 8)
    add_rate_color_scale(
        ws,
        f"{clean_col}{first_data_row}:{clean_col}{last_data_row}",
        positive=True,
    )
    for col1, _ in attack_spans:
        attack_col = get_column_letter(col1)
        add_rate_color_scale(
            ws,
            f"{attack_col}{first_data_row}:{attack_col}{last_data_row}",
            positive=False,
        )

    total_n, correct_n = data["total_n"], data["correct_n"]
    row += 1
    merge_value(ws, row, start_col, start_col + 2, "Total vectors", FILL_HEADER, True)
    merge_value(ws, row, start_col + 3, start_col + 4, total_n, FILL_CALIB, fmt="0")
    merge_value(ws, row, start_col + 5, start_col + 7, "Clean correct / Total", FILL_HEADER, True)
    merge_value(ws, row, start_col + 8, start_col + 10, f"{correct_n} / {total_n}", FILL_CALIB)
    merge_value(ws, row, start_col + 11, start_col + 13, "Clean Correct %", FILL_HEADER, True)
    merge_value(ws, row, start_col + 14, end_col, correct_n / total_n if total_n else "-", FILL_CALIB, fmt="0.00%" if total_n else None)
    set_row_height(ws, row, HEADER_ROW_HEIGHT)

    return row


def write_transition_table(ws, start_row, start_col, title, data, positive):
    end_col = start_col + MODEL_BLOCK_WIDTH - 1
    merge_cell(ws, start_row, start_col, end_col, title, FILL_ANALYSIS if positive else FILL_CALIB)
    set_row_height(ws, start_row, HEADER_ROW_HEIGHT)

    attack_spans = distribute_column_spans(
        start_col=start_col + 2,
        total_width=MODEL_BLOCK_WIDTH - 2,
        item_count=len(ATTACKS),
    )

    header_row = start_row + 1
    merge_cell(ws, header_row, start_col, start_col + 1, "Section", FILL_HEADER)
    for (display_name, _), (col1, col2) in zip(ATTACKS, attack_spans):
        merge_cell(ws, header_row, col1, col2, display_name, FILL_HEADER)
    set_row_height(ws, header_row, HEADER_ROW_HEIGHT)

    first_data_row = header_row + 1
    row = first_data_row
    for section in range(1, NUM_SECTIONS + 1):
        row_fill = FILL_LIGHT if section % 2 == 0 else None
        merge_value(ws, row, start_col, start_col + 1, section, row_fill, fmt="0")
        for (_, attack_key), (col1, col2) in zip(ATTACKS, attack_spans):
            metric = data["sections"][attack_key][section]
            fill = FILL_GRAY if metric["denominator"] == 0 else row_fill
            merge_value(
                ws,
                row,
                col1,
                col2,
                metric["rate"] if metric["rate"] is not None else "-",
                fill,
                fmt="0.00%" if metric["rate"] is not None else None,
            )
        set_row_height(ws, row)
        row += 1

    merge_value(ws, row, start_col, start_col + 1, "Overall", FILL_HEADER, True)
    for (_, attack_key), (col1, col2) in zip(ATTACKS, attack_spans):
        metric = data["overall"][attack_key]
        fill = FILL_GRAY if metric["denominator"] == 0 else FILL_HEADER
        merge_value(
            ws,
            row,
            col1,
            col2,
            metric["rate"] if metric["rate"] is not None else "-",
            fill,
            True,
            fmt="0.00%" if metric["rate"] is not None else None,
        )
    set_row_height(ws, row, HEADER_ROW_HEIGHT)

    for col1, _ in attack_spans:
        letter = get_column_letter(col1)
        add_rate_color_scale(
            ws,
            f"{letter}{first_data_row}:{letter}{row}",
            positive=positive,
        )
    return row


def write_transition_analysis(ws, start_row, start_col, base_name, run_name, data, split):
    end_col = start_col + MODEL_BLOCK_WIDTH - 1
    merge_cell(ws, start_row, start_col, end_col, f"{base_name}_2D vs {base_name}_ex/{run_name} | four key adversarial transitions ({split})", FILL_TITLE)
    ws.cell(start_row, start_col).font = FONT_TITLE
    set_row_height(ws, start_row, TITLE_ROW_HEIGHT)

    row = start_row + 2
    for transition_key, title, _, _, positive in TRANSITIONS:
        row = write_transition_table(
            ws,
            row,
            start_col,
            title,
            {"sections": data["sections"][transition_key], "overall": data["overall"][transition_key]},
            positive,
        ) + 2
    return row - 2


def output_path_for_split(split, output):
    return Path(output) if output else PROJECT_ROOT / f"summary_adv_{split}.xlsx"


def main():
    args = parse_args()
    split = args.split
    output_path = output_path_for_split(split, args.output)

    base_names = find_base_names()
    if not base_names:
        raise RuntimeError("분석할 *_2D 폴더가 없습니다.")

    workbook = Workbook()
    workbook.remove(workbook.active)

    for base_name in base_names:
        print(f"\n[{base_name}] split={split}")
        ws = workbook.create_sheet(base_name[:31])
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 75

        base_result = load_result(base_name, split)
        entries = [{"title": f"{base_name}_2D", "result": base_result, "run_name": None}]
        entries += [
            {"title": f"{base_name}_ex/{run_name}", "result": load_result(base_name, split, run_name), "run_name": run_name}
            for run_name in find_ex_runs(base_name)
        ]

        max_bottom = RESULT_BOTTOM_ROW
        for index, entry in enumerate(entries):
            start_col = 1 + index * (MODEL_BLOCK_WIDTH + BLOCK_GAP)
            write_result_block(
                ws,
                start_col,
                entry["title"],
                entry["result"],
                split,
                baseline_result=base_result if entry["run_name"] is not None else None,
            )
            detail_start_row = RESULT_BOTTOM_ROW + 3

            if entry["run_name"] is None:
                detail_bottom = write_analysis(
                    ws,
                    detail_start_row,
                    start_col,
                    f"{base_name}_2D",
                    radial_analysis(base_name, split),
                    split,
                )

            else:
                run_name = entry["run_name"]

                radial_bottom = write_analysis(
                    ws,
                    detail_start_row,
                    start_col,
                    f"{base_name}_ex/{run_name}",
                    radial_analysis(base_name, split, run_name),
                    split,
                )

                detail_bottom = write_transition_analysis(
                    ws,
                    radial_bottom + 3,
                    start_col,
                    base_name,
                    run_name,
                    transition_analysis(base_name, run_name, split),
                    split,
                )
            max_bottom = max(max_bottom, detail_bottom)

        for row in range(2, max_bottom + 1):
            set_row_height(ws, row)
        ws.freeze_panes = "A2"
        ws.row_dimensions[1].height = TITLE_ROW_HEIGHT

    workbook.calculation.fullCalcOnLoad = True
    workbook.calculation.forceFullCalc = True
    workbook.calculation.calcMode = "auto"
    workbook.save(output_path)
    print(f"\n저장 완료: {output_path}")

    for temp_path in TEMP_IMAGE_PATHS:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()