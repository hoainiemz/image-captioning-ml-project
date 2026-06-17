# eval/compute_caption_metrics.py

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Config
# ============================================================

INPUT_JSONL_PATHS = [
    PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "featured_resnet_lstm_coco_greedy.jsonl",

    # Sau này thêm các file khác vào đây:
    PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "resnet_lstm_coco_greedy.jsonl",
    PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "adaptive_attention_coco_greedy.jsonl",
    PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "clipcap_official_transformer_coco_greedy.jsonl",
    PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "clipcap_coco_greedy.jsonl",
    PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "blip_predictions.jsonl",
    PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "qwen3vl_embedding_cap_coco_greedy.jsonl"
]

# Có thể dùng glob nếu muốn:
# INPUT_JSONL_PATHS = [
#     PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val" / "*.jsonl",
# ]

OUTPUT_DIR = PROJECT_ROOT / "runs" / "metrics" / "coco_val"
PER_RUN_JSON_DIR = OUTPUT_DIR / "per_run"
SUMMARY_CSV_PATH = OUTPUT_DIR / "metrics_summary.csv"
SUMMARY_JSON_PATH = OUTPUT_DIR / "metrics_summary.json"

USE_METEOR = True

# Nếu True, mỗi lần chạy sẽ ghi lại summary mới từ đầu.
# Nếu False, sẽ append vào file CSV cũ.
OVERWRITE_SUMMARY = True

# Có thể là None, "CIDEr", "BLEU_4", "METEOR", "ROUGE_L"
SORT_BY: Optional[str] = "CIDEr"
SORT_DESCENDING = True


# ============================================================
# Text normalization
# ============================================================

def normalize_caption(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        text = "emptycaption"

    return text


# ============================================================
# Input loading
# ============================================================

def expand_input_paths(paths: List[str | Path]) -> List[Path]:
    expanded: List[Path] = []

    for path in paths:
        path = Path(path)

        if any(ch in str(path) for ch in ["*", "?", "["]):
            matched = sorted(path.parent.glob(path.name))
            expanded.extend(matched)
        else:
            expanded.append(path)

    unique_paths: List[Path] = []
    seen = set()

    for path in expanded:
        path = path.resolve()
        if path not in seen:
            unique_paths.append(path)
            seen.add(path)

    return unique_paths


def load_eval_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


def build_gts_res(
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[Any, List[str]], Dict[Any, List[str]], List[Dict[str, Any]]]:
    gts: Dict[Any, List[str]] = {}
    res: Dict[Any, List[str]] = {}
    kept_rows: List[Dict[str, Any]] = []

    duplicate_count = 0

    for idx, row in enumerate(rows):
        image_id = row.get("image_id", idx)

        if image_id in gts:
            duplicate_count += 1
            image_id = f"{image_id}__dup_{idx}"

        pred = row.get("generated_caption", "")
        refs = row.get("references", [])

        if not isinstance(refs, list):
            refs = []

        refs = [str(r).strip() for r in refs if str(r).strip()]

        if len(refs) == 0:
            continue

        gts[image_id] = [normalize_caption(r) for r in refs]
        res[image_id] = [normalize_caption(pred)]
        kept_rows.append(row)

    if duplicate_count > 0:
        print(f"[WARN] Found duplicate image_id rows: {duplicate_count}")

    return gts, res, kept_rows


# ============================================================
# Metrics
# ============================================================

def compute_metrics(
    gts: Dict[Any, List[str]],
    res: Dict[Any, List[str]],
    use_meteor: bool = True,
) -> Dict[str, Optional[float]]:
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider
    except ImportError as exc:
        raise ImportError(
            "Missing pycocoevalcap. Install with:\n"
            "pip install pycocoevalcap"
        ) from exc

    metrics: Dict[str, Optional[float]] = {}

    print("[INFO] Computing BLEU...")
    bleu_scorer = Bleu(4)
    bleu_scores, _ = bleu_scorer.compute_score(gts, res)

    metrics["BLEU_1"] = float(bleu_scores[0])
    metrics["BLEU_2"] = float(bleu_scores[1])
    metrics["BLEU_3"] = float(bleu_scores[2])
    metrics["BLEU_4"] = float(bleu_scores[3])

    if use_meteor:
        print("[INFO] Computing METEOR...")
        try:
            from pycocoevalcap.meteor.meteor import Meteor

            meteor_scorer = Meteor()
            meteor_score, _ = meteor_scorer.compute_score(gts, res)
            metrics["METEOR"] = float(meteor_score)
        except Exception as exc:
            print(f"[WARN] METEOR failed: {repr(exc)}")
            print("[WARN] Continue without METEOR.")
            metrics["METEOR"] = None
    else:
        metrics["METEOR"] = None

    print("[INFO] Computing ROUGE-L...")
    rouge_scorer = Rouge()
    rouge_score, _ = rouge_scorer.compute_score(gts, res)
    metrics["ROUGE_L"] = float(rouge_score)

    print("[INFO] Computing CIDEr...")
    cider_scorer = Cider()
    cider_score, _ = cider_scorer.compute_score(gts, res)
    metrics["CIDEr"] = float(cider_score)

    return metrics


# ============================================================
# Metadata and output
# ============================================================

def extract_run_metadata(rows: List[Dict[str, Any]], input_path: Path) -> Dict[str, Any]:
    first = rows[0] if rows else {}

    return {
        "run_id": first.get("run_id", input_path.stem),
        "model_name": first.get("model_name", input_path.stem),
        "checkpoint": first.get("checkpoint"),
        "train_dataset": first.get("train_dataset"),
        "test_dataset": first.get("test_dataset"),
        "split": first.get("split"),
        "decode_method": first.get("decode_method"),
        "beam_width": first.get("beam_width"),
        "max_new_tokens": first.get("max_new_tokens"),
    }


def make_summary_row(
    input_path: Path,
    num_rows: int,
    num_valid_images: int,
    metadata: Dict[str, Any],
    metrics: Dict[str, Optional[float]],
) -> Dict[str, Any]:
    return {
        "run_id": metadata.get("run_id"),
        "model_name": metadata.get("model_name"),
        "checkpoint": metadata.get("checkpoint"),
        "train_dataset": metadata.get("train_dataset"),
        "test_dataset": metadata.get("test_dataset"),
        "split": metadata.get("split"),
        "decode_method": metadata.get("decode_method"),
        "beam_width": metadata.get("beam_width"),
        "max_new_tokens": metadata.get("max_new_tokens"),
        "num_rows": int(num_rows),
        "num_valid_images": int(num_valid_images),
        "BLEU_1": metrics.get("BLEU_1"),
        "BLEU_2": metrics.get("BLEU_2"),
        "BLEU_3": metrics.get("BLEU_3"),
        "BLEU_4": metrics.get("BLEU_4"),
        "METEOR": metrics.get("METEOR"),
        "ROUGE_L": metrics.get("ROUGE_L"),
        "CIDEr": metrics.get("CIDEr"),
        "input_path": str(input_path),
    }


def save_per_run_json(
    input_path: Path,
    row: Dict[str, Any],
    metadata: Dict[str, Any],
    metrics: Dict[str, Optional[float]],
) -> None:
    PER_RUN_JSON_DIR.mkdir(parents=True, exist_ok=True)

    run_id = str(metadata.get("run_id") or input_path.stem)
    safe_run_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run_id)

    output_path = PER_RUN_JSON_DIR / f"{safe_run_id}_metrics.json"

    obj = {
        "input_path": str(input_path),
        "metadata": metadata,
        "num_rows": row["num_rows"],
        "num_valid_images": row["num_valid_images"],
        "metrics": metrics,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saved per-run metrics -> {output_path}")


def save_summary_csv(rows: List[Dict[str, Any]]) -> None:
    SUMMARY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "run_id",
        "model_name",
        "checkpoint",
        "train_dataset",
        "test_dataset",
        "split",
        "decode_method",
        "beam_width",
        "max_new_tokens",
        "num_rows",
        "num_valid_images",
        "BLEU_1",
        "BLEU_2",
        "BLEU_3",
        "BLEU_4",
        "METEOR",
        "ROUGE_L",
        "CIDEr",
        "input_path",
    ]

    mode = "w" if OVERWRITE_SUMMARY else "a"
    write_header = OVERWRITE_SUMMARY or not SUMMARY_CSV_PATH.exists()

    with open(SUMMARY_CSV_PATH, mode, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    print(f"[OK] Saved summary CSV -> {SUMMARY_CSV_PATH}")


def save_summary_json(rows: List[Dict[str, Any]]) -> None:
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saved summary JSON -> {SUMMARY_JSON_PATH}")


def sort_summary_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if SORT_BY is None:
        return rows

    def key_fn(row: Dict[str, Any]) -> float:
        value = row.get(SORT_BY)
        if value is None:
            return float("-inf")
        return float(value)

    return sorted(rows, key=key_fn, reverse=SORT_DESCENDING)


# ============================================================
# Main
# ============================================================

def main() -> None:
    input_paths = expand_input_paths(INPUT_JSONL_PATHS)

    if len(input_paths) == 0:
        raise RuntimeError("No input JSONL paths found.")

    print("========== INPUT FILES ==========")
    for path in input_paths:
        print(path)

    summary_rows: List[Dict[str, Any]] = []

    for input_path in input_paths:
        print("\n" + "=" * 80)
        print(f"[INFO] Evaluating: {input_path}")
        print("=" * 80)

        if not input_path.exists():
            print(f"[WARN] File not found, skipped: {input_path}")
            continue

        rows = load_eval_jsonl(input_path)
        print(f"[INFO] Loaded rows: {len(rows)}")

        gts, res, kept_rows = build_gts_res(rows)
        print(f"[INFO] Valid image predictions: {len(kept_rows)}")

        if len(kept_rows) == 0:
            print(f"[WARN] No valid rows, skipped: {input_path}")
            continue

        metadata = extract_run_metadata(kept_rows, input_path)

        metrics = compute_metrics(
            gts=gts,
            res=res,
            use_meteor=USE_METEOR,
        )

        row = make_summary_row(
            input_path=input_path,
            num_rows=len(rows),
            num_valid_images=len(kept_rows),
            metadata=metadata,
            metrics=metrics,
        )

        print("\n========== RESULT ==========")
        print(f"run_id: {row['run_id']}")
        print(f"model_name: {row['model_name']}")
        print(f"num_valid_images: {row['num_valid_images']}")

        for metric_name in ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "METEOR", "ROUGE_L", "CIDEr"]:
            value = row.get(metric_name)
            if value is None:
                print(f"{metric_name}: None")
            else:
                print(f"{metric_name}: {value:.6f}")

        save_per_run_json(
            input_path=input_path,
            row=row,
            metadata=metadata,
            metrics=metrics,
        )

        summary_rows.append(row)

    if len(summary_rows) == 0:
        raise RuntimeError("No metrics were computed. Check input files.")

    summary_rows = sort_summary_rows(summary_rows)

    save_summary_csv(summary_rows)
    save_summary_json(summary_rows)

    print("\n========== SUMMARY ==========")
    for row in summary_rows:
        cider = row.get("CIDEr")
        bleu4 = row.get("BLEU_4")
        meteor = row.get("METEOR")
        rouge = row.get("ROUGE_L")

        print(
            f"{row.get('model_name')} | "
            f"BLEU_4={bleu4 if bleu4 is not None else 'None'} | "
            f"METEOR={meteor if meteor is not None else 'None'} | "
            f"ROUGE_L={rouge if rouge is not None else 'None'} | "
            f"CIDEr={cider if cider is not None else 'None'}"
        )


if __name__ == "__main__":
    main()