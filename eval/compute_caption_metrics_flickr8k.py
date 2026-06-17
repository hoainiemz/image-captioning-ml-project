# eval/compute_caption_metrics_flickr8k.py

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


# ============================================================
# 0. Config - sửa ở đây nếu cần
# ============================================================

PROJECT_ROOT = Path(r"D:\code\image-captioning-coco")

INPUT_DIR = PROJECT_ROOT / "runs" / "eval_outputs" / "flickr8k_test"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "metrics" / "flickr8k_test"
PER_RUN_DIR = OUTPUT_DIR / "per_run"

INPUT_GLOB = "*.jsonl"

SUMMARY_JSON = OUTPUT_DIR / "metrics_summary.json"
SUMMARY_CSV = OUTPUT_DIR / "metrics_summary.csv"

MIN_VALID_ROWS = 1


# ============================================================
# 1. Import pycocoevalcap metrics
# ============================================================

def import_metrics():
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider
    except ImportError as exc:
        raise ImportError(
            "Missing pycocoevalcap. Install it first, for example:\n"
            "!pip install -q pycocoevalcap\n"
            "or:\n"
            "!pip install -q git+https://github.com/salaniz/pycocoevalcap.git"
        ) from exc

    return Bleu, Meteor, Rouge, Cider


# ============================================================
# 2. IO helpers
# ============================================================

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[WARN] Bad JSON skipped: {path}, line={line_idx}")

    return rows


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_csv(rows: List[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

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
        "num_samples",
        "BLEU_1",
        "BLEU_2",
        "BLEU_3",
        "BLEU_4",
        "METEOR",
        "ROUGE_L",
        "CIDEr",
        "source_file",
    ]

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


# ============================================================
# 3. Row parsing
# ============================================================

def clean_caption(text: Any) -> str:
    text = "" if text is None else str(text)
    text = " ".join(text.strip().split())
    return text


def get_prediction(row: Dict[str, Any]) -> str:
    pred = (
        row.get("generated_caption")
        or row.get("prediction")
        or row.get("pred_caption")
        or row.get("caption")
        or row.get("hypothesis")
        or row.get("candidate")
    )
    return clean_caption(pred)


def get_references(row: Dict[str, Any]) -> List[str]:
    refs = (
        row.get("references")
        or row.get("refs")
        or row.get("gt_captions")
        or row.get("reference_captions")
        or row.get("target_captions")
        or row.get("captions")
    )

    if refs is None:
        return []

    if isinstance(refs, str):
        refs = [refs]

    if not isinstance(refs, list):
        return []

    refs = [clean_caption(x) for x in refs]
    refs = [x for x in refs if x]

    return refs


def is_valid_row(row: Dict[str, Any]) -> bool:
    pred = get_prediction(row)
    refs = get_references(row)

    return bool(pred) and len(refs) > 0


def group_rows_by_run(rows: List[Dict[str, Any]], fallback_run_id: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped = defaultdict(list)

    for row in rows:
        run_id = row.get("run_id") or fallback_run_id
        grouped[str(run_id)].append(row)

    return dict(grouped)


# ============================================================
# 4. Metric computation
# ============================================================

def build_gts_res(rows: List[Dict[str, Any]]) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
    """
    pycocoevalcap scorers expect:
        gts = {
            0: ["ref 1", "ref 2", ...],
            1: ["ref 1", "ref 2", ...],
        }

        res = {
            0: ["generated caption"],
            1: ["generated caption"],
        }

    Do NOT wrap captions as {"caption": "..."} here.
    """
    gts: Dict[int, List[str]] = {}
    res: Dict[int, List[str]] = {}

    for idx, row in enumerate(rows):
        pred = get_prediction(row)
        refs = get_references(row)

        gts[idx] = refs
        res[idx] = [pred]

    return gts, res


def compute_scores(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    Bleu, Meteor, Rouge, Cider = import_metrics()

    gts, res = build_gts_res(rows)

    scorers = [
        (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr"),
    ]

    out: Dict[str, float] = {}

    for scorer, method in scorers:
        score, _ = scorer.compute_score(gts, res)

        if isinstance(method, list):
            for name, value in zip(method, score):
                out[name] = float(value)
        else:
            out[method] = float(score)

    return out


def extract_metadata(rows: List[Dict[str, Any]], run_id: str, source_file: Path) -> Dict[str, Any]:
    first = rows[0] if rows else {}

    return {
        "run_id": run_id,
        "model_name": first.get("model_name"),
        "checkpoint": first.get("checkpoint"),
        "train_dataset": first.get("train_dataset"),
        "test_dataset": first.get("test_dataset"),
        "split": first.get("split"),
        "decode_method": first.get("decode_method"),
        "beam_width": first.get("beam_width"),
        "max_new_tokens": first.get("max_new_tokens"),
        "num_samples": len(rows),
        "source_file": str(source_file),
    }


# ============================================================
# 5. Main
# ============================================================

def main() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_RUN_DIR.mkdir(parents=True, exist_ok=True)

    input_files = sorted(INPUT_DIR.glob(INPUT_GLOB))

    print("=" * 80)
    print("[FLICKR8K CAPTION METRICS]")
    print(f"INPUT_DIR  = {INPUT_DIR}")
    print(f"OUTPUT_DIR = {OUTPUT_DIR}")
    print(f"N_FILES    = {len(input_files)}")
    print("=" * 80)

    if len(input_files) == 0:
        raise FileNotFoundError(f"No JSONL files found in: {INPUT_DIR}")

    summary_rows: List[Dict[str, Any]] = []

    for path in input_files:
        rows = load_jsonl(path)
        valid_rows = [row for row in rows if is_valid_row(row)]

        if len(valid_rows) < MIN_VALID_ROWS:
            print(f"[WARN] No valid rows, skipped: {path}")
            continue

        grouped = group_rows_by_run(valid_rows, fallback_run_id=path.stem)

        for run_id, run_rows in grouped.items():
            if len(run_rows) < MIN_VALID_ROWS:
                print(f"[WARN] Empty run skipped: {run_id}")
                continue

            print("-" * 80)
            print(f"[INFO] Computing metrics for run_id={run_id}")
            print(f"[INFO] Source file: {path}")
            print(f"[INFO] Valid rows : {len(run_rows)}")

            metrics = compute_scores(run_rows)
            metadata = extract_metadata(run_rows, run_id=run_id, source_file=path)

            result = {
                **metadata,
                **metrics,
            }

            per_run_path = PER_RUN_DIR / f"{run_id}_metrics.json"
            save_json(result, per_run_path)

            print(f"[OK] Saved per-run metrics -> {per_run_path}")
            print(
                f"[RESULT] {run_id} | "
                f"BLEU_4={result.get('BLEU_4')} | "
                f"METEOR={result.get('METEOR')} | "
                f"ROUGE_L={result.get('ROUGE_L')} | "
                f"CIDEr={result.get('CIDEr')}"
            )

            summary_rows.append(result)

    if len(summary_rows) == 0:
        raise RuntimeError("No metrics were computed. Check input files.")

    # Sort by CIDEr descending, then BLEU_4 descending.
    summary_rows = sorted(
        summary_rows,
        key=lambda x: (
            x.get("CIDEr") if x.get("CIDEr") is not None else -1,
            x.get("BLEU_4") if x.get("BLEU_4") is not None else -1,
        ),
        reverse=True,
    )

    save_json(summary_rows, SUMMARY_JSON)
    save_csv(summary_rows, SUMMARY_CSV)

    print("=" * 80)
    print("[OK] Saved summary JSON:", SUMMARY_JSON)
    print("[OK] Saved summary CSV :", SUMMARY_CSV)
    print("=" * 80)

    print("\n========== SUMMARY ==========")
    for row in summary_rows:
        print(
            f"{row.get('model_name') or row.get('run_id')} | "
            f"BLEU_4={row.get('BLEU_4')} | "
            f"METEOR={row.get('METEOR')} | "
            f"ROUGE_L={row.get('ROUGE_L')} | "
            f"CIDEr={row.get('CIDEr')}"
        )


if __name__ == "__main__":
    main()