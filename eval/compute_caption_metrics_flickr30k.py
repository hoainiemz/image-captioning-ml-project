# eval/compute_caption_metrics_flickr30k.py

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# 0. Config
# ============================================================

PROJECT_ROOT = Path("D:/code/image-captioning-coco")

EVAL_OUTPUT_DIR = PROJECT_ROOT / "runs" / "eval_outputs" / "flickr30k_test"
METRICS_DIR = PROJECT_ROOT / "runs" / "metrics" / "flickr30k_test"
PER_RUN_DIR = METRICS_DIR / "per_run"

# Nếu muốn compute một file cụ thể thì điền path ở đây.
# Nếu để None, script sẽ compute tất cả *.jsonl trong EVAL_OUTPUT_DIR.
# PREDICTION_JSONL_PATH: Optional[Path] = (
#     EVAL_OUTPUT_DIR / "featured_resnet_lstm_flickr30k_greedy.jsonl",
# )
PREDICTION_JSONL_PATH = None

# Nếu Java/METEOR lỗi thì đổi thành False.
COMPUTE_METEOR = True

# Field trong prediction JSONL.
PREDICTION_KEYS = ["prediction", "generated_caption", "caption"]
REFERENCE_KEYS = ["references", "all_captions"]


# ============================================================
# 1. Dependencies
# ============================================================

def import_coco_metrics():
    try:
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider
    except ImportError as exc:
        raise ImportError(
            "Missing pycocoevalcap. Install it with:\n"
            "    pip install pycocoevalcap"
        ) from exc

    return PTBTokenizer, Bleu, Meteor, Rouge, Cider


# ============================================================
# 2. Helpers
# ============================================================

def clean_text(text: Any) -> str:
    text = "" if text is None else str(text)
    text = text.strip()
    text = " ".join(text.split())
    return text


def sanitize_filename(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)
    text = text.strip("_")
    return text or "run"


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_idx}") from exc

    return rows


def get_first_existing(row: Dict[str, Any], keys: List[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def get_prediction(row: Dict[str, Any]) -> str:
    prediction = get_first_existing(row, PREDICTION_KEYS)

    if prediction is None:
        raise KeyError(
            f"Prediction row must contain one of: {PREDICTION_KEYS}"
        )

    return clean_text(prediction)


def get_references(row: Dict[str, Any]) -> List[str]:
    refs = get_first_existing(row, REFERENCE_KEYS)

    if refs is None:
        raise KeyError(
            f"Prediction row must contain one of: {REFERENCE_KEYS}"
        )

    if isinstance(refs, str):
        refs = [refs]

    if not isinstance(refs, list):
        raise TypeError(f"references must be list[str] or str, got {type(refs)}")

    refs = [clean_text(x) for x in refs]
    refs = [x for x in refs if x]

    if len(refs) == 0:
        raise ValueError("Each prediction row must contain at least one non-empty reference")

    return refs


def safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None

    try:
        return float(x)
    except Exception:
        return None


def extract_metadata(
    rows: List[Dict[str, Any]],
    prediction_path: Path,
) -> Dict[str, Any]:
    first = rows[0] if rows else {}

    run_id = first.get("run_id") or prediction_path.stem
    model_name = first.get("model_name") or "unknown"

    return {
        "run_id": str(run_id),
        "model_name": str(model_name),
        "prediction_file": str(prediction_path),
        "checkpoint": first.get("checkpoint"),
        "init_checkpoint": first.get("init_checkpoint"),
        "train_dataset": first.get("train_dataset", "flickr30k"),
        "test_dataset": first.get("test_dataset", "flickr30k"),
        "split": first.get("split", "test"),
        "decode_method": first.get("decode_method"),
        "beam_width": first.get("beam_width"),
        "max_new_tokens": first.get("max_new_tokens"),
        "backbone_name": first.get("backbone_name"),
        "image_feature_dim": first.get("image_feature_dim"),
        "embed_dim": first.get("embed_dim"),
        "hidden_dim": first.get("hidden_dim"),
        "num_layers": first.get("num_layers"),
    }


def build_metric_inputs(
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[int, List[Dict[str, str]]], Dict[int, List[Dict[str, str]]]]:
    gts: Dict[int, List[Dict[str, str]]] = {}
    res: Dict[int, List[Dict[str, str]]] = {}

    for idx, row in enumerate(rows):
        prediction = get_prediction(row)
        references = get_references(row)

        gts[idx] = [{"caption": ref} for ref in references]
        res[idx] = [{"caption": prediction}]

    return gts, res


# ============================================================
# 3. Metric computation
# ============================================================

def compute_metrics(
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, Optional[float]], Dict[str, str]]:
    PTBTokenizer, Bleu, Meteor, Rouge, Cider = import_coco_metrics()

    gts, res = build_metric_inputs(rows)

    print("[INFO] Tokenizing captions with PTBTokenizer...")
    tokenizer = PTBTokenizer()
    gts_tok = tokenizer.tokenize(gts)
    res_tok = tokenizer.tokenize(res)

    metrics: Dict[str, Optional[float]] = {
        "BLEU_1": None,
        "BLEU_2": None,
        "BLEU_3": None,
        "BLEU_4": None,
        "METEOR": None,
        "ROUGE_L": None,
        "CIDEr": None,
    }

    errors: Dict[str, str] = {}

    print("[INFO] Computing BLEU...")
    try:
        score, _ = Bleu(4).compute_score(gts_tok, res_tok)
        metrics["BLEU_1"] = safe_float(score[0])
        metrics["BLEU_2"] = safe_float(score[1])
        metrics["BLEU_3"] = safe_float(score[2])
        metrics["BLEU_4"] = safe_float(score[3])
    except Exception as exc:
        errors["BLEU"] = repr(exc)
        print(f"[WARN] BLEU failed: {exc}")

    if COMPUTE_METEOR:
        print("[INFO] Computing METEOR...")
        meteor_scorer = None

        try:
            meteor_scorer = Meteor()
            score, _ = meteor_scorer.compute_score(gts_tok, res_tok)
            metrics["METEOR"] = safe_float(score)
        except Exception as exc:
            errors["METEOR"] = repr(exc)
            print(f"[WARN] METEOR failed: {exc}")
        finally:
            try:
                if meteor_scorer is not None:
                    meteor_scorer.meteor_p.kill()
            except Exception:
                pass
    else:
        print("[INFO] Skipping METEOR because COMPUTE_METEOR=False.")
        errors["METEOR"] = "Skipped"

    print("[INFO] Computing ROUGE-L...")
    try:
        score, _ = Rouge().compute_score(gts_tok, res_tok)
        metrics["ROUGE_L"] = safe_float(score)
    except Exception as exc:
        errors["ROUGE_L"] = repr(exc)
        print(f"[WARN] ROUGE-L failed: {exc}")

    print("[INFO] Computing CIDEr...")
    try:
        score, _ = Cider().compute_score(gts_tok, res_tok)
        metrics["CIDEr"] = safe_float(score)
    except Exception as exc:
        errors["CIDEr"] = repr(exc)
        print(f"[WARN] CIDEr failed: {exc}")

    return metrics, errors


# ============================================================
# 4. Save per-run and summary
# ============================================================

def compute_one_file(prediction_path: str | Path) -> Dict[str, Any]:
    prediction_path = Path(prediction_path)

    if not prediction_path.exists():
        raise FileNotFoundError(f"Prediction JSONL not found: {prediction_path}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PER_RUN_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(prediction_path)

    if len(rows) == 0:
        raise ValueError(f"Prediction JSONL is empty: {prediction_path}")

    meta = extract_metadata(rows, prediction_path)

    print("=" * 100)
    print(f"Computing metrics for: {prediction_path}")
    print(f"Run ID: {meta['run_id']}")
    print(f"Model : {meta['model_name']}")
    print(f"N     : {len(rows)}")
    print("=" * 100)

    metrics, errors = compute_metrics(rows)

    result = {
        **meta,
        "num_samples": len(rows),
        "metrics": metrics,
        "errors": errors,
    }

    per_run_name = sanitize_filename(meta["run_id"]) + "_metrics.json"
    per_run_path = PER_RUN_DIR / per_run_name

    with per_run_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saved per-run metrics -> {per_run_path}")
    print("[RESULT]")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    return result


def flatten_result(result: Dict[str, Any]) -> Dict[str, Any]:
    metrics = result.get("metrics", {})

    return {
        "run_id": result.get("run_id"),
        "model_name": result.get("model_name"),
        "train_dataset": result.get("train_dataset"),
        "test_dataset": result.get("test_dataset"),
        "split": result.get("split"),
        "decode_method": result.get("decode_method"),
        "beam_width": result.get("beam_width"),
        "max_new_tokens": result.get("max_new_tokens"),
        "num_samples": result.get("num_samples"),
        "BLEU_1": metrics.get("BLEU_1"),
        "BLEU_2": metrics.get("BLEU_2"),
        "BLEU_3": metrics.get("BLEU_3"),
        "BLEU_4": metrics.get("BLEU_4"),
        "METEOR": metrics.get("METEOR"),
        "ROUGE_L": metrics.get("ROUGE_L"),
        "CIDEr": metrics.get("CIDEr"),
        "checkpoint": result.get("checkpoint"),
        "prediction_file": result.get("prediction_file"),
    }


def rebuild_summary() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    if not PER_RUN_DIR.exists():
        print(f"[WARN] PER_RUN_DIR does not exist: {PER_RUN_DIR}")
        return rows

    for path in sorted(PER_RUN_DIR.glob("*_metrics.json")):
        with path.open("r", encoding="utf-8") as f:
            result = json.load(f)

        rows.append(flatten_result(result))

    summary_json_path = METRICS_DIR / "metrics_summary.json"
    summary_csv_path = METRICS_DIR / "metrics_summary.csv"

    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "run_id",
        "model_name",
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
        "checkpoint",
        "prediction_file",
    ]

    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print(f"[OK] Updated summary JSON -> {summary_json_path}")
    print(f"[OK] Updated summary CSV  -> {summary_csv_path}")

    return rows


# ============================================================
# 5. Main
# ============================================================

def get_prediction_files() -> List[Path]:
    if PREDICTION_JSONL_PATH is not None:
        return [Path(PREDICTION_JSONL_PATH)]

    if not EVAL_OUTPUT_DIR.exists():
        raise FileNotFoundError(f"EVAL_OUTPUT_DIR not found: {EVAL_OUTPUT_DIR}")

    return sorted(EVAL_OUTPUT_DIR.glob("*.jsonl"))


def main() -> None:
    prediction_files = get_prediction_files()

    if len(prediction_files) == 0:
        raise FileNotFoundError(f"No prediction JSONL found in: {EVAL_OUTPUT_DIR}")

    print("[INFO] Prediction files:")
    for path in prediction_files:
        print(" -", path)

    for prediction_path in prediction_files:
        compute_one_file(prediction_path)

    rebuild_summary()

    print("\nDone.")
    print("Metrics dir:", METRICS_DIR)
    print("Per-run dir:", PER_RUN_DIR)


if __name__ == "__main__":
    main()