# eval/compute_qwen3vl_cosine_flickr30k.py

from __future__ import annotations

import csv
import gc
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


# ============================================================
# 0. Project root
# ============================================================

PROJECT_ROOT = Path("/content")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# 1. Constants
# ============================================================

FLICKR30K_ROOT = Path("/content/flickr30k")
PROCESSED_DIR = FLICKR30K_ROOT / "processed"

SPLIT = "test"

PREDICTION_DIR = Path("/content/predictions_flickr30k")
PREDICTION_GLOB = "*.jsonl"

# Nếu muốn chỉ định thủ công file prediction thì điền ở đây.
PREDICTION_FILES: List[Path] = []

EXCLUDE_SUBSTRINGS: List[str] = []

OUTPUT_DIR = Path("output")

QWEN3VL_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TEXT_BATCH_SIZE = 10
PROMPT = None

MODEL_KWARGS = {
    "torch_dtype": torch.float16,
}

# Nếu auto-find không đúng, set thủ công 2 path này.
# Ví dụ:
# MANIFEST_PATH = PROCESSED_DIR / "test_images.jsonl"
# FEATURE_CACHE_PATH = PROCESSED_DIR / "qwen3vl_embedding_Qwen_Qwen3-VL-Embedding-2B_test_n1000_float16_norm.pt"
MANIFEST_PATH = Path("/content/flickr30k/processed/test_images.jsonl")
FEATURE_CACHE_PATH = Path(
    "/content/flickr30k/processed/qwen3vl_embedding_features/"
    "test_Qwen_Qwen3-VL-Embedding-2B_norm_float16_n1000.pt"
)


# ============================================================
# 2. IO helpers
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc

            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}, got {type(obj)}")

            rows.append(obj)

    return rows


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_torch_load(path: str | Path) -> Any:
    path = Path(path)

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def write_summary_csv(path: str | Path, rows: List[Dict[str, Any]]) -> None:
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
        "num_images",
        "mean_qwen3vl_cosine",
        "std_qwen3vl_cosine",
        "median_qwen3vl_cosine",
        "min_qwen3vl_cosine",
        "max_qwen3vl_cosine",
        "prediction_file",
        "per_image_file",
        "metric_file",
    ]

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def get_prediction_files() -> List[Path]:
    if PREDICTION_FILES:
        files = [Path(p) for p in PREDICTION_FILES]
    else:
        files = sorted(PREDICTION_DIR.glob(PREDICTION_GLOB))

    kept: List[Path] = []

    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"Prediction file not found: {path}")

        lower_name = path.name.lower()

        if any(substr.lower() in lower_name for substr in EXCLUDE_SUBSTRINGS):
            log(f"[SKIP] Excluded prediction file: {path}")
            continue

        kept.append(path)

    if not kept:
        raise FileNotFoundError(
            f"No prediction JSONL files found in {PREDICTION_DIR} with glob={PREDICTION_GLOB}"
        )

    return kept


# ============================================================
# 3. Auto-discovery for Flickr30k manifest/cache
# ============================================================

def find_manifest_path() -> Path:
    if MANIFEST_PATH is not None:
        path = Path(MANIFEST_PATH)
        if not path.exists():
            raise FileNotFoundError(f"MANIFEST_PATH does not exist: {path}")
        return path

    candidates = [
        PROCESSED_DIR / f"{SPLIT}_images.jsonl",
        PROCESSED_DIR / f"{SPLIT}.jsonl",
        PROCESSED_DIR / f"flickr30k_{SPLIT}_images.jsonl",
        PROCESSED_DIR / f"flickr30k_{SPLIT}.jsonl",
        PROCESSED_DIR / f"{SPLIT}_manifest.jsonl",
        PROCESSED_DIR / f"manifest_{SPLIT}.jsonl",
    ]

    for path in candidates:
        if path.exists():
            return path

    jsonl_files = sorted(PROCESSED_DIR.glob("*.jsonl"))
    split_jsonl = [
        p for p in jsonl_files
        if SPLIT.lower() in p.name.lower()
        and ("image" in p.name.lower() or "manifest" in p.name.lower() or SPLIT.lower() in p.name.lower())
    ]

    if split_jsonl:
        log("[WARN] Manifest path auto-selected. Check this is correct:")
        log(f"       {split_jsonl[0]}")
        return split_jsonl[0]

    raise FileNotFoundError(
        "Cannot auto-find Flickr30k manifest JSONL.\n"
        f"Looked under: {PROCESSED_DIR}\n"
        "Set MANIFEST_PATH manually at the top of the script."
    )


def find_feature_cache_path(num_items: int) -> Path:
    if FEATURE_CACHE_PATH is not None:
        path = Path(FEATURE_CACHE_PATH)
        if not path.exists():
            raise FileNotFoundError(f"FEATURE_CACHE_PATH does not exist: {path}")
        return path

    pt_files = sorted(PROCESSED_DIR.glob("*.pt"))

    # Ưu tiên file có qwen3/vl/embedding + split + số lượng ảnh.
    scored: List[Tuple[int, Path]] = []

    for p in pt_files:
        name = p.name.lower()
        score = 0

        if "qwen3" in name:
            score += 10
        if "qwen" in name:
            score += 5
        if "vl" in name:
            score += 3
        if "embedding" in name or "feature" in name or "features" in name:
            score += 3
        if SPLIT.lower() in name:
            score += 5
        if str(num_items) in name:
            score += 4
        if "float16" in name or "fp16" in name:
            score += 1
        if "norm" in name or "normalized" in name:
            score += 1

        if score > 0:
            scored.append((score, p))

    scored = sorted(scored, key=lambda x: x[0], reverse=True)

    # Check file nào load được và có field features đúng shape.
    for score, path in scored:
        try:
            obj = safe_torch_load(path)
            if isinstance(obj, dict) and "features" in obj:
                features = obj["features"]
                if torch.is_tensor(features) and features.ndim == 2 and int(features.shape[0]) == int(num_items):
                    log(f"[INFO] Feature cache auto-selected with score={score}: {path}")
                    return path
        except Exception as exc:
            log(f"[WARN] Failed to inspect cache candidate {path}: {exc}")

    # Fallback: scan toàn bộ .pt.
    for path in pt_files:
        try:
            obj = safe_torch_load(path)
            if isinstance(obj, dict) and "features" in obj:
                features = obj["features"]
                if torch.is_tensor(features) and features.ndim == 2 and int(features.shape[0]) == int(num_items):
                    log(f"[WARN] Feature cache fallback-selected: {path}")
                    return path
        except Exception:
            continue

    raise FileNotFoundError(
        "Cannot auto-find cached Qwen3-VL image features for Flickr30k.\n"
        f"Expected num_items={num_items}, searched under: {PROCESSED_DIR}\n"
        "Set FEATURE_CACHE_PATH manually at the top of the script.\n"
        "This script is cache-only and will NOT extract image features on T4."
    )


# ============================================================
# 4. Key normalization / indexing
# ============================================================

def norm_key(x: Any) -> str:
    if x is None:
        return ""

    s = str(x).strip().replace("\\", "/")

    # Normalize file path to basename for file matching.
    if "/" in s:
        s = s.split("/")[-1]

    return s


def candidate_keys_from_obj(prefix: str, obj: Dict[str, Any]) -> List[str]:
    keys: List[str] = []

    for k in [
        "image_id",
        "id",
        "file_name",
        "filename",
        "image",
        "image_path",
        "path",
    ]:
        if k in obj and obj[k] is not None:
            v = norm_key(obj[k])
            if v:
                keys.append(f"{prefix}::{v}")

                # Also add stem fallback for file names.
                stem = Path(v).stem
                if stem and stem != v:
                    keys.append(f"{prefix}::{stem}")

    # Dùng cả generic key không prefix để tăng khả năng match.
    for k in [
        "image_id",
        "id",
        "file_name",
        "filename",
        "image",
        "image_path",
        "path",
    ]:
        if k in obj and obj[k] is not None:
            v = norm_key(obj[k])
            if v:
                keys.append(f"any::{v}")
                stem = Path(v).stem
                if stem and stem != v:
                    keys.append(f"any::{stem}")

    # De-duplicate giữ thứ tự.
    seen = set()
    out = []
    for key in keys:
        if key not in seen:
            out.append(key)
            seen.add(key)

    return out


def add_index_key(index: Dict[str, torch.Tensor], key: str, feature: torch.Tensor) -> None:
    if key and key not in index:
        index[key] = feature


def load_flickr30k_qwen3vl_image_features() -> Tuple[List[Dict[str, Any]], torch.Tensor, Dict[str, Any]]:
    manifest_path = find_manifest_path()
    items = read_jsonl(manifest_path)

    if not items:
        raise ValueError(f"Empty manifest: {manifest_path}")

    feature_path = find_feature_cache_path(num_items=len(items))
    obj = safe_torch_load(feature_path)

    if not isinstance(obj, dict) or "features" not in obj:
        raise ValueError(f"Invalid feature cache format: {feature_path}")

    features = obj["features"].float().cpu()

    if len(items) != int(features.shape[0]):
        raise RuntimeError(
            f"Manifest/features length mismatch: items={len(items)}, features={tuple(features.shape)}"
        )

    meta = {
        "manifest_path": str(manifest_path),
        "feature_path": str(feature_path),
        "cache_keys": sorted(list(obj.keys())),
    }

    log(f"[OK] Loaded Flickr30k {SPLIT} manifest: {manifest_path}")
    log(f"[OK] Loaded Flickr30k {SPLIT} Qwen3-VL image features: {feature_path}")
    log(f"[OK] Feature shape: {tuple(features.shape)}")
    log(f"[INFO] Cache keys: {meta['cache_keys']}")

    return items, features, meta


def build_image_feature_index(
    items: List[Dict[str, Any]],
    features: torch.Tensor,
    cache_obj_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    index: Dict[str, torch.Tensor] = {}

    for i, item in enumerate(items):
        feature = features[i]

        for key in candidate_keys_from_obj("manifest", item):
            add_index_key(index, key, feature)

    log(f"[OK] Built image feature index with {len(index)} keys.")
    return index


def lookup_image_feature(
    row: Dict[str, Any],
    image_feature_index: Dict[str, torch.Tensor],
) -> torch.Tensor:
    # Ưu tiên exact/generic từ prediction row.
    for key in candidate_keys_from_obj("manifest", row):
        if key in image_feature_index:
            return image_feature_index[key]

    for key in candidate_keys_from_obj("any", row):
        if key in image_feature_index:
            return image_feature_index[key]

    # Fallback trực tiếp các dạng hay gặp.
    image_id = row.get("image_id")
    file_name = row.get("file_name") or row.get("filename") or row.get("image_path")

    raise KeyError(
        "Cannot find cached image embedding for prediction row. "
        f"image_id={image_id!r}, file_name/image_path={file_name!r}. "
        "Check manifest/cache/prediction alignment."
    )


# ============================================================
# 5. Qwen3-VL text encoder
# ============================================================

def build_sentence_transformer() -> Any:
    from sentence_transformers import SentenceTransformer

    log(f"[INFO] Loading Qwen3-VL text encoder: {QWEN3VL_MODEL_NAME}")
    log(f"[INFO] DEVICE={DEVICE}, MODEL_KWARGS={MODEL_KWARGS}")

    try:
        model = SentenceTransformer(
            QWEN3VL_MODEL_NAME,
            device=DEVICE,
            model_kwargs=MODEL_KWARGS,
            trust_remote_code=True,
        )
    except TypeError:
        model = SentenceTransformer(
            QWEN3VL_MODEL_NAME,
            device=DEVICE,
            model_kwargs=MODEL_KWARGS,
        )

    model.eval()
    return model


def encode_text_batch(
    text_encoder: Any,
    batch_texts: List[str],
) -> torch.Tensor:
    encode_kwargs: Dict[str, Any] = {
        "batch_size": len(batch_texts),
        "convert_to_tensor": True,
        "normalize_embeddings": False,
        "show_progress_bar": False,
    }

    if PROMPT is not None:
        encode_kwargs["prompt"] = str(PROMPT)

    with torch.inference_mode():
        try:
            embeddings = text_encoder.encode(batch_texts, **encode_kwargs)
        except TypeError:
            encode_kwargs.pop("prompt", None)
            embeddings = text_encoder.encode(batch_texts, **encode_kwargs)

    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected embeddings [B,D], got shape={tuple(embeddings.shape)}")

    return embeddings.detach().cpu().float()


def encode_texts_in_chunks(
    text_encoder: Any,
    captions: List[str],
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []

    for start in tqdm(
        range(0, len(captions), TEXT_BATCH_SIZE),
        desc="Text embedding batches",
        leave=False,
    ):
        batch_texts = captions[start : start + TEXT_BATCH_SIZE]

        emb = encode_text_batch(
            text_encoder=text_encoder,
            batch_texts=batch_texts,
        )

        chunks.append(emb)

        del emb
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.cat(chunks, dim=0)


# ============================================================
# 6. Metric
# ============================================================

def cosine_diag(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
) -> torch.Tensor:
    if image_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors, got image={tuple(image_features.shape)}, "
            f"text={tuple(text_features.shape)}"
        )

    if image_features.shape != text_features.shape:
        raise ValueError(
            f"Feature shape mismatch: image={tuple(image_features.shape)}, "
            f"text={tuple(text_features.shape)}"
        )

    image_features = F.normalize(image_features.float(), p=2, dim=-1)
    text_features = F.normalize(text_features.float(), p=2, dim=-1)

    return (image_features * text_features).sum(dim=-1)


def safe_std(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(statistics.stdev(values))


def make_summary(
    rows: List[Dict[str, Any]],
    scores: List[float],
    prediction_file: Path,
    per_image_file: Path,
    metric_file: Path,
) -> Dict[str, Any]:
    first = rows[0]

    return {
        "run_id": first.get("run_id", prediction_file.stem),
        "model_name": first.get("model_name", ""),
        "checkpoint": first.get("checkpoint", ""),
        "train_dataset": first.get("train_dataset", ""),
        "test_dataset": first.get("test_dataset", "flickr30k"),
        "split": first.get("split", SPLIT),
        "decode_method": first.get("decode_method", ""),
        "beam_width": first.get("beam_width", ""),
        "num_images": len(scores),
        "mean_qwen3vl_cosine": float(statistics.mean(scores)),
        "std_qwen3vl_cosine": safe_std(scores),
        "median_qwen3vl_cosine": float(statistics.median(scores)),
        "min_qwen3vl_cosine": float(min(scores)),
        "max_qwen3vl_cosine": float(max(scores)),
        "prediction_file": str(prediction_file),
        "per_image_file": str(per_image_file),
        "metric_file": str(metric_file),
    }


def print_recoverable_ranking(summaries: List[Dict[str, Any]], title: str) -> None:
    summaries = sorted(
        summaries,
        key=lambda x: x["mean_qwen3vl_cosine"],
        reverse=True,
    )

    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)

    log("Ranking by mean_qwen3vl_cosine:")
    for row in summaries:
        log(
            f"  {row['run_id']:<65} "
            f"mean={row['mean_qwen3vl_cosine']:.6f} "
            f"std={row['std_qwen3vl_cosine']:.6f} "
            f"median={row['median_qwen3vl_cosine']:.6f} "
            f"n={row['num_images']}"
        )

    log("\nRECOVERABLE_CSV_START")
    log("run_id,mean_qwen3vl_cosine,std_qwen3vl_cosine,median_qwen3vl_cosine,num_images")
    for row in summaries:
        log(
            f"{row['run_id']},"
            f"{row['mean_qwen3vl_cosine']:.6f},"
            f"{row['std_qwen3vl_cosine']:.6f},"
            f"{row['median_qwen3vl_cosine']:.6f},"
            f"{row['num_images']}"
        )
    log("RECOVERABLE_CSV_END")

    log("=" * 90 + "\n")


# ============================================================
# 7. Main computation per file
# ============================================================

def compute_one_file(
    prediction_file: Path,
    image_feature_index: Dict[str, torch.Tensor],
    text_encoder: Any,
) -> Dict[str, Any]:
    log(f"\n[INFO] Processing: {prediction_file}")

    rows = read_jsonl(prediction_file)

    if not rows:
        raise ValueError(f"Prediction file is empty: {prediction_file}")

    captions = [
        str(row.get("generated_caption", "") or "").strip()
        for row in rows
    ]

    image_features = torch.stack(
        [lookup_image_feature(row, image_feature_index) for row in rows],
        dim=0,
    ).float().cpu()

    log(f"[INFO] Encoding {len(captions)} generated captions with Qwen3-VL...")
    log(f"[INFO] Real TEXT_BATCH_SIZE = {TEXT_BATCH_SIZE}")

    text_features = encode_texts_in_chunks(
        text_encoder=text_encoder,
        captions=captions,
    )

    scores_tensor = cosine_diag(image_features, text_features)
    scores = [float(x) for x in scores_tensor.cpu().tolist()]

    per_image_rows: List[Dict[str, Any]] = []
    for row, score in zip(rows, scores):
        out = dict(row)
        out["qwen3vl_cosine"] = score
        out["qwen3vl_metric"] = {
            "name": "qwen3vl_cosine",
            "formula": (
                "dot(l2_normalize(qwen3vl_image_embedding), "
                "l2_normalize(qwen3vl_text_embedding(generated_caption)))"
            ),
            "image_embedding": "cached Qwen/Qwen3-VL-Embedding-2B image embedding",
            "text_embedding": "Qwen/Qwen3-VL-Embedding-2B generated-caption embedding",
        }
        per_image_rows.append(out)

    per_image_file = OUTPUT_DIR / "per_image" / f"{prediction_file.stem}_qwen3vl_cosine.jsonl"
    metric_file = OUTPUT_DIR / "per_run" / f"{prediction_file.stem}_qwen3vl_cosine_metrics.json"

    summary = make_summary(
        rows=rows,
        scores=scores,
        prediction_file=prediction_file,
        per_image_file=per_image_file,
        metric_file=metric_file,
    )

    metric_obj = {
        "metric_name": "qwen3vl_cosine",
        "qwen3vl_model_name": QWEN3VL_MODEL_NAME,
        "dataset": "flickr30k",
        "split": SPLIT,
        "formula": (
            "cos(image, generated_caption) = "
            "dot(l2_normalize(qwen3vl_image_embedding), "
            "l2_normalize(qwen3vl_text_embedding(generated_caption)))"
        ),
        "summary": summary,
    }

    write_jsonl(per_image_file, per_image_rows)
    write_json(metric_file, metric_obj)

    log(
        "[OK] "
        f"{summary['run_id']} | "
        f"mean={summary['mean_qwen3vl_cosine']:.6f} | "
        f"std={summary['std_qwen3vl_cosine']:.6f} | "
        f"median={summary['median_qwen3vl_cosine']:.6f} | "
        f"n={summary['num_images']}"
    )

    del image_features, text_features, scores_tensor
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# ============================================================
# 8. Entry point
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_files = get_prediction_files()

    log("[INFO] Config")
    log(f"  PROJECT_ROOT: {PROJECT_ROOT}")
    log(f"  FLICKR30K_ROOT: {FLICKR30K_ROOT}")
    log(f"  PROCESSED_DIR: {PROCESSED_DIR}")
    log(f"  SPLIT: {SPLIT}")
    log(f"  PREDICTION_DIR: {PREDICTION_DIR}")
    log(f"  OUTPUT_DIR: {OUTPUT_DIR}")
    log(f"  MODEL: {QWEN3VL_MODEL_NAME}")
    log(f"  DEVICE: {DEVICE}")
    log(f"  TEXT_BATCH_SIZE: {TEXT_BATCH_SIZE}")
    log(f"  MODEL_KWARGS: {MODEL_KWARGS}")

    log("\n[INFO] Prediction files:")
    for path in prediction_files:
        log(f"  - {path}")

    items, image_features, cache_meta = load_flickr30k_qwen3vl_image_features()
    image_feature_index = build_image_feature_index(items, image_features, cache_meta)

    text_encoder = build_sentence_transformer()

    summaries: List[Dict[str, Any]] = []

    for prediction_file in tqdm(prediction_files, desc="Prediction files"):
        summary = compute_one_file(
            prediction_file=prediction_file,
            image_feature_index=image_feature_index,
            text_encoder=text_encoder,
        )
        summaries.append(summary)

        # In partial ranking sau mỗi file để lỡ session die vẫn còn số đã tính.
        print_recoverable_ranking(
            summaries,
            title="PARTIAL Flickr30k Qwen3-VL cosine ranking",
        )

        summary_json_partial = OUTPUT_DIR / "metrics_summary_qwen3vl_cosine_partial.json"
        summary_csv_partial = OUTPUT_DIR / "metrics_summary_qwen3vl_cosine_partial.csv"

        sorted_partial = sorted(
            summaries,
            key=lambda x: x["mean_qwen3vl_cosine"],
            reverse=True,
        )
        write_json(summary_json_partial, sorted_partial)
        write_summary_csv(summary_csv_partial, sorted_partial)

    summaries = sorted(
        summaries,
        key=lambda x: x["mean_qwen3vl_cosine"],
        reverse=True,
    )

    summary_json = OUTPUT_DIR / "metrics_summary_qwen3vl_cosine.json"
    summary_csv = OUTPUT_DIR / "metrics_summary_qwen3vl_cosine.csv"

    write_json(summary_json, summaries)
    write_summary_csv(summary_csv, summaries)

    log("\n[DONE] Flickr30k Qwen3-VL cosine metric")
    log(f"[OK] Summary JSON -> {summary_json}")
    log(f"[OK] Summary CSV  -> {summary_csv}")

    print_recoverable_ranking(
        summaries,
        title="FINAL Flickr30k Qwen3-VL cosine ranking",
    )


if __name__ == "__main__":
    main()