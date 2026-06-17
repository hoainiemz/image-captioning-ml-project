# eval/compute_qwen3vl_cosine_coco.py

from __future__ import annotations

import csv
import gc
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


# ============================================================
# 0. Project root
# ============================================================

PROJECT_ROOT = Path("/kaggle/input/models/hoainiem/captioning/pytorch/default/1")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datamodules.coco_qwen3vl_embedding_feature_datamodule import (  # noqa: E402
    CocoQwen3VLEmbeddingFeatureDataModule,
    load_jsonl,
    _build_sentence_transformer,
)


# ============================================================
# 1. Constants
# ============================================================

COCO_ROOT = Path("/kaggle/input/datasets/hoainiem/coco-2017")
PROCESSED_DIR = COCO_ROOT / "processed"

SPLIT = "val"

PREDICTION_DIR = Path("/kaggle/input/datasets/hoainiem/coco-predictions")
PREDICTION_GLOB = "*.jsonl"

# Nếu muốn chỉ định thủ công thì điền list ở đây.
# Ví dụ:
# PREDICTION_FILES = [
#     PREDICTION_DIR / "blip_predictions.jsonl",
# ]
PREDICTION_FILES: List[Path] = []

# Nếu sau này muốn loại file nào đó thì thêm substring vào đây.
EXCLUDE_SUBSTRINGS: List[str] = []

OUTPUT_DIR = Path("/kaggle/working/qwen3vl_cosine_coco")

QWEN3VL_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Phải khớp với setting lúc cache ảnh.
NORMALIZE_IMAGE_FEATURE_CACHE = True
CACHE_DTYPE = "float16"
IMAGE_INPUT_FORMAT = "dict_path"
PROMPT = None

# Không còn dùng để extract ảnh trong script này.
# Giữ lại chỉ để khởi tạo datamodule đúng signature.
FEATURE_BATCH_SIZE = 1
NUM_WORKERS = 0

# Đây mới là batch size thật cho text embedding.
# T4 nên để 1 hoặc 2.
TEXT_BATCH_SIZE = 1

# T4 nên ép fp16, không nên để "auto".
MODEL_KWARGS = {
    "torch_dtype": torch.float16,
}


# ============================================================
# 2. IO helpers
# ============================================================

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
            print(f"[SKIP] Excluded prediction file: {path}")
            continue

        kept.append(path)

    if not kept:
        raise FileNotFoundError(
            f"No prediction JSONL files found in {PREDICTION_DIR} with glob={PREDICTION_GLOB}"
        )

    return kept


# ============================================================
# 3. Load cached Qwen3-VL image features only
# ============================================================

def build_qwen3vl_datamodule() -> CocoQwen3VLEmbeddingFeatureDataModule:
    """
    Chỉ khởi tạo datamodule để lấy manifest path và cache path.
    Không gọi prepare_data(), không gọi setup(), không extract ảnh.
    """

    dm = CocoQwen3VLEmbeddingFeatureDataModule(
        coco_root=COCO_ROOT,
        processed_dir=PROCESSED_DIR,
        model_name=QWEN3VL_MODEL_NAME,
        batch_size=32,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle_train=False,
        check_image_files=False,
        create_flat_csv=False,
        train_sample_size=None,
        val_sample_size=None,
        caption_mode="first",
        normalize_features=NORMALIZE_IMAGE_FEATURE_CACHE,
        cache_dtype=CACHE_DTYPE,
        pin_memory=True,
        device=DEVICE,
        image_input_format=IMAGE_INPUT_FORMAT,
        prompt=PROMPT,
        model_kwargs=MODEL_KWARGS,
    )

    return dm


def load_coco_qwen3vl_image_features() -> Tuple[List[Dict[str, Any]], torch.Tensor]:
    """
    Load COCO val image embeddings đã cache.

    Quan trọng:
        - Không gọi dm.setup()
        - Không gọi dm._load_or_extract_features()
        - Nếu cache thiếu thì raise lỗi ngay
    """

    dm = build_qwen3vl_datamodule()

    if SPLIT == "val":
        manifest_path = dm.val_manifest_path
    elif SPLIT == "train":
        manifest_path = dm.train_manifest_path
    else:
        raise ValueError("SPLIT must be 'train' or 'val' for COCO.")

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing manifest: {manifest_path}\n"
            "Kaggle input is read-only, so this script will not build manifests."
        )

    items = load_jsonl(manifest_path)

    feature_path = dm._cache_path(SPLIT, len(items))  # noqa: SLF001
    print(f"[INFO] Expected cached Qwen3-VL image features: {feature_path}")

    if not feature_path.exists():
        raise FileNotFoundError(
            "Missing cached Qwen3-VL image features.\n"
            "This script is intentionally cache-only on Kaggle T4 to avoid OOM.\n"
            f"Expected cache: {feature_path}"
        )

    obj = safe_torch_load(feature_path)

    features = obj["features"].float().cpu()

    if len(items) != int(features.shape[0]):
        raise RuntimeError(
            f"Manifest/features length mismatch: items={len(items)}, features={tuple(features.shape)}"
        )

    expected_ids = [item["image_id"] for item in items]
    cached_ids = obj.get("image_ids", [])

    if list(cached_ids) != list(expected_ids):
        raise RuntimeError(
            "Cached image features do not match current manifest order.\n"
            f"Feature cache: {feature_path}"
        )

    print(f"[OK] Loaded COCO {SPLIT} Qwen3-VL image features: {tuple(features.shape)}")
    return items, features


def build_image_feature_index(
    items: List[Dict[str, Any]],
    features: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Index kép:
        id::<image_id>       -> feature
        file::<file_name>    -> feature

    Dùng image_id là chính, file_name là fallback.
    """

    index: Dict[str, torch.Tensor] = {}

    for i, item in enumerate(items):
        image_id = item.get("image_id")
        file_name = item.get("file_name")
        feature = features[i]

        if image_id is not None:
            index[f"id::{str(image_id)}"] = feature

        if file_name:
            index[f"file::{str(file_name)}"] = feature

    return index


def lookup_image_feature(
    row: Dict[str, Any],
    image_feature_index: Dict[str, torch.Tensor],
) -> torch.Tensor:
    image_id = row.get("image_id")
    file_name = row.get("file_name")

    if image_id is not None:
        key = f"id::{str(image_id)}"
        if key in image_feature_index:
            return image_feature_index[key]

    if file_name:
        key = f"file::{str(file_name)}"
        if key in image_feature_index:
            return image_feature_index[key]

    raise KeyError(
        "Cannot find cached image embedding for row: "
        f"image_id={image_id!r}, file_name={file_name!r}"
    )


# ============================================================
# 4. Text embedding with real chunking
# ============================================================

def encode_text_batch(
    text_encoder: Any,
    batch_texts: List[str],
) -> torch.Tensor:
    """
    Encode đúng một batch nhỏ.
    Không dùng _encode_with_sentence_transformer vì helper đó set batch_size=len(inputs).
    """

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
# 5. Cosine metric
# ============================================================

def cosine_diag(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
) -> torch.Tensor:
    """
    Per sample:
        score_i = dot(
            l2_normalize(image_features_i),
            l2_normalize(text_features_i)
        )
    """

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
        "test_dataset": first.get("test_dataset", ""),
        "split": first.get("split", ""),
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


# ============================================================
# 6. Main computation per prediction file
# ============================================================

def compute_one_file(
    prediction_file: Path,
    image_feature_index: Dict[str, torch.Tensor],
    text_encoder: Any,
) -> Dict[str, Any]:
    print(f"\n[INFO] Processing: {prediction_file}")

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

    print(f"[INFO] Encoding {len(captions)} generated captions with Qwen3-VL...")
    print(f"[INFO] Real TEXT_BATCH_SIZE = {TEXT_BATCH_SIZE}")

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

    print(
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
# 7. Entry point
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_files = get_prediction_files()

    print("[INFO] Config")
    print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"  COCO_ROOT: {COCO_ROOT}")
    print(f"  PROCESSED_DIR: {PROCESSED_DIR}")
    print(f"  SPLIT: {SPLIT}")
    print(f"  PREDICTION_DIR: {PREDICTION_DIR}")
    print(f"  OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"  MODEL: {QWEN3VL_MODEL_NAME}")
    print(f"  DEVICE: {DEVICE}")
    print(f"  NORMALIZE_IMAGE_FEATURE_CACHE: {NORMALIZE_IMAGE_FEATURE_CACHE}")
    print(f"  CACHE_DTYPE: {CACHE_DTYPE}")
    print(f"  IMAGE_INPUT_FORMAT: {IMAGE_INPUT_FORMAT}")
    print(f"  TEXT_BATCH_SIZE: {TEXT_BATCH_SIZE}")
    print(f"  MODEL_KWARGS: {MODEL_KWARGS}")

    print("\n[INFO] Prediction files:")
    for path in prediction_files:
        print(f"  - {path}")

    items, image_features = load_coco_qwen3vl_image_features()
    image_feature_index = build_image_feature_index(items, image_features)

    print(f"\n[INFO] Loading Qwen3-VL text encoder: {QWEN3VL_MODEL_NAME}")
    text_encoder = _build_sentence_transformer(
        model_name=QWEN3VL_MODEL_NAME,
        device=DEVICE,
        model_kwargs=MODEL_KWARGS,
    )
    text_encoder.eval()

    summaries: List[Dict[str, Any]] = []

    for prediction_file in tqdm(prediction_files, desc="Prediction files"):
        summary = compute_one_file(
            prediction_file=prediction_file,
            image_feature_index=image_feature_index,
            text_encoder=text_encoder,
        )
        summaries.append(summary)

    summaries = sorted(
        summaries,
        key=lambda x: x["mean_qwen3vl_cosine"],
        reverse=True,
    )

    summary_json = OUTPUT_DIR / "metrics_summary_qwen3vl_cosine.json"
    summary_csv = OUTPUT_DIR / "metrics_summary_qwen3vl_cosine.csv"

    write_json(summary_json, summaries)
    write_summary_csv(summary_csv, summaries)

    print("\n[DONE] Qwen3-VL cosine metric")
    print(f"[OK] Summary JSON -> {summary_json}")
    print(f"[OK] Summary CSV  -> {summary_csv}")

    print("\nRanking by mean_qwen3vl_cosine:")
    for row in summaries:
        print(
            f"  {row['run_id']:<65} "
            f"mean={row['mean_qwen3vl_cosine']:.6f} "
            f"std={row['std_qwen3vl_cosine']:.6f} "
            f"median={row['median_qwen3vl_cosine']:.6f} "
            f"n={row['num_images']}"
        )


if __name__ == "__main__":
    main()