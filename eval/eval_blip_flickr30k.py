# eval/eval_blip_flickr30k.py

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration


# ============================================================
# 0. Project root
# ============================================================

PROJECT_ROOT = Path("/content/image-captioning-coco")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datamodules.flickr30k_resnet_feature_datamodule import (
    prepare_flickr30k_processed,
    load_jsonl,
)


# ============================================================
# 1. Config
# ============================================================

MODEL_NAME = "Salesforce/blip-image-captioning-base"

FLICKR30K_ROOT = Path("/content/flickr30k")
FLICKR30K_PROCESSED_DIR = FLICKR30K_ROOT / "processed"
MANIFEST_PATH = FLICKR30K_PROCESSED_DIR / "test_images.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "runs" / "eval_outputs" / "flickr30k_test"
OUTPUT_JSON = OUTPUT_DIR / "blip_flickr30k_beam3.json"
OUTPUT_JSONL = OUTPUT_DIR / "blip_flickr30k_beam3.jsonl"

RUN_ID = "blip_base_coco_ckpt_flickr30k_test_beam3"
REPORT_MODEL_NAME = "blip_base"
CHECKPOINT = MODEL_NAME

# BLIP HF captioning checkpoint thường được dùng như released pretrained/COCO-caption checkpoint.
# Vì không train trên Flickr30k, nhớ ghi rõ trong report là checkpoint-based evaluation.
TRAIN_DATASET = "coco2017"
TEST_DATASET = "flickr30k"
SPLIT = "test"

BATCH_SIZE = 64
NUM_BEAMS = 3
MAX_NEW_TOKENS = 20
MIN_LENGTH = 5

USE_FP16 = True
LIMIT: Optional[int] = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 2. Helpers
# ============================================================

def clean_caption(text: Any) -> str:
    text = "" if text is None else str(text)
    text = " ".join(text.strip().split())

    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")

    return text.strip()


def to_int_if_possible(x: Any) -> Any:
    try:
        return int(x)
    except Exception:
        return str(x)


def resolve_image_path(item: Dict[str, Any]) -> Path:
    if item.get("abs_image_path"):
        path = Path(str(item["abs_image_path"]))
        if path.exists():
            return path

    image_path = Path(str(item.get("image_path", "")))

    if image_path.is_absolute():
        return image_path

    return FLICKR30K_ROOT / image_path


def ensure_manifest() -> None:
    if MANIFEST_PATH.exists():
        print(f"[OK] Found manifest: {MANIFEST_PATH}")
        return

    print("[INFO] Flickr30k processed manifest not found. Building processed files...")

    prepare_flickr30k_processed(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        check_files=True,
        force_rebuild=False,
    )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Cannot find manifest after prepare_data: {MANIFEST_PATH}")


def make_metric_row(
    item: Dict[str, Any],
    prediction: str,
) -> Dict[str, Any]:
    image_id = item["image_id"]
    file_name = item["file_name"]
    image_path = item.get("image_path", "")
    abs_image_path = item.get("abs_image_path", "")
    references = item.get("captions", [])

    return {
        "run_id": RUN_ID,
        "model_name": REPORT_MODEL_NAME,
        "checkpoint": CHECKPOINT,
        "init_checkpoint": None,

        "train_dataset": TRAIN_DATASET,
        "test_dataset": TEST_DATASET,
        "split": SPLIT,

        "decode_method": "beam",
        "beam_width": NUM_BEAMS,
        "max_new_tokens": MAX_NEW_TOKENS,

        "model_family": "BLIP",
        "hf_model_name": MODEL_NAME,
        "use_fp16": bool(USE_FP16 and DEVICE.startswith("cuda")),

        "image_id": to_int_if_possible(image_id),
        "file_name": str(file_name),
        "image_path": str(image_path),
        "abs_image_path": str(abs_image_path),

        # Metric script mới ưu tiên field này.
        "prediction": prediction,

        # Backward compatibility với eval cũ.
        "generated_caption": prediction,

        "references": references,
    }


# ============================================================
# 3. BLIP inference
# ============================================================

@torch.no_grad()
def generate_blip_predictions() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ensure_manifest()

    items = load_jsonl(MANIFEST_PATH)

    if LIMIT is not None:
        items = items[: int(LIMIT)]

    print("=" * 100)
    print("BLIP Flickr30k evaluation")
    print("=" * 100)
    print("MODEL_NAME:", MODEL_NAME)
    print("DEVICE:", DEVICE)
    print("MANIFEST_PATH:", MANIFEST_PATH)
    print("N_IMAGES:", len(items))
    print("OUTPUT_JSON:", OUTPUT_JSON)
    print("OUTPUT_JSONL:", OUTPUT_JSONL)
    print("=" * 100)

    use_fp16 = bool(USE_FP16 and DEVICE.startswith("cuda"))

    processor = BlipProcessor.from_pretrained(MODEL_NAME)

    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
    )

    model.to(DEVICE)
    model.eval()

    if OUTPUT_JSON.exists():
        OUTPUT_JSON.unlink()

    if OUTPUT_JSONL.exists():
        OUTPUT_JSONL.unlink()

    coco_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []

    missing_images: List[Dict[str, Any]] = []

    for start in tqdm(range(0, len(items), BATCH_SIZE), desc="BLIP inference"):
        batch_items = items[start : start + BATCH_SIZE]

        pil_images = []
        valid_items = []

        for item in batch_items:
            image_path = resolve_image_path(item)

            if not image_path.exists():
                missing_images.append(
                    {
                        "image_id": item.get("image_id"),
                        "file_name": item.get("file_name"),
                        "expected_path": str(image_path),
                    }
                )
                continue

            image = Image.open(image_path).convert("RGB")
            pil_images.append(image)
            valid_items.append(item)

        if len(pil_images) == 0:
            continue

        inputs = processor(
            images=pil_images,
            return_tensors="pt",
            padding=True,
        ).to(DEVICE)

        if use_fp16:
            inputs["pixel_values"] = inputs["pixel_values"].half()

        generated_ids = model.generate(
            **inputs,
            num_beams=NUM_BEAMS,
            max_length=MAX_NEW_TOKENS,
            min_length=MIN_LENGTH,
        )

        captions = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )

        for item, caption in zip(valid_items, captions):
            prediction = clean_caption(caption)

            image_id = item["image_id"]

            coco_rows.append(
                {
                    "image_id": to_int_if_possible(image_id),
                    "caption": prediction,
                }
            )

            metric_row = make_metric_row(
                item=item,
                prediction=prediction,
            )
            metric_rows.append(metric_row)

            with OUTPUT_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metric_row, ensure_ascii=False) + "\n")

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(coco_rows, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saved COCO-style JSON -> {OUTPUT_JSON}")
    print(f"[OK] Saved metric JSONL    -> {OUTPUT_JSONL}")
    print(f"[OK] Total predictions     -> {len(metric_rows)}")

    if len(missing_images) > 0:
        missing_path = OUTPUT_DIR / "blip_flickr30k_missing_images.json"
        with missing_path.open("w", encoding="utf-8") as f:
            json.dump(missing_images, f, ensure_ascii=False, indent=2)
        print(f"[WARN] Missing images: {len(missing_images)} -> {missing_path}")

    if len(metric_rows) > 0:
        print("\n[DEBUG] First prediction row:")
        print(json.dumps(metric_rows[0], ensure_ascii=False, indent=2))


# ============================================================
# 4. Main
# ============================================================

if __name__ == "__main__":
    generate_blip_predictions()