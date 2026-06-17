# eval/eval_blip_flickr8k.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration


# ============================================================
# 0. Config
# ============================================================

MODEL_NAME = "Salesforce/blip-image-captioning-base"

FLICKR8K_ROOT = Path("/content/flickr8k")
MANIFEST_PATH = FLICKR8K_ROOT / "processed" / "test_images.jsonl"

OUTPUT_JSON = Path("/content/runs/eval_outputs/flickr8k_test/blip_flickr8k_beam3.json")
OUTPUT_JSONL = Path("/content/runs/eval_outputs/flickr8k_test/blip_flickr8k_beam3.jsonl")

RUN_ID = "blip_base_coco_ckpt_flickr8k_test_beam3"
REPORT_MODEL_NAME = "blip_base"
CHECKPOINT = MODEL_NAME

TRAIN_DATASET = "coco2017"
TEST_DATASET = "flickr8k"
SPLIT = "test"

BATCH_SIZE = 128
NUM_BEAMS = 3
MAX_NEW_TOKENS = 20
MIN_LENGTH = 5

USE_FP16 = True
LIMIT: Optional[int] = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 1. IO helpers
# ============================================================

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    items: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    return items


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
        return x


# ============================================================
# 2. Flickr8k helpers
# ============================================================

def load_flickr8k_items(manifest_path: str | Path) -> List[Dict[str, Any]]:
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Flickr8k manifest not found: {manifest_path}")

    items = load_jsonl(manifest_path)

    valid_items = []
    for item in items:
        image_id = item.get("image_id")
        file_name = item.get("file_name")
        image_path = item.get("image_path")
        captions = item.get("captions", [])

        if image_id is None or file_name is None:
            continue

        if image_path is None:
            image_path = f"Images/{file_name}"

        captions = [clean_caption(x) for x in captions]
        captions = [x for x in captions if x]

        valid_items.append(
            {
                "image_id": image_id,
                "file_name": str(file_name),
                "image_path": str(image_path).replace("\\", "/"),
                "references": captions,
            }
        )

    return valid_items


def resolve_image_path(flickr8k_root: str | Path, item: Dict[str, Any]) -> Path:
    flickr8k_root = Path(flickr8k_root)

    image_path = item.get("image_path")
    file_name = item.get("file_name")

    candidates = []

    if image_path is not None:
        candidates.append(flickr8k_root / str(image_path))

    if file_name is not None:
        candidates.append(flickr8k_root / "Images" / str(file_name))
        candidates.append(flickr8k_root / str(file_name))

    for p in candidates:
        if p.exists():
            return p

    return candidates[0] if candidates else flickr8k_root / "Images" / str(file_name)


def make_metric_row(
    item: Dict[str, Any],
    generated_caption: str,
) -> Dict[str, Any]:
    decode_method = "greedy" if NUM_BEAMS is None or NUM_BEAMS <= 1 else "beam"
    beam_width = None if decode_method == "greedy" else NUM_BEAMS

    return {
        "run_id": RUN_ID,
        "model_name": REPORT_MODEL_NAME,
        "checkpoint": CHECKPOINT,
        "train_dataset": TRAIN_DATASET,
        "test_dataset": TEST_DATASET,
        "split": SPLIT,
        "decode_method": decode_method,
        "beam_width": beam_width,
        "max_new_tokens": MAX_NEW_TOKENS,

        "image_id": to_int_if_possible(item["image_id"]),
        "file_name": item["file_name"],
        "image_path": item["image_path"],

        "generated_caption": clean_caption(generated_caption),
        "references": [clean_caption(x) for x in item.get("references", []) if clean_caption(x)],
    }


# ============================================================
# 3. BLIP inference
# ============================================================

@torch.no_grad()
def generate_blip_captions(
    items: List[Dict[str, Any]],
    flickr8k_root: str | Path,
    model_name: str,
    output_json: str | Path,
    output_jsonl: str | Path,
    batch_size: int,
    num_beams: int,
    max_new_tokens: int,
    min_length: int,
    device: str,
    use_fp16: bool,
) -> None:
    use_fp16 = bool(use_fp16 and device.startswith("cuda"))

    print("[INFO] Loading BLIP processor/model:", model_name)

    processor = BlipProcessor.from_pretrained(model_name)

    model = BlipForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
    )

    model.to(device)
    model.eval()

    coco_style_rows = []
    metric_rows = []
    missing = []
    no_refs = []

    for start in tqdm(range(0, len(items), batch_size), desc="BLIP Flickr8k inference"):
        batch_items = items[start : start + batch_size]

        pil_images = []
        valid_items = []

        for item in batch_items:
            img_path = resolve_image_path(
                flickr8k_root=flickr8k_root,
                item=item,
            )

            if not img_path.exists():
                missing.append(
                    {
                        "image_id": item.get("image_id"),
                        "file_name": item.get("file_name"),
                        "image_path": item.get("image_path"),
                        "expected_path": str(img_path),
                    }
                )
                continue

            image = Image.open(img_path).convert("RGB")
            pil_images.append(image)
            valid_items.append(item)

        if not pil_images:
            continue

        inputs = processor(
            images=pil_images,
            return_tensors="pt",
            padding=True,
        ).to(device)

        if use_fp16:
            inputs["pixel_values"] = inputs["pixel_values"].half()

        generated_ids = model.generate(
            **inputs,
            num_beams=num_beams,
            max_length=max_new_tokens,
            min_length=min_length,
        )

        captions = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )

        for item, caption in zip(valid_items, captions):
            caption = clean_caption(caption)

            refs = item.get("references", [])
            if len(refs) == 0:
                no_refs.append(
                    {
                        "image_id": item.get("image_id"),
                        "file_name": item.get("file_name"),
                    }
                )

            coco_style_rows.append(
                {
                    "image_id": to_int_if_possible(item["image_id"]),
                    "caption": caption,
                }
            )

            metric_rows.append(
                make_metric_row(
                    item=item,
                    generated_caption=caption,
                )
            )

    output_json = Path(output_json)
    output_jsonl = Path(output_jsonl)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coco_style_rows, f, ensure_ascii=False, indent=2)

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for row in metric_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if missing:
        missing_path = output_json.with_suffix(".missing_images.json")
        with open(missing_path, "w", encoding="utf-8") as f:
            json.dump(missing, f, ensure_ascii=False, indent=2)

        print(f"[WARN] Missing images: {len(missing)}")
        print(f"[WARN] Saved missing list to: {missing_path}")

    if no_refs:
        no_refs_path = output_json.with_suffix(".no_refs.json")
        with open(no_refs_path, "w", encoding="utf-8") as f:
            json.dump(no_refs, f, ensure_ascii=False, indent=2)

        print(f"[WARN] Images without references: {len(no_refs)}")
        print(f"[WARN] Saved no-ref list to: {no_refs_path}")

    print(f"[OK] Saved BLIP JSON to : {output_json}")
    print(f"[OK] Saved metric JSONL: {output_jsonl}")
    print(f"[OK] Number of predictions: {len(metric_rows)}")

    if metric_rows:
        print("\n[DEBUG] First JSONL row:")
        print(json.dumps(metric_rows[0], ensure_ascii=False, indent=2))


# ============================================================
# 4. Main
# ============================================================

def main() -> None:
    items = load_flickr8k_items(MANIFEST_PATH)

    if LIMIT is not None:
        items = items[: int(LIMIT)]

    print("=" * 80)
    print("[BLIP FLICKR8K EVAL CONFIG]")
    print(f"MODEL_NAME     = {MODEL_NAME}")
    print(f"FLICKR8K_ROOT  = {FLICKR8K_ROOT}")
    print(f"MANIFEST_PATH  = {MANIFEST_PATH}")
    print(f"OUTPUT_JSON    = {OUTPUT_JSON}")
    print(f"OUTPUT_JSONL   = {OUTPUT_JSONL}")
    print(f"RUN_ID         = {RUN_ID}")
    print(f"REPORT_MODEL   = {REPORT_MODEL_NAME}")
    print(f"BATCH_SIZE     = {BATCH_SIZE}")
    print(f"NUM_BEAMS      = {NUM_BEAMS}")
    print(f"MAX_NEW_TOKENS = {MAX_NEW_TOKENS}")
    print(f"MIN_LENGTH     = {MIN_LENGTH}")
    print(f"DEVICE         = {DEVICE}")
    print(f"USE_FP16       = {USE_FP16}")
    print(f"LIMIT          = {LIMIT}")
    print(f"N_IMAGES       = {len(items)}")
    print("=" * 80)

    generate_blip_captions(
        items=items,
        flickr8k_root=FLICKR8K_ROOT,
        model_name=MODEL_NAME,
        output_json=OUTPUT_JSON,
        output_jsonl=OUTPUT_JSONL,
        batch_size=BATCH_SIZE,
        num_beams=NUM_BEAMS,
        max_new_tokens=MAX_NEW_TOKENS,
        min_length=MIN_LENGTH,
        device=DEVICE,
        use_fp16=USE_FP16,
    )


if __name__ == "__main__":
    main()