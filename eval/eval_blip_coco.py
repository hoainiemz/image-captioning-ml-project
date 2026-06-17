import json
from pathlib import Path
from typing import Optional
from collections import defaultdict

import torch
from PIL import Image
from tqdm import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration


# ============================================================
# 0. Config - sửa ở đây
# ============================================================

MODEL_NAME = "Salesforce/blip-image-captioning-base"

IMAGES_DIR = "/content/coco2017/val2017"
ANN_JSON = "/content/coco2017/annotations/captions_val2017.json"

# Nếu eval toàn bộ ANN_JSON thì để None.
# Nếu có split file đúng test set của ClipCap thì điền path.
SPLIT_FILE = None
# SPLIT_FILE = r"D:\code\image-captioning-coco\data\your_test_split.json"

OUTPUT_JSON = "/content/runs/blip/blip_predictions.json"
OUTPUT_JSONL = "/content/runs/blip/blip_predictions.jsonl"

# Metadata để giống format các model cũ
RUN_ID = "blip_base_coco_ckpt_coco_val_beam3"
REPORT_MODEL_NAME = "blip_base"
CHECKPOINT = MODEL_NAME
TRAIN_DATASET = "coco2017"
TEST_DATASET = "coco2017"
SPLIT = "val"

BATCH_SIZE = 128
NUM_BEAMS = 3
MAX_NEW_TOKENS = 20
MIN_LENGTH = 5

USE_FP16 = True
LIMIT = None  # debug thì đặt 20, chạy full thì để None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 1. Load COCO annotation + references
# ============================================================

def load_coco_data(ann_json: str):
    with open(ann_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "images" not in data:
        raise ValueError("ANN_JSON must contain key 'images'.")

    images = []

    for item in data["images"]:
        image_id = item.get("id", item.get("image_id"))
        file_name = item.get("file_name", item.get("filename"))

        if image_id is None or file_name is None:
            continue

        images.append({
            "image_id": image_id,
            "file_name": file_name,
        })

    refs_by_id = defaultdict(list)

    for ann in data.get("annotations", []):
        image_id = ann.get("image_id")
        caption = ann.get("caption")

        if image_id is None or caption is None:
            continue

        caption = str(caption).strip()
        if caption:
            refs_by_id[str(image_id)].append(caption)

    return images, refs_by_id


# ============================================================
# 2. Optional split filter
# ============================================================

def load_split_filter(split_file: Optional[str]):
    if split_file is None:
        return None, None

    path = Path(split_file)

    image_ids = set()
    file_names = set()

    def add_item(x):
        if isinstance(x, dict):
            for k in ["image_id", "id", "cocoid"]:
                if k in x:
                    image_ids.add(str(x[k]))

            for k in ["file_name", "filename", "image", "image_name"]:
                if k in x:
                    file_names.add(str(x[k]))
        else:
            image_ids.add(str(x))

    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    add_item(json.loads(line))
        return image_ids, file_names

    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        for x in obj:
            add_item(x)

    elif isinstance(obj, dict):
        for key in ["image_ids", "test_image_ids", "ids"]:
            if key in obj:
                for x in obj[key]:
                    add_item(x)

        for key in ["images", "samples", "data"]:
            if key in obj:
                for x in obj[key]:
                    add_item(x)

    return image_ids, file_names


def filter_images(images, split_file: Optional[str]):
    image_ids, file_names = load_split_filter(split_file)

    if image_ids is None and file_names is None:
        return images

    filtered = []

    for item in images:
        image_id = str(item["image_id"])
        file_name = str(item["file_name"])

        if image_id in image_ids or file_name in file_names:
            filtered.append(item)

    return filtered


# ============================================================
# 3. Image path resolver
# ============================================================

def resolve_image_path(images_dir: str, file_name: str, image_id=None):
    images_dir = Path(images_dir)

    p = images_dir / file_name
    if p.exists():
        return p

    # fallback COCO style: 000000397133.jpg
    if image_id is not None:
        try:
            p2 = images_dir / f"{int(image_id):012d}.jpg"
            if p2.exists():
                return p2
        except Exception:
            pass

    return p


def make_relative_image_path(images_dir: str, file_name: str):
    """
    Match old format:
    image_path: "val2017/000000397133.jpg"
    """
    split_folder = Path(images_dir).name
    return str(Path(split_folder) / file_name).replace("\\", "/")


# ============================================================
# 4. Output row đúng format cũ
# ============================================================

def to_int_if_possible(x):
    try:
        return int(x)
    except Exception:
        return x


def make_metric_row(image_id, file_name, generated_caption, references):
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

        "image_id": to_int_if_possible(image_id),
        "file_name": file_name,
        "image_path": make_relative_image_path(IMAGES_DIR, file_name),

        "generated_caption": str(generated_caption).strip(),
        "references": [str(x).strip() for x in references if str(x).strip()],
    }


# ============================================================
# 5. BLIP inference
# ============================================================

@torch.no_grad()
def generate_blip_captions(
    images,
    refs_by_id,
    images_dir: str,
    model_name: str,
    output_json: str,
    output_jsonl: str,
    batch_size: int,
    num_beams: int,
    max_new_tokens: int,
    min_length: int,
    device: str,
    use_fp16: bool,
):
    use_fp16 = bool(use_fp16 and device.startswith("cuda"))

    processor = BlipProcessor.from_pretrained(model_name)

    model = BlipForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
    )

    model.to(device)
    model.eval()

    coco_submission_rows = []
    metric_rows = []
    missing = []
    no_refs = []

    for start in tqdm(range(0, len(images), batch_size), desc="BLIP inference"):
        batch_items = images[start:start + batch_size]

        pil_images = []
        valid_items = []

        for item in batch_items:
            image_id = item["image_id"]
            file_name = item["file_name"]

            img_path = resolve_image_path(
                images_dir=images_dir,
                file_name=file_name,
                image_id=image_id,
            )

            if not img_path.exists():
                missing.append({
                    "image_id": image_id,
                    "file_name": file_name,
                    "expected_path": str(img_path),
                })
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

        # Với BLIP không có text prompt, dùng max_length tương đương giới hạn caption length.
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
            image_id = item["image_id"]
            file_name = item["file_name"]
            caption = caption.strip()

            refs = refs_by_id.get(str(image_id), [])

            if len(refs) == 0:
                no_refs.append({
                    "image_id": image_id,
                    "file_name": file_name,
                })

            # COCO-style JSON, phòng khi cần dùng pycocoevalcap trực tiếp
            coco_submission_rows.append({
                "image_id": to_int_if_possible(image_id),
                "caption": caption,
            })

            # JSONL đúng format compute_caption_metrics.py của bạn
            metric_rows.append(
                make_metric_row(
                    image_id=image_id,
                    file_name=file_name,
                    generated_caption=caption,
                    references=refs,
                )
            )

    output_json = Path(output_json)
    output_jsonl = Path(output_jsonl)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coco_submission_rows, f, ensure_ascii=False, indent=2)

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

    print(f"[OK] Saved COCO-style JSON to: {output_json}")
    print(f"[OK] Saved metric JSONL to: {output_jsonl}")
    print(f"[OK] Number of predictions: {len(metric_rows)}")

    if metric_rows:
        print("\n[DEBUG] First JSONL row:")
        print(json.dumps(metric_rows[0], ensure_ascii=False, indent=2))


# ============================================================
# 6. Main
# ============================================================

def main():
    images, refs_by_id = load_coco_data(ANN_JSON)
    images = filter_images(images, SPLIT_FILE)

    if LIMIT is not None:
        images = images[:LIMIT]

    print("=" * 80)
    print("[BLIP EVAL CONFIG]")
    print(f"MODEL_NAME     = {MODEL_NAME}")
    print(f"IMAGES_DIR     = {IMAGES_DIR}")
    print(f"ANN_JSON       = {ANN_JSON}")
    print(f"SPLIT_FILE     = {SPLIT_FILE}")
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
    print(f"N_IMAGES       = {len(images)}")
    print(f"N_REF_IMAGES   = {len(refs_by_id)}")
    print("=" * 80)

    generate_blip_captions(
        images=images,
        refs_by_id=refs_by_id,
        images_dir=IMAGES_DIR,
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