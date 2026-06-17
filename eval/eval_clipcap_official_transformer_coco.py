# eval/eval_clipcap_official_transformer_coco.py

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import GPT2Tokenizer

import clip


# ============================================================
# Make project root importable
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from models.clipcap_official_model import (
    ClipCaptionPrefix,
    MappingType,
)


# ============================================================
# Config
# ============================================================

COLAB_COCO_ROOT = Path("/content/coco2017")
PROJECT_COCO_ROOT = PROJECT_ROOT / "datasets" / "coco2017"

if (COLAB_COCO_ROOT / "val2017").exists():
    COCO_ROOT = COLAB_COCO_ROOT
else:
    COCO_ROOT = PROJECT_COCO_ROOT

PROCESSED_DIR = COCO_ROOT / "processed"
if not (PROCESSED_DIR / "val_images.jsonl").exists():
    PROCESSED_DIR = PROJECT_ROOT / "datasets" / "coco2017" / "processed"

VAL_MANIFEST_PATH = PROCESSED_DIR / "val_images.jsonl"

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "transformer_weights.pt"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "runs"
    / "eval_outputs"
    / "coco_val"
    / "clipcap_official_transformer_coco_greedy.jsonl"
)

MODEL_NAME = "clipcap_official_transformer"
RUN_ID = "clipcap_official_transformer_rn50x4_coco_val_greedy"

TRAIN_DATASET = "coco2017"
TEST_DATASET = "coco2017"
SPLIT = "val"

# Important:
# checkpoint inspection showed input dim 640,
# so this official checkpoint should use OpenAI CLIP RN50x4.
CLIP_MODEL_TYPE = "RN50x4"
PREFIX_SIZE = 640

PREFIX_LENGTH = 40
PREFIX_LENGTH_CLIP = 40
NUM_LAYERS = 8

BATCH_SIZE = 16
NUM_WORKERS = 0 if platform.system().lower() == "windows" else 2

MAX_NEW_TOKENS = 30

# Official train.py default normalize_prefix=False.
# Keep False first. If captions are bad, try True as an ablation.
NORMALIZE_PREFIX = False

# Official ClipCap generation commonly stops at period.
STOP_TOKEN = "."

DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# For quick debugging only. Use None for full 5000 val images.
VAL_SAMPLE_SIZE: Optional[int] = None


# ============================================================
# IO helpers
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


def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_caption(text: str) -> str:
    text = str(text).strip()
    text = " ".join(text.split())

    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")

    return text.strip()


def load_image_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


# ============================================================
# Dataset
# ============================================================

class CocoValImageDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]], coco_root: str | Path, preprocess):
        self.items = items
        self.coco_root = Path(coco_root)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]

        rel_path = item.get("image_path")
        if rel_path is None:
            rel_path = f"val2017/{item['file_name']}"

        image_path = self.coco_root / rel_path

        image = load_image_rgb(image_path)
        image_tensor = self.preprocess(image)

        return {
            "image": image_tensor,
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "image_path": str(rel_path),
            "references": item.get("captions", []),
        }


def coco_val_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "images": torch.stack([x["image"] for x in batch], dim=0),
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
        "image_paths": [x["image_path"] for x in batch],
        "references": [x["references"] for x in batch],
    }


# ============================================================
# Model / checkpoint
# ============================================================

def load_official_clipcap_model(device: torch.device) -> ClipCaptionPrefix:
    model = ClipCaptionPrefix(
        prefix_length=PREFIX_LENGTH,
        clip_length=PREFIX_LENGTH_CLIP,
        prefix_size=PREFIX_SIZE,
        num_layers=NUM_LAYERS,
        mapping_type=MappingType.Transformer,
    )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint state_dict, got {type(checkpoint)}")

    filtered_checkpoint = {}
    dropped_keys = []

    for key, value in checkpoint.items():
        # Old transformers GPT-2 causal-mask buffers.
        # They are not trainable weights and may not exist in newer transformers state_dict.
        if key.endswith(".attn.bias") or key.endswith(".attn.masked_bias"):
            dropped_keys.append(key)
            continue

        filtered_checkpoint[key] = value

    print(f"[INFO] Dropped old GPT-2 attention buffer keys: {len(dropped_keys)}")

    # Strict=True after filtering. If this passes, actual weights are compatible.
    model.load_state_dict(filtered_checkpoint, strict=True)

    model = model.to(device)
    model.eval()

    print("[OK] Loaded official ClipCap checkpoint with strict=True after buffer filtering")
    return model


# ============================================================
# Generation
# ============================================================

@torch.no_grad()
def generate_greedy_official(
    model: ClipCaptionPrefix,
    tokenizer: GPT2Tokenizer,
    prefix: torch.Tensor,
    max_new_tokens: int,
    stop_token: str = ".",
) -> torch.Tensor:
    """
    Official-style greedy generation.

    prefix: OpenAI CLIP image embedding, shape [B, 640] for RN50x4.
    Returns generated token ids: [B, <=max_new_tokens].
    """

    device = prefix.device
    batch_size = prefix.shape[0]

    stop_token_id = tokenizer.encode(stop_token)[0]
    eos_token_id = tokenizer.eos_token_id

    prefix_embed = model.clip_project(prefix)
    prefix_embed = prefix_embed.view(
        batch_size,
        model.prefix_length,
        model.gpt_embedding_size,
    )

    generated_tokens: List[torch.Tensor] = []
    generated_embed = prefix_embed

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        outputs = model.gpt(
            inputs_embeds=generated_embed,
            return_dict=True,
        )

        logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(logits, dim=-1)

        next_token = next_token.masked_fill(finished, stop_token_id)
        generated_tokens.append(next_token)

        finished = finished | (next_token == stop_token_id)
        if eos_token_id is not None:
            finished = finished | (next_token == eos_token_id)

        next_token_embed = model.gpt.transformer.wte(next_token).unsqueeze(1)
        generated_embed = torch.cat([generated_embed, next_token_embed], dim=1)

        if bool(finished.all()):
            break

    if not generated_tokens:
        return torch.empty(batch_size, 0, dtype=torch.long, device=device)

    return torch.stack(generated_tokens, dim=1)


# ============================================================
# Main eval
# ============================================================

@torch.no_grad()
def generate_eval_jsonl() -> None:
    device = torch.device(DEVICE)

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Project root: {PROJECT_ROOT}")
    print(f"[INFO] COCO root: {COCO_ROOT}")
    print(f"[INFO] Processed dir: {PROCESSED_DIR}")
    print(f"[INFO] Val manifest: {VAL_MANIFEST_PATH}")
    print(f"[INFO] Checkpoint: {CHECKPOINT_PATH}")
    print(f"[INFO] CLIP model type: {CLIP_MODEL_TYPE}")
    print(f"[INFO] Normalize prefix: {NORMALIZE_PREFIX}")

    if not VAL_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Val manifest not found: {VAL_MANIFEST_PATH}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()
        print(f"[INFO] Removed old output: {output_path}")

    items = load_jsonl(VAL_MANIFEST_PATH)
    if VAL_SAMPLE_SIZE is not None:
        items = items[: int(VAL_SAMPLE_SIZE)]

    print(f"[INFO] Val images: {len(items)}")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[INFO] Loading OpenAI CLIP...")
    clip_model, preprocess = clip.load(CLIP_MODEL_TYPE, device=device, jit=False)
    clip_model.eval()

    print("[INFO] Loading official ClipCap...")
    model = load_official_clipcap_model(device=device)

    dataset = CocoValImageDataset(
        items=items,
        coco_root=COCO_ROOT,
        preprocess=preprocess,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=coco_val_collate_fn,
    )

    total = 0

    for batch in tqdm(loader, desc="Generating captions"):
        images = batch["images"].to(device, non_blocking=True)

        # OpenAI CLIP may output fp16 on CUDA. Convert to float32 before feeding GPT mapper.
        prefix = clip_model.encode_image(images).float()

        if NORMALIZE_PREFIX:
            prefix = prefix / prefix.norm(2, dim=-1, keepdim=True).clamp_min(1e-8)

        generated_ids = generate_greedy_official(
            model=model,
            tokenizer=tokenizer,
            prefix=prefix,
            max_new_tokens=MAX_NEW_TOKENS,
            stop_token=STOP_TOKEN,
        )

        generated_ids = generated_ids.detach().cpu()

        image_ids: List[Any] = batch["image_ids"]
        file_names: List[str] = batch["file_names"]
        image_paths: List[str] = batch["image_paths"]
        references: List[List[str]] = batch["references"]

        for i in range(generated_ids.size(0)):
            token_ids = generated_ids[i].tolist()

            # Cut at stop token, but keep the period.
            stop_token_id = tokenizer.encode(STOP_TOKEN)[0]
            if stop_token_id in token_ids:
                end_idx = token_ids.index(stop_token_id) + 1
                token_ids = token_ids[:end_idx]

            generated_caption = tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            generated_caption = clean_caption(generated_caption)

            row = {
                "run_id": RUN_ID,
                "model_name": MODEL_NAME,
                "checkpoint": str(CHECKPOINT_PATH),
                "train_dataset": TRAIN_DATASET,
                "test_dataset": TEST_DATASET,
                "split": SPLIT,
                "decode_method": DECODE_METHOD,
                "beam_width": BEAM_WIDTH,
                "max_new_tokens": MAX_NEW_TOKENS,
                "clip_model_type": CLIP_MODEL_TYPE,
                "prefix_size": PREFIX_SIZE,
                "prefix_length": PREFIX_LENGTH,
                "prefix_length_clip": PREFIX_LENGTH_CLIP,
                "normalize_prefix": NORMALIZE_PREFIX,
                "image_id": image_ids[i],
                "file_name": file_names[i],
                "image_path": image_paths[i],
                "generated_caption": generated_caption,
                "references": references[i],
            }

            write_jsonl_row(output_path, row)
            total += 1

    print(f"[OK] Wrote {total} predictions -> {output_path}")


if __name__ == "__main__":
    generate_eval_jsonl()