# eval/eval_clipcap_flickr8k.py

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm.auto import tqdm


# ============================================================
# Make project root importable
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datamodules.flickr8k_clip_feature_datamodule import Flickr8kClipFeatureDataModule
from models.clipcap_model import build_clipcap_transformer_frozen_gpt2


# ============================================================
# Config
# ============================================================

FLICKR8K_ROOT = Path("/content/flickr8k")
PROCESSED_DIR = FLICKR8K_ROOT / "processed"

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "clipcap.pt"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "runs"
    / "eval_outputs"
    / "flickr8k_test"
    / "clipcap_flickr8k_greedy.jsonl"
)

MODEL_NAME = "clipcap"
RUN_ID = "clipcap_finetuned_projector_coco_ckpt_flickr8k_test_greedy"

TRAIN_DATASET = "coco2017"
TEST_DATASET = "flickr8k"
SPLIT = "test"

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
TOKENIZER_NAME = "gpt2"
GPT2_NAME = "gpt2"

BATCH_SIZE = 40
FEATURE_BATCH_SIZE = 128

NUM_WORKERS = 0 if platform.system().lower() == "windows" else 2

# Giữ giống eval COCO cũ của clipcap.
MAX_NEW_TOKENS = 30

NORMALIZE_CLIP_FEATURES = False
CACHE_DTYPE = "float32"

DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

USE_AMP = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Helpers
# ============================================================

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


def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_jsonable_id(x: Any) -> Any:
    if torch.is_tensor(x):
        x = x.detach().cpu().item()

    try:
        return int(x)
    except Exception:
        return x


def load_clipcap_projector_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> Dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected checkpoint dict, got {type(checkpoint)}. "
            "Your finetuned ClipCap checkpoint should contain mapper_state_dict or model_state_dict."
        )

    print("[INFO] Checkpoint metadata:")
    for key in [
        "epoch",
        "train_loss",
        "val_loss",
        "best_val_loss",
        "clip_model_name",
        "tokenizer_name",
        "gpt2_name",
        "clip_dim",
        "prefix_length",
        "prefix_length_clip",
        "mapping_type",
        "freeze_gpt2",
        "max_caption_len",
        "caption_mode",
    ]:
        if key in checkpoint:
            print(f"  {key}: {checkpoint[key]}")

    if "mapper_state_dict" in checkpoint:
        model.mapper.load_state_dict(checkpoint["mapper_state_dict"], strict=True)
        print("[OK] Loaded mapper_state_dict into model.mapper")

    elif "model_state_dict" in checkpoint:
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=False,
        )
        print("[OK] Loaded model_state_dict")
        print(f"[INFO] Missing keys: {len(missing_keys)}")
        print(f"[INFO] Unexpected keys: {len(unexpected_keys)}")

        if len(unexpected_keys) > 0:
            print("[WARN] First unexpected keys:")
            for key in unexpected_keys[:10]:
                print(" ", key)

    else:
        raise KeyError(
            "Checkpoint must contain mapper_state_dict or model_state_dict. "
            f"Available keys: {list(checkpoint.keys())[:30]}"
        )

    model.eval()
    return checkpoint


def build_image_path_lookup(items: List[Dict[str, Any]]) -> Dict[str, str]:
    out = {}

    for item in items:
        out[str(item["image_id"])] = str(item.get("image_path", ""))

    return out


# ============================================================
# Main eval
# ============================================================

@torch.no_grad()
def generate_eval_jsonl() -> None:
    device = torch.device(DEVICE)

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Project root: {PROJECT_ROOT}")
    print(f"[INFO] Flickr8k root: {FLICKR8K_ROOT}")
    print(f"[INFO] Processed dir: {PROCESSED_DIR}")
    print(f"[INFO] Checkpoint: {CHECKPOINT_PATH}")

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()
        print(f"[INFO] Removed old output: {output_path}")

    dm = Flickr8kClipFeatureDataModule(
        flickr8k_root=str(FLICKR8K_ROOT),
        processed_dir=str(PROCESSED_DIR),
        clip_model_name=CLIP_MODEL_NAME,
        tokenizer_name=TOKENIZER_NAME,
        max_caption_len=40,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle_train=False,
        check_image_files=False,
        create_flat_csv=True,
        caption_mode="all",
        add_eos_token=True,
        normalize_features=NORMALIZE_CLIP_FEATURES,
        cache_dtype=CACHE_DTYPE,
        pin_memory=True,
        device=str(device),
        eval_split="test",
    )

    dm.prepare_data()
    dm.setup()

    tokenizer = dm.tokenizer
    if tokenizer is None:
        raise RuntimeError("Tokenizer is not loaded. Did you call dm.setup()?")

    if dm.feature_dim is None:
        raise RuntimeError("CLIP feature dim is not available. Did you call dm.setup()?")

    if int(dm.feature_dim) != 512:
        raise RuntimeError(
            f"Expected CLIP feature dim 512 for {CLIP_MODEL_NAME}, got {dm.feature_dim}. "
            "Feature extraction is probably wrong."
        )

    val_loader = dm.val_dataloader()
    image_path_by_id = build_image_path_lookup(dm.val_items or [])

    model = build_clipcap_transformer_frozen_gpt2(
        clip_dim=int(dm.feature_dim),
        gpt2_name=GPT2_NAME,
        pad_token_id=int(tokenizer.pad_token_id),
    ).to(device)

    checkpoint = load_clipcap_projector_checkpoint(
        model=model,
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    print(f"[INFO] Output JSONL: {output_path}")
    print(f"[INFO] Test batches: {len(val_loader)}")
    print(f"[INFO] CLIP feature dim: {dm.feature_dim}")
    print(f"[INFO] Tokenizer vocab size: {len(tokenizer)}")

    eos_token_id = int(tokenizer.eos_token_id)
    total = 0

    for batch in tqdm(val_loader, desc="Generating Flickr8k captions"):
        clip_features = batch["clip_features"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(USE_AMP and device.type == "cuda"),
        ):
            generated_ids = model.generate_greedy(
                clip_features=clip_features,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=eos_token_id,
            )

        generated_ids = generated_ids.detach().cpu()

        image_ids: List[Any] = batch["image_ids"]
        file_names: List[str] = batch["file_names"]
        all_captions: List[List[str]] = batch["all_captions"]

        for i in range(generated_ids.size(0)):
            token_ids = generated_ids[i].tolist()

            if eos_token_id in token_ids:
                token_ids = token_ids[: token_ids.index(eos_token_id)]

            generated_caption = tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            generated_caption = clean_caption(generated_caption)

            image_id = to_jsonable_id(image_ids[i])
            file_name = str(file_names[i])
            image_path = image_path_by_id.get(str(image_id), f"Images/{file_name}")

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
                "clip_model_name": CLIP_MODEL_NAME,
                "gpt2_name": GPT2_NAME,
                "normalize_clip_features": NORMALIZE_CLIP_FEATURES,
                "checkpoint_epoch": checkpoint.get("epoch"),
                "checkpoint_val_loss": checkpoint.get("val_loss"),
                "checkpoint_best_val_loss": checkpoint.get("best_val_loss"),
                "image_id": image_id,
                "file_name": file_name,
                "image_path": image_path,
                "generated_caption": generated_caption,
                "references": all_captions[i],
            }

            write_jsonl_row(output_path, row)
            total += 1

    print(f"[OK] Wrote {total} predictions -> {output_path}")

    if total > 0:
        with open(output_path, "r", encoding="utf-8") as f:
            first_row = json.loads(next(f))

        print("\n[DEBUG] First row:")
        print(json.dumps(first_row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    generate_eval_jsonl()