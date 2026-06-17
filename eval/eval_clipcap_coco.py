# eval/eval_clipcap_coco.py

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


from datamodules.coco_clip_feature_datamodule import CocoClipFeatureDataModule
from models.clipcap_model import build_clipcap_transformer_frozen_gpt2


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

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "clipcap.pt"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "runs"
    / "eval_outputs"
    / "coco_val"
    / "clipcap_coco_greedy.jsonl"
)

MODEL_NAME = "clipcap"
RUN_ID = "clipcap_finetuned_projector_coco_val_greedy"

TRAIN_DATASET = "coco2017"
TEST_DATASET = "coco2017"
SPLIT = "val"

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
TOKENIZER_NAME = "gpt2"
GPT2_NAME = "gpt2"

BATCH_SIZE = 40
FEATURE_BATCH_SIZE = 128

# Windows dễ lỗi DataLoader multiprocessing nếu collate_fn dùng lambda.
NUM_WORKERS = 0 if platform.system().lower() == "windows" else 2

MAX_NEW_TOKENS = 30

# Phải khớp lúc train. ClipCap thường dùng raw CLIP embedding, không normalize cosine.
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
    print(f"[INFO] Checkpoint: {CHECKPOINT_PATH}")

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()
        print(f"[INFO] Removed old output: {output_path}")

    dm = CocoClipFeatureDataModule(
        coco_root=str(COCO_ROOT),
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
    )

    dm.prepare_data()
    dm.setup()

    tokenizer = dm.tokenizer
    if tokenizer is None:
        raise RuntimeError("Tokenizer is not loaded. Did you call dm.setup()?")

    if dm.feature_dim is None:
        raise RuntimeError("CLIP feature dim is not available. Did you call dm.setup()?")

    val_loader = dm.val_dataloader()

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
    print(f"[INFO] Val batches: {len(val_loader)}")
    print(f"[INFO] CLIP feature dim: {dm.feature_dim}")
    print(f"[INFO] Tokenizer vocab size: {len(tokenizer)}")

    eos_token_id = int(tokenizer.eos_token_id)
    total = 0

    for batch in tqdm(val_loader, desc="Generating captions"):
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

            file_name = str(file_names[i])
            image_path = f"val2017/{file_name}"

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
                "image_id": image_ids[i],
                "file_name": file_name,
                "image_path": image_path,
                "generated_caption": generated_caption,
                "references": all_captions[i],
            }

            write_jsonl_row(output_path, row)
            total += 1

    print(f"[OK] Wrote {total} predictions -> {output_path}")


if __name__ == "__main__":
    generate_eval_jsonl()