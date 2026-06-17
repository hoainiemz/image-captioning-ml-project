# eval/eval_featured_resnet_lstm_flickr8k.py

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm.auto import tqdm


# ============================================================
# 0. Make project root importable
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datamodules.flickr8k_resnet_feature_datamodule import Flickr8kResNetFeatureDataModule
from models.resnet_lstm_caption_model import FeatureLSTMCaptioner


# ============================================================
# 1. Config - sửa ở đây
# ============================================================

FLICKR8K_ROOT = Path("/content/flickr8k")
FLICKR8K_PROCESSED_DIR = Path("/content/flickr8k/processed")

# Vocab COCO, vì checkpoint được train trên COCO
COCO_VOCAB_PATH = Path("/content/coco2017/processed/vocab.json")

CHECKPOINT_PATH = Path("/content/checkpoints/featured-resnet-lstm.pt")

OUTPUT_PATH = Path(
    "/content/runs/eval_outputs/flickr8k_test/"
    "featured_resnet_lstm_flickr8k_greedy.jsonl"
)

MODEL_NAME = "featured_resnet_lstm"
RUN_ID = "featured_resnet_lstm_coco_ckpt_flickr8k_test_greedy"

TRAIN_DATASET = "coco2017"
TEST_DATASET = "flickr8k"
SPLIT = "test"

BACKBONE_NAME = "resnet50"

BATCH_SIZE = 256
FEATURE_BATCH_SIZE = 128
NUM_WORKERS = 2

MAX_NEW_TOKENS = 20

EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.0

DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 2. Helpers
# ============================================================

def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_caption(text: str) -> str:
    text = str(text).strip()
    text = " ".join(text.split())

    # Fix word-level tokenizer spacing around punctuation
    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")

    return text.strip()


def to_jsonable_id(x: Any) -> Any:
    if torch.is_tensor(x):
        x = x.detach().cpu().item()

    try:
        return int(x)
    except Exception:
        return x


def unwrap_checkpoint(checkpoint: Any) -> Dict[str, torch.Tensor]:
    """
    Supports:
    - {"model_state_dict": ...}
    - {"state_dict": ...}
    - raw state_dict
    """
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model", "net"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]

        # raw state dict
        tensor_items = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
        if len(tensor_items) > 0:
            return checkpoint

    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)}")


def normalize_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Remove common prefixes such as 'module.' if present.
    """
    out = {}

    for k, v in state_dict.items():
        key = str(k)

        if key.startswith("module."):
            key = key[len("module.") :]

        out[key] = v

    return out


def load_feature_lstm_checkpoint(
    checkpoint_path: str | Path,
    vocab_size: int,
    pad_id: int,
    image_feature_dim: int,
    device: str,
) -> FeatureLSTMCaptioner:
    model = FeatureLSTMCaptioner(
        vocab_size=vocab_size,
        pad_id=pad_id,
        image_feature_dim=image_feature_dim,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = unwrap_checkpoint(checkpoint)
    state_dict = normalize_state_dict_keys(state_dict)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if len(missing) > 0 or len(unexpected) > 0:
        print("[WARN] Checkpoint loaded with strict=False")
        print(f"[WARN] Missing keys: {len(missing)}")
        print(f"[WARN] Unexpected keys: {len(unexpected)}")

        if len(missing) > 0:
            print("[WARN] First missing keys:")
            for k in missing[:20]:
                print("  ", k)

        if len(unexpected) > 0:
            print("[WARN] First unexpected keys:")
            for k in unexpected[:20]:
                print("  ", k)

    model.eval()
    return model


def build_image_path_lookup(items: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    image_id -> image_path
    """
    out = {}

    for item in items:
        out[str(item["image_id"])] = str(item.get("image_path", ""))

    return out


# ============================================================
# 3. Main eval
# ============================================================

@torch.no_grad()
def generate_eval_jsonl() -> None:
    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()

    print("=" * 80)
    print("[FEATURED RESNET-LSTM FLICKR8K EVAL CONFIG]")
    print(f"FLICKR8K_ROOT          = {FLICKR8K_ROOT}")
    print(f"FLICKR8K_PROCESSED_DIR = {FLICKR8K_PROCESSED_DIR}")
    print(f"COCO_VOCAB_PATH        = {COCO_VOCAB_PATH}")
    print(f"CHECKPOINT_PATH        = {CHECKPOINT_PATH}")
    print(f"OUTPUT_PATH            = {OUTPUT_PATH}")
    print(f"BATCH_SIZE             = {BATCH_SIZE}")
    print(f"DEVICE                 = {DEVICE}")
    print("=" * 80)

    dm = Flickr8kResNetFeatureDataModule(
        flickr8k_root=FLICKR8K_ROOT,
        processed_dir=FLICKR8K_PROCESSED_DIR,
        vocab_path=COCO_VOCAB_PATH,
        backbone_name=BACKBONE_NAME,
        image_size=224,
        resize_size=256,
        max_caption_len=30,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        check_image_files=True,
        device=DEVICE,
        eval_split="test",
    )

    dm.prepare_data()
    dm.setup()

    if dm.vocab is None:
        raise RuntimeError("DataModule vocab is None after setup().")

    if dm.feature_dim is None:
        raise RuntimeError("DataModule feature_dim is None after setup().")

    vocab = dm.vocab
    val_loader = dm.val_dataloader()

    image_path_by_id = build_image_path_lookup(dm.val_items or [])

    model = load_feature_lstm_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        vocab_size=vocab.vocab_size,
        pad_id=vocab.pad_id,
        image_feature_dim=dm.feature_dim,
        device=DEVICE,
    )

    print(f"[INFO] Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"[INFO] Output JSONL: {output_path}")
    print(f"[INFO] Test batches: {len(val_loader)}")
    print(f"[INFO] Vocab size: {vocab.vocab_size}")
    print(f"[INFO] Feature dim: {dm.feature_dim}")

    total = 0

    for batch in tqdm(val_loader, desc="Generating Flickr8k captions"):
        image_features = batch["image_features"].to(DEVICE, non_blocking=True)

        generated_ids = model.generate_greedy(
            image_features=image_features,
            start_id=vocab.start_id,
            end_id=vocab.end_id,
            max_len=MAX_NEW_TOKENS,
        )

        generated_ids = generated_ids.detach().cpu()

        image_ids: List[Any] = batch["image_ids"]
        file_names: List[str] = batch["file_names"]
        all_captions: List[List[str]] = batch["all_captions"]

        for i in range(generated_ids.size(0)):
            image_id = to_jsonable_id(image_ids[i])
            file_name = str(file_names[i])

            generated_caption = clean_caption(vocab.decode(generated_ids[i]))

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

                "backbone_name": BACKBONE_NAME,
                "feature_dim": int(dm.feature_dim),

                "image_id": image_id,
                "file_name": file_name,
                "image_path": image_path,

                "generated_caption": generated_caption,
                "references": all_captions[i],
            }

            write_jsonl_row(output_path, row)
            total += 1

    print(f"[OK] Wrote {total} predictions -> {output_path}")

    # quick sanity check
    if total > 0:
        with open(output_path, "r", encoding="utf-8") as f:
            first_row = json.loads(next(f))

        print("\n[DEBUG] First row:")
        print(json.dumps(first_row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    generate_eval_jsonl()