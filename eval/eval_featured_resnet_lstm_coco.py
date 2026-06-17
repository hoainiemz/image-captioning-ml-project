# eval_featured_resnet_lstm_jsonl.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm.auto import tqdm

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datamodules.coco_resnet_feature_datamodule import CocoResNetFeatureDataModule
from models.resnet_lstm_caption_model import FeatureLSTMCaptioner


# ============================================================
# Config
# ============================================================

COCO_ROOT = r"D:\code\image-captioning-coco\datasets\coco2017"
PROCESSED_DIR = r"D:\code\image-captioning-coco\datasets\coco2017\processed"

CHECKPOINT_PATH = r"D:\code\image-captioning-coco\checkpoints\featured-resnet-lstm.pt"

OUTPUT_PATH = (
    r"D:\code\image-captioning-coco\runs\eval_outputs\coco_val\\"
    r"featured_resnet_lstm_coco_greedy.jsonl"
)

MODEL_NAME = "featured_resnet_lstm"
RUN_ID = "featured_resnet_lstm_coco_ckpt_coco_val_greedy"

TRAIN_DATASET = "coco2017"
TEST_DATASET = "coco2017"
SPLIT = "val"

BACKBONE_NAME = "resnet50"

BATCH_SIZE = 256
NUM_WORKERS = 0

MAX_NEW_TOKENS = 20

EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.0

DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Helpers
# ============================================================

def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_caption(text: str) -> str:
    text = str(text).strip()
    text = " ".join(text.split())

    # Một số tokenizer word-level sẽ để dấu cách trước dấu câu.
    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" ;", ";")
    text = text.replace(" :", ":")

    return text.strip()


def load_feature_lstm_checkpoint(
    checkpoint_path: str | Path,
    vocab_size: int,
    pad_id: int,
    image_feature_dim: int,
    device: torch.device,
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

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    if len(missing_keys) > 0:
        print(f"[WARN] Missing keys: {len(missing_keys)}")
        print(missing_keys[:10])

    if len(unexpected_keys) > 0:
        print(f"[WARN] Unexpected keys: {len(unexpected_keys)}")
        print(unexpected_keys[:10])

    model.eval()
    return model


@torch.no_grad()
def generate_eval_jsonl() -> None:
    device = torch.device(DEVICE)
    print(f"[INFO] Device: {device}")

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Tránh append nhầm kết quả cũ.
    if output_path.exists():
        output_path.unlink()
        print(f"[INFO] Removed existing output file: {output_path}")

    dm = CocoResNetFeatureDataModule(
        coco_root=COCO_ROOT,
        processed_dir=PROCESSED_DIR,
        backbone_name=BACKBONE_NAME,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle_train=False,
    )

    dm.prepare_data()
    dm.setup()

    val_loader = dm.val_dataloader()

    vocab = dm.vocab
    if vocab is None:
        raise RuntimeError("Vocabulary is not loaded. Did you call dm.setup()?")

    model = load_feature_lstm_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        vocab_size=vocab.vocab_size,
        pad_id=vocab.pad_id,
        image_feature_dim=dm.feature_dim,
        device=device,
    )

    print(f"[INFO] Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"[INFO] Output JSONL: {output_path}")
    print(f"[INFO] Val batches: {len(val_loader)}")
    print(f"[INFO] Vocab size: {vocab.vocab_size}")
    print(f"[INFO] Feature dim: {dm.feature_dim}")

    total = 0

    for batch in tqdm(val_loader, desc="Generating captions"):
        image_features = batch["image_features"].to(device, non_blocking=True)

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
            generated_caption = clean_caption(vocab.decode(generated_ids[i]))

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