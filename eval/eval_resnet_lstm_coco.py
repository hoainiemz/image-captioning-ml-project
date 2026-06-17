# eval/eval_resnet_lstm_coco.py

from __future__ import annotations

import json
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


from datamodules.coco_resnet_datamodule import CocoCaptionDataModule
from models.resnet_lstm_caption_model import ResNet50LSTMCaptioner


# ============================================================
# Config
# ============================================================

# Colab-friendly path priority:
# - Nếu bạn để COCO ở /content/coco2017 thì dùng nó.
# - Nếu bạn để COCO trong project/datasets/coco2017 thì fallback về đó.
COLAB_COCO_ROOT = Path("/content/coco2017")
PROJECT_COCO_ROOT = PROJECT_ROOT / "datasets" / "coco2017"

if (COLAB_COCO_ROOT / "val2017").exists():
    COCO_ROOT = COLAB_COCO_ROOT
else:
    COCO_ROOT = PROJECT_COCO_ROOT

PROCESSED_DIR = COCO_ROOT / "processed"
if not (PROCESSED_DIR / "vocab.json").exists():
    # fallback nếu processed nằm trong project repo
    PROCESSED_DIR = PROJECT_ROOT / "datasets" / "coco2017" / "processed"

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "resnet-lstm.pt"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "runs"
    / "eval_outputs"
    / "coco_val"
    / "resnet_lstm_coco_greedy.jsonl"
)

MODEL_NAME = "resnet_lstm"
RUN_ID = "resnet_lstm_coco_ckpt_coco_val_greedy"

TRAIN_DATASET = "coco2017"
TEST_DATASET = "coco2017"
SPLIT = "val"

BATCH_SIZE = 64
NUM_WORKERS = 2

MAX_NEW_TOKENS = 20

# Default fallback nếu checkpoint không lưu config.
TRAINABLE_RESNET = True
EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.0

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


def load_resnet_lstm_checkpoint(
    checkpoint_path: str | Path,
    vocab_size: int,
    pad_id: int,
    device: torch.device,
) -> ResNet50LSTMCaptioner:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        trainable_resnet = bool(checkpoint.get("trainable_resnet", TRAINABLE_RESNET))
        embed_dim = int(checkpoint.get("embed_dim", EMBED_DIM))
        hidden_dim = int(checkpoint.get("hidden_dim", HIDDEN_DIM))
        num_layers = int(checkpoint.get("num_layers", NUM_LAYERS))
        dropout = float(checkpoint.get("dropout", DROPOUT))
    else:
        state_dict = checkpoint

        trainable_resnet = TRAINABLE_RESNET
        embed_dim = EMBED_DIM
        hidden_dim = HIDDEN_DIM
        num_layers = NUM_LAYERS
        dropout = DROPOUT

    print("[INFO] Model config:")
    print(f"  trainable_resnet = {trainable_resnet}")
    print(f"  embed_dim        = {embed_dim}")
    print(f"  hidden_dim       = {hidden_dim}")
    print(f"  num_layers       = {num_layers}")
    print(f"  dropout          = {dropout}")

    model = ResNet50LSTMCaptioner(
        vocab_size=vocab_size,
        pad_id=pad_id,
        trainable_resnet=trainable_resnet,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    return model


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

    dm = CocoCaptionDataModule(
        coco_root=str(COCO_ROOT),
        processed_dir=str(PROCESSED_DIR),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle_train=False,
        check_image_files=False,
    )

    dm.prepare_data()
    dm.setup()

    vocab = dm.vocab
    if vocab is None:
        raise RuntimeError("Vocabulary is not loaded. Did you call dm.setup()?")

    val_loader = dm.val_dataloader()

    model = load_resnet_lstm_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        vocab_size=vocab.vocab_size,
        pad_id=vocab.pad_id,
        device=device,
    )

    print(f"[INFO] Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"[INFO] Output JSONL: {output_path}")
    print(f"[INFO] Val batches: {len(val_loader)}")
    print(f"[INFO] Vocab size: {vocab.vocab_size}")

    total = 0

    for batch in tqdm(val_loader, desc="Generating captions"):
        images = batch["images"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(USE_AMP and device.type == "cuda"),
        ):
            generated_ids = model.generate_greedy(
                images=images,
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