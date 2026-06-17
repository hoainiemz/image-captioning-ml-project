from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm.auto import tqdm


# ============================================================
# 0. Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datamodules.flickr30k_resnet_datamodule import (
    Flickr30kCaptionDataModule,
    Vocabulary,
)

from models.resnet_lstm_adaptive_attention_model import (
    AdaptiveAttentionCaptioner,
    caption_loss,
)


# ============================================================
# 1. Config
# ============================================================

# Dataset
FLICKR30K_ROOT = Path("/content/flickr30k")
FLICKR30K_PROCESSED_DIR = Path("/content/flickr30k/processed")

# Output
OUTPUT_DIR = PROJECT_ROOT / "runs" / "flickr30k_adaptive_attention_full_finetune"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
HISTORY_PATH = OUTPUT_DIR / "history.json"

PRED_OUTPUT_DIR = PROJECT_ROOT / "runs" / "eval_outputs" / "flickr30k_test"
PRED_OUTPUT_PATH = PRED_OUTPUT_DIR / "adaptive_attention_flickr30k_full_finetune_greedy.jsonl"

# Run metadata
MODEL_NAME = "adaptive_attention"
RUN_ID = "adaptive_attention_flickr30k_full_finetune_test_greedy"

TRAIN_DATASET = "flickr30k"
TEST_DATASET = "flickr30k"
SPLIT = "test"

DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

# Image / dataloader
IMAGE_SIZE = 224
TRAIN_RESIZE_SIZE = 256
EVAL_RESIZE_SIZE = 256

# Adaptive attention full fine-tune nặng hơn vanilla ResNet-LSTM.
BATCH_SIZE = 8
NUM_WORKERS = 2

# Debug nhanh nếu cần.
TRAIN_SAMPLE_SIZE: Optional[int] = None
VAL_SAMPLE_SIZE: Optional[int] = None

# Caption
MAX_CAPTION_LEN = 30
MAX_NEW_TOKENS = 20
MIN_FREQ = 5

# Model
PRETRAINED_ENCODER = True
EMBED_DIM = 512
HIDDEN_DIM = 512
ATTENTION_DIM = 512
DROPOUT = 0.5

# Training
EPOCHS = 15

# Paper-aligned style:
# language model lr lớn hơn, CNN lr nhỏ hơn.
ENCODER_LR = 1e-5
DECODER_LR = 5e-4

ADAM_BETA1 = 0.8
ADAM_BETA2 = 0.999
WEIGHT_DECAY = 0.0
GRAD_CLIP_NORM = 5.0
EARLY_STOP_PATIENCE = 4

# Mixed precision
USE_AMP = True

# Reproducibility
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 2. Utilities
# ============================================================

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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


def to_jsonable_id(x: Any) -> Any:
    if torch.is_tensor(x):
        x = x.detach().cpu().item()

    try:
        return int(x)
    except Exception:
        return str(x)


def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def unwrap_checkpoint(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "model_state", "state_dict", "model", "net"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]

        tensor_items = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
        if len(tensor_items) > 0:
            return checkpoint

    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)}")


def normalize_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}

    for k, v in state_dict.items():
        key = str(k)

        if key.startswith("module."):
            key = key[len("module.") :]

        out[key] = v

    return out


def count_total_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(vocab: Vocabulary) -> AdaptiveAttentionCaptioner:
    model = AdaptiveAttentionCaptioner(
        vocab_size=vocab.vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        attention_dim=ATTENTION_DIM,
        dropout=DROPOUT,
        pretrained_encoder=PRETRAINED_ENCODER,
    ).to(DEVICE)

    return model


def split_parameter_groups(model: AdaptiveAttentionCaptioner):
    encoder_params = []
    decoder_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("encoder."):
            encoder_params.append(param)
        else:
            decoder_params.append(param)

    return encoder_params, decoder_params


def make_optimizer(model: AdaptiveAttentionCaptioner) -> torch.optim.Optimizer:
    encoder_params, decoder_params = split_parameter_groups(model)

    param_groups = []

    if len(encoder_params) > 0:
        param_groups.append(
            {
                "params": encoder_params,
                "lr": ENCODER_LR,
                "name": "encoder",
            }
        )

    if len(decoder_params) > 0:
        param_groups.append(
            {
                "params": decoder_params,
                "lr": DECODER_LR,
                "name": "decoder",
            }
        )

    optimizer = torch.optim.Adam(
        param_groups,
        betas=(ADAM_BETA1, ADAM_BETA2),
        weight_decay=WEIGHT_DECAY,
    )

    return optimizer


def save_checkpoint(
    path: str | Path,
    model: AdaptiveAttentionCaptioner,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    epoch: int,
    train_loss: float,
    val_loss: float,
    vocab: Vocabulary,
    history: List[Dict[str, Any]],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,

            "vocab_size": vocab.vocab_size,
            "pad_id": vocab.pad_id,
            "start_id": vocab.start_id,
            "end_id": vocab.end_id,

            "pretrained_encoder": PRETRAINED_ENCODER,
            "image_size": IMAGE_SIZE,
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "attention_dim": ATTENTION_DIM,
            "dropout": DROPOUT,

            "encoder_lr": ENCODER_LR,
            "decoder_lr": DECODER_LR,
            "adam_beta1": ADAM_BETA1,
            "adam_beta2": ADAM_BETA2,
            "history": history,
        },
        path,
    )


def load_best_model_for_eval(
    checkpoint_path: str | Path,
    vocab: Vocabulary,
) -> AdaptiveAttentionCaptioner:
    model = AdaptiveAttentionCaptioner(
        vocab_size=vocab.vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        attention_dim=ATTENTION_DIM,
        dropout=DROPOUT,

        # Checkpoint đã chứa encoder weights, để False tránh tải ImageNet lần nữa.
        pretrained_encoder=False,
    ).to(DEVICE)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    state_dict = normalize_state_dict_keys(unwrap_checkpoint(checkpoint))

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model


# ============================================================
# 3. Train / validation
# ============================================================

def train_one_epoch(
    model: AdaptiveAttentionCaptioner,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    pad_id: int,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0

    amp_enabled = USE_AMP and DEVICE == "cuda"

    for batch in tqdm(loader, desc=f"Epoch {epoch} train"):
        images = batch["images"].to(DEVICE, non_blocking=True)
        caption_ids = batch["caption_ids"].to(DEVICE, non_blocking=True)

        input_ids = caption_ids[:, :-1]
        target_ids = caption_ids[:, 1:]

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=amp_enabled):
            logits = model(
                images=images,
                input_ids=input_ids,
            )

            loss = caption_loss(
                logits=logits,
                target_ids=target_ids,
                pad_id=pad_id,
            )

        scaler.scale(loss).backward()

        if GRAD_CLIP_NORM is not None and GRAD_CLIP_NORM > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)

        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().item())

    return total_loss / max(1, len(loader))


@torch.no_grad()
def validate_one_epoch(
    model: AdaptiveAttentionCaptioner,
    loader,
    pad_id: int,
    epoch: int,
) -> float:
    model.eval()
    total_loss = 0.0

    amp_enabled = USE_AMP and DEVICE == "cuda"

    for batch in tqdm(loader, desc=f"Epoch {epoch} val"):
        images = batch["images"].to(DEVICE, non_blocking=True)
        caption_ids = batch["caption_ids"].to(DEVICE, non_blocking=True)

        input_ids = caption_ids[:, :-1]
        target_ids = caption_ids[:, 1:]

        with autocast(enabled=amp_enabled):
            logits = model(
                images=images,
                input_ids=input_ids,
            )

            loss = caption_loss(
                logits=logits,
                target_ids=target_ids,
                pad_id=pad_id,
            )

        total_loss += float(loss.detach().item())

    return total_loss / max(1, len(loader))


# ============================================================
# 4. Prediction JSONL generation
# ============================================================

@torch.no_grad()
def generate_predictions_jsonl(
    model: AdaptiveAttentionCaptioner,
    loader,
    vocab: Vocabulary,
    output_path: str | Path,
    checkpoint_path: str | Path,
    split: str = "test",
) -> None:
    model.eval()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()

    total = 0
    amp_enabled = USE_AMP and DEVICE == "cuda"

    for batch in tqdm(loader, desc=f"Generate {split} predictions"):
        images = batch["images"].to(DEVICE, non_blocking=True)

        with autocast(enabled=amp_enabled):
            generated_ids = model.greedy_decode(
                images=images,
                start_id=vocab.start_id,
                end_id=vocab.end_id,
                max_len=MAX_NEW_TOKENS,
            )

        generated_ids = generated_ids.detach().cpu()

        image_ids = batch["image_ids"]
        file_names = batch["file_names"]
        image_paths = batch.get("image_paths", [""] * len(image_ids))
        abs_image_paths = batch.get("abs_image_paths", [""] * len(image_ids))
        references = batch["all_captions"]

        for i in range(len(image_ids)):
            token_ids = generated_ids[i]
            prediction = clean_caption(vocab.decode(token_ids))

            row = {
                "run_id": RUN_ID,
                "model_name": MODEL_NAME,
                "checkpoint": str(checkpoint_path),
                "init_checkpoint": None,

                "train_dataset": TRAIN_DATASET,
                "test_dataset": TEST_DATASET,
                "split": split,

                "decode_method": DECODE_METHOD,
                "beam_width": BEAM_WIDTH,
                "max_new_tokens": MAX_NEW_TOKENS,

                "image_size": IMAGE_SIZE,
                "pretrained_encoder": PRETRAINED_ENCODER,
                "embed_dim": EMBED_DIM,
                "hidden_dim": HIDDEN_DIM,
                "attention_dim": ATTENTION_DIM,
                "dropout": DROPOUT,
                "encoder_lr": ENCODER_LR,
                "decoder_lr": DECODER_LR,

                "image_id": to_jsonable_id(image_ids[i]),
                "file_name": str(file_names[i]),
                "image_path": str(image_paths[i]),
                "abs_image_path": str(abs_image_paths[i]),

                "prediction": prediction,
                "generated_caption": prediction,
                "references": references[i],
            }

            write_jsonl_row(output_path, row)
            total += 1

    print(f"[OK] Wrote {total} predictions -> {output_path}")

    if total > 0:
        with output_path.open("r", encoding="utf-8") as f:
            first_row = json.loads(next(f))

        print("\n[DEBUG] First prediction row:")
        print(json.dumps(first_row, ensure_ascii=False, indent=2))


# ============================================================
# 5. Main
# ============================================================

def main() -> None:
    seed_everything(SEED)
    ensure_dirs()

    print("=" * 100)
    print("Flickr30k ResNet50 Adaptive Attention full fine-tune experiment")
    print("=" * 100)
    print("DEVICE:", DEVICE)
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("FLICKR30K_ROOT:", FLICKR30K_ROOT)
    print("PRETRAINED_ENCODER:", PRETRAINED_ENCODER)
    print("USE_AMP:", USE_AMP)
    print("BATCH_SIZE:", BATCH_SIZE)
    print("ENCODER_LR:", ENCODER_LR)
    print("DECODER_LR:", DECODER_LR)

    dm = Flickr30kCaptionDataModule(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        image_size=IMAGE_SIZE,
        train_resize_size=TRAIN_RESIZE_SIZE,
        eval_resize_size=EVAL_RESIZE_SIZE,
        max_caption_len=MAX_CAPTION_LEN,
        min_freq=MIN_FREQ,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        train_sample_size=TRAIN_SAMPLE_SIZE,
        val_sample_size=VAL_SAMPLE_SIZE,
        eval_split="val",
    )

    dm.prepare_data()
    dm.setup()

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    vocab = dm.vocab
    assert vocab is not None

    model = build_model(vocab)

    print(f"[OK] Total parameters:     {count_total_parameters(model):,}")
    print(f"[OK] Trainable parameters: {count_trainable_parameters(model):,}")

    optimizer = make_optimizer(model)

    print("[INFO] Optimizer param groups:")
    for group in optimizer.param_groups:
        print(f" - {group.get('name', 'group')}: lr={group['lr']}")

    scaler = GradScaler(enabled=USE_AMP and DEVICE == "cuda")

    best_val_loss = float("inf")
    bad_epochs = 0
    history: List[Dict[str, Any]] = []

    latest_path = CHECKPOINT_DIR / "latest.pt"
    best_path = CHECKPOINT_DIR / "best.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            pad_id=vocab.pad_id,
            epoch=epoch,
        )

        val_loss = validate_one_epoch(
            model=model,
            loader=val_loader,
            pad_id=vocab.pad_id,
            epoch=epoch,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": min(best_val_loss, val_loss),
            "encoder_lr": ENCODER_LR,
            "decoder_lr": DECODER_LR,
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f}"
        )

        save_checkpoint(
            path=latest_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            vocab=vocab,
            history=history,
        )

        with HISTORY_PATH.open("w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            bad_epochs = 0

            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                vocab=vocab,
                history=history,
            )

            print(f"[OK] Saved best model: {best_path} | val_loss={best_val_loss:.4f}")
        else:
            bad_epochs += 1
            print(f"[INFO] No improvement: {bad_epochs}/{EARLY_STOP_PATIENCE}")

            if bad_epochs >= EARLY_STOP_PATIENCE:
                print("[INFO] Early stopping.")
                break

    print("\n" + "=" * 100)
    print("Generating final Flickr30k test predictions from best checkpoint")
    print("=" * 100)

    test_dm = Flickr30kCaptionDataModule(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        image_size=IMAGE_SIZE,
        train_resize_size=TRAIN_RESIZE_SIZE,
        eval_resize_size=EVAL_RESIZE_SIZE,
        max_caption_len=MAX_CAPTION_LEN,
        min_freq=MIN_FREQ,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        train_sample_size=TRAIN_SAMPLE_SIZE,
        val_sample_size=None,
        eval_split="test",
    )

    test_dm.prepare_data()
    test_dm.setup()

    test_vocab = test_dm.vocab
    assert test_vocab is not None

    best_model = load_best_model_for_eval(
        checkpoint_path=best_path,
        vocab=test_vocab,
    )

    generate_predictions_jsonl(
        model=best_model,
        loader=test_dm.val_dataloader(),
        vocab=test_vocab,
        output_path=PRED_OUTPUT_PATH,
        checkpoint_path=best_path,
        split="test",
    )

    print("\nDone.")
    print("Best checkpoint:", best_path)
    print("Latest checkpoint:", latest_path)
    print("Prediction JSONL:", PRED_OUTPUT_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()