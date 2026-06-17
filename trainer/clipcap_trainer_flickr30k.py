from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup


# ============================================================
# 0. Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datamodules.flickr30k_clip_feature_datamodule import (
    Flickr30kClipFeatureDataModule,
)

from models.clipcap_model import (
    ClipCapModel,
    build_clipcap_transformer_frozen_gpt2,
)


# ============================================================
# 1. Config
# ============================================================

# Dataset
FLICKR30K_ROOT = Path("/content/flickr30k")
FLICKR30K_PROCESSED_DIR = Path("/content/flickr30k/processed")

# Output
OUTPUT_DIR = PROJECT_ROOT / "runs" / "flickr30k_clipcap_self_finetune"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
HISTORY_PATH = OUTPUT_DIR / "history.json"

PRED_OUTPUT_DIR = PROJECT_ROOT / "runs" / "eval_outputs" / "flickr30k_test"
PRED_OUTPUT_PATH = PRED_OUTPUT_DIR / "clipcap_flickr30k_self_finetune_greedy.jsonl"

# Run metadata
MODEL_NAME = "clipcap"
RUN_ID = "clipcap_flickr30k_self_finetune_test_greedy"

TRAIN_DATASET = "flickr30k"
TEST_DATASET = "flickr30k"
SPLIT = "test"

DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

# CLIP / GPT-2
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
TOKENIZER_NAME = "gpt2"
GPT2_NAME = "gpt2"

# ClipCap transformer mapper
MAPPING_TYPE = "transformer"
PREFIX_LENGTH = 40
PREFIX_LENGTH_CLIP = 40
MAPPER_LAYERS = 8
MAPPER_HEADS = 8
MAPPER_DROPOUT = 0.1
FREEZE_GPT2 = True

# Dataloader / feature extraction
BATCH_SIZE = 40
FEATURE_BATCH_SIZE = 128
NUM_WORKERS = 2
CAPTION_MODE = "all"
NORMALIZE_CLIP_FEATURES = False
CACHE_DTYPE = "float32"

# Debug nhanh nếu cần
TRAIN_SAMPLE_SIZE: Optional[int] = None
VAL_SAMPLE_SIZE: Optional[int] = None

# Caption
MAX_CAPTION_LEN = 40
MAX_NEW_TOKENS = 20
ADD_EOS_TOKEN = True

# Training
EPOCHS = 10
LR = 2e-5
WEIGHT_DECAY = 0.0
WARMUP_STEPS = 5000
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE = 4

# Mixed precision
USE_AMP = True

# Reproducibility
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def count_total_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(
    clip_dim: int,
    pad_token_id: int,
) -> ClipCapModel:
    model = ClipCapModel(
        clip_dim=clip_dim,
        gpt2_name=GPT2_NAME,
        prefix_length=PREFIX_LENGTH,
        prefix_length_clip=PREFIX_LENGTH_CLIP,
        mapping_type=MAPPING_TYPE,
        num_layers=MAPPER_LAYERS,
        num_heads=MAPPER_HEADS,
        dropout=MAPPER_DROPOUT,
        freeze_gpt2=FREEZE_GPT2,
        pad_token_id=pad_token_id,
    ).to(DEVICE)

    return model


def save_checkpoint(
    path: str | Path,
    model: ClipCapModel,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    epoch: int,
    train_loss: float,
    val_loss: float,
    best_val_loss: float,
    history: List[Dict[str, Any]],
    clip_dim: int,
    pad_token_id: int,
    eos_token_id: int,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # GPT-2 frozen nên lưu mapper là đủ nhẹ và sạch.
    # Vẫn lưu thêm config để reconstruct đúng model khi eval.
    checkpoint_obj = {
        "epoch": epoch,
        "mapper_state_dict": model.mapper.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,

        "clip_model_name": CLIP_MODEL_NAME,
        "tokenizer_name": TOKENIZER_NAME,
        "gpt2_name": GPT2_NAME,
        "clip_dim": int(clip_dim),

        "pad_token_id": int(pad_token_id),
        "eos_token_id": int(eos_token_id),

        "prefix_length": int(model.prefix_length),
        "prefix_length_clip": int(model.prefix_length_clip),
        "mapping_type": str(model.mapping_type),
        "freeze_gpt2": bool(model.freeze_gpt2),

        "mapper_layers": MAPPER_LAYERS,
        "mapper_heads": MAPPER_HEADS,
        "mapper_dropout": MAPPER_DROPOUT,

        "max_caption_len": MAX_CAPTION_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "caption_mode": CAPTION_MODE,
        "normalize_clip_features": NORMALIZE_CLIP_FEATURES,
        "cache_dtype": CACHE_DTYPE,

        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": WARMUP_STEPS,
        "history": history,
    }

    torch.save(checkpoint_obj, path)


def load_best_model_for_eval(
    checkpoint_path: str | Path,
    clip_dim: int,
    pad_token_id: int,
) -> ClipCapModel:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    model = build_model(
        clip_dim=clip_dim,
        pad_token_id=pad_token_id,
    )

    if "mapper_state_dict" in checkpoint:
        model.mapper.load_state_dict(checkpoint["mapper_state_dict"], strict=True)
    elif "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        raise KeyError(
            f"Checkpoint must contain mapper_state_dict or model_state_dict: {checkpoint_path}"
        )

    model.eval()
    return model


# ============================================================
# 3. Train / validation
# ============================================================

def train_one_epoch(
    model: ClipCapModel,
    loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0

    amp_enabled = USE_AMP and DEVICE.type == "cuda"

    for batch in tqdm(loader, desc=f"Epoch {epoch} train"):
        clip_features = batch["clip_features"].to(DEVICE, non_blocking=True)
        caption_ids = batch["caption_ids"].to(DEVICE, non_blocking=True)
        caption_attention_mask = batch["caption_attention_mask"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=amp_enabled):
            out = model(
                clip_features=clip_features,
                caption_ids=caption_ids,
                caption_attention_mask=caption_attention_mask,
            )

            loss = out.loss

        if loss is None:
            raise RuntimeError("ClipCap forward returned loss=None during training.")

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            MAX_GRAD_NORM,
        )

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += float(loss.detach().item())

    return total_loss / max(1, len(loader))


@torch.no_grad()
def validate_one_epoch(
    model: ClipCapModel,
    loader,
    epoch: int,
) -> float:
    model.eval()
    total_loss = 0.0

    amp_enabled = USE_AMP and DEVICE.type == "cuda"

    for batch in tqdm(loader, desc=f"Epoch {epoch} val"):
        clip_features = batch["clip_features"].to(DEVICE, non_blocking=True)
        caption_ids = batch["caption_ids"].to(DEVICE, non_blocking=True)
        caption_attention_mask = batch["caption_attention_mask"].to(DEVICE, non_blocking=True)

        with autocast(enabled=amp_enabled):
            out = model(
                clip_features=clip_features,
                caption_ids=caption_ids,
                caption_attention_mask=caption_attention_mask,
            )

            loss = out.loss

        if loss is None:
            raise RuntimeError("ClipCap forward returned loss=None during validation.")

        total_loss += float(loss.detach().item())

    return total_loss / max(1, len(loader))


# ============================================================
# 4. Prediction JSONL generation
# ============================================================

@torch.no_grad()
def generate_predictions_jsonl(
    model: ClipCapModel,
    loader,
    tokenizer,
    output_path: str | Path,
    checkpoint_path: str | Path,
    eos_token_id: int,
    split: str = "test",
) -> None:
    model.eval()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()

    total = 0
    amp_enabled = USE_AMP and DEVICE.type == "cuda"

    for batch in tqdm(loader, desc=f"Generate {split} predictions"):
        clip_features = batch["clip_features"].to(DEVICE, non_blocking=True)

        with autocast(enabled=amp_enabled):
            generated_ids = model.generate_greedy(
                clip_features=clip_features,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=eos_token_id,
            )

        generated_ids = generated_ids.detach().cpu()

        image_ids = batch["image_ids"]
        file_names = batch["file_names"]
        image_paths = batch.get("image_paths", [""] * len(image_ids))
        abs_image_paths = batch.get("abs_image_paths", [""] * len(image_ids))
        references = batch["all_captions"]

        for i in range(len(image_ids)):
            prediction = tokenizer.decode(
                generated_ids[i].tolist(),
                skip_special_tokens=True,
            )

            prediction = clean_caption(prediction)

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

                "clip_model_name": CLIP_MODEL_NAME,
                "tokenizer_name": TOKENIZER_NAME,
                "gpt2_name": GPT2_NAME,
                "clip_dim": model.clip_dim,
                "mapping_type": model.mapping_type,
                "prefix_length": model.prefix_length,
                "prefix_length_clip": model.prefix_length_clip,
                "freeze_gpt2": model.freeze_gpt2,
                "caption_mode": CAPTION_MODE,
                "normalize_clip_features": NORMALIZE_CLIP_FEATURES,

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


@torch.no_grad()
def print_sample_generation(
    model: ClipCapModel,
    loader,
    tokenizer,
    eos_token_id: int,
    num_samples: int = 3,
) -> None:
    model.eval()

    batch = next(iter(loader))
    clip_features = batch["clip_features"][:num_samples].to(DEVICE, non_blocking=True)

    generated_ids = model.generate_greedy(
        clip_features=clip_features,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=eos_token_id,
    )

    generated_ids = generated_ids.detach().cpu()

    print("\nSample generations:")
    for i in range(generated_ids.size(0)):
        pred = tokenizer.decode(
            generated_ids[i].tolist(),
            skip_special_tokens=True,
        )
        pred = clean_caption(pred)

        ref = batch["caption_texts"][i]

        print(f"[{i}] pred: {pred}")
        print(f"    ref : {ref}")


# ============================================================
# 5. Main
# ============================================================

def main() -> None:
    seed_everything(SEED)
    ensure_dirs()

    print("=" * 100)
    print("Flickr30k ClipCap self-finetune experiment")
    print("=" * 100)
    print("DEVICE:", DEVICE)
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("FLICKR30K_ROOT:", FLICKR30K_ROOT)
    print("CLIP_MODEL_NAME:", CLIP_MODEL_NAME)
    print("GPT2_NAME:", GPT2_NAME)
    print("BATCH_SIZE:", BATCH_SIZE)
    print("LR:", LR)
    print("WARMUP_STEPS:", WARMUP_STEPS)
    print("FREEZE_GPT2:", FREEZE_GPT2)

    # ----------------------------
    # Train/val datamodule
    # ----------------------------
    dm = Flickr30kClipFeatureDataModule(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        clip_model_name=CLIP_MODEL_NAME,
        tokenizer_name=TOKENIZER_NAME,
        max_caption_len=MAX_CAPTION_LEN,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        train_sample_size=TRAIN_SAMPLE_SIZE,
        val_sample_size=VAL_SAMPLE_SIZE,
        caption_mode=CAPTION_MODE,
        add_eos_token=ADD_EOS_TOKEN,
        normalize_features=NORMALIZE_CLIP_FEATURES,
        cache_dtype=CACHE_DTYPE,
        device=DEVICE,
        eval_split="val",
    )

    dm.prepare_data()
    dm.setup()

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    tokenizer = dm.tokenizer
    assert tokenizer is not None

    pad_token_id = int(tokenizer.pad_token_id)
    eos_token_id = int(tokenizer.eos_token_id)

    clip_dim = int(dm.feature_dim)
    model = build_model(
        clip_dim=clip_dim,
        pad_token_id=pad_token_id,
    )

    print(f"[OK] Total parameters:     {count_total_parameters(model):,}")
    print(f"[OK] Trainable parameters: {count_trainable_parameters(model):,}")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    total_training_steps = len(train_loader) * int(EPOCHS)
    warmup_steps = min(int(WARMUP_STEPS), max(0, total_training_steps - 1))

    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    print(f"[INFO] Total training steps: {total_training_steps}")
    print(f"[INFO] Warmup steps: {warmup_steps}")

    scaler = GradScaler(enabled=USE_AMP and DEVICE.type == "cuda")

    best_val_loss = float("inf")
    bad_epochs = 0
    history: List[Dict[str, Any]] = []

    latest_path = CHECKPOINT_DIR / "latest.pt"
    best_path = CHECKPOINT_DIR / "best.pt"

    # ----------------------------
    # Training loop
    # ----------------------------
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
        )

        val_loss = validate_one_epoch(
            model=model,
            loader=val_loader,
            epoch=epoch,
        )

        current_lr = scheduler.get_last_lr()[0]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": min(best_val_loss, val_loss),
            "lr": current_lr,
            "warmup_steps": warmup_steps,
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"lr={current_lr:.2e}"
        )

        save_checkpoint(
            path=latest_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
            history=history,
            clip_dim=clip_dim,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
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
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                best_val_loss=best_val_loss,
                history=history,
                clip_dim=clip_dim,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
            )

            print(f"[OK] Saved best model: {best_path} | val_loss={best_val_loss:.4f}")
            print_sample_generation(
                model=model,
                loader=val_loader,
                tokenizer=tokenizer,
                eos_token_id=eos_token_id,
                num_samples=3,
            )
        else:
            bad_epochs += 1
            print(f"[INFO] No improvement: {bad_epochs}/{EARLY_STOP_PATIENCE}")

            if bad_epochs >= EARLY_STOP_PATIENCE:
                print("[INFO] Early stopping.")
                break

    # ----------------------------
    # Final test prediction generation
    # ----------------------------
    print("\n" + "=" * 100)
    print("Generating final Flickr30k test predictions from best checkpoint")
    print("=" * 100)

    test_dm = Flickr30kClipFeatureDataModule(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        clip_model_name=CLIP_MODEL_NAME,
        tokenizer_name=TOKENIZER_NAME,
        max_caption_len=MAX_CAPTION_LEN,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,

        # Không cần load train cache khi chỉ test.
        train_sample_size=0,
        val_sample_size=None,

        caption_mode=CAPTION_MODE,
        add_eos_token=ADD_EOS_TOKEN,
        normalize_features=NORMALIZE_CLIP_FEATURES,
        cache_dtype=CACHE_DTYPE,
        device=DEVICE,
        eval_split="test",
    )

    test_dm.prepare_data()
    test_dm.setup()

    test_tokenizer = test_dm.tokenizer
    assert test_tokenizer is not None

    test_pad_token_id = int(test_tokenizer.pad_token_id)
    test_eos_token_id = int(test_tokenizer.eos_token_id)
    test_clip_dim = int(test_dm.feature_dim)

    best_model = load_best_model_for_eval(
        checkpoint_path=best_path,
        clip_dim=test_clip_dim,
        pad_token_id=test_pad_token_id,
    )

    generate_predictions_jsonl(
        model=best_model,
        loader=test_dm.val_dataloader(),
        tokenizer=test_tokenizer,
        output_path=PRED_OUTPUT_PATH,
        checkpoint_path=best_path,
        eos_token_id=test_eos_token_id,
        split="test",
    )

    print("\nDone.")
    print("Best checkpoint:", best_path)
    print("Latest checkpoint:", latest_path)
    print("Prediction JSONL:", PRED_OUTPUT_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()