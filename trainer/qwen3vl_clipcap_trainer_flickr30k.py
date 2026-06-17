from __future__ import annotations

"""
qwen3vl_clipcap_trainer_flickr30k.py

Train a ClipCap-style caption decoder on Flickr30k using precomputed
Qwen/Qwen3-VL-Embedding-2B image embeddings.

Expected project structure:
    image-captioning-coco/
    ├── datamodules/
    │   └── flickr30k_qwen3vl_embedding_feature_datamodule.py
    ├── models/
    │   └── clipcap_model.py
    └── trainer/
        └── qwen3vl_clipcap_trainer_flickr30k.py

Recommended run:
    python trainer/qwen3vl_clipcap_trainer_flickr30k.py

Notes:
    - This trains a NEW mapper because Qwen3-VL features are normally 2048-d,
      while old CLIP ViT-B/32 ClipCap checkpoints are 512-d.
    - The datamodule exposes qwen3vl_features/vlm_features/clip_features aliases.
      This script uses batch["clip_features"] for compatibility with ClipCapModel.
    - Use TRAIN_EVAL_SPLIT="val" for clean early stopping. If you set it to "test",
      do not treat the final test metrics as fully held-out.
"""

import json
import math
import random
import re
import sys
import time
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

from datamodules.flickr30k_qwen3vl_embedding_feature_datamodule import (  # noqa: E402
    Flickr30kQwen3VLEmbeddingFeatureDataModule,
)
from models.clipcap_model import (  # noqa: E402
    ClipCapModel,
    build_clipcap_transformer_frozen_gpt2,
)


# ============================================================
# 1. Config
# ============================================================

# Dataset
FLICKR30K_ROOT = Path("/content/flickr30k")
FLICKR30K_PROCESSED_DIR = Path("/content/flickr30k/processed")

# Qwen feature encoder metadata. The heavy encoder is only used if cache is missing.
QWEN_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
QWEN_IMAGE_INPUT_FORMAT = "dict_path"  # if local path fails, try "dict_file_uri"
QWEN_MODEL_KWARGS = {"torch_dtype": "auto"}

# Decoder
GPT2_NAME = "gpt2"
TOKENIZER_NAME = "gpt2"
MAX_CAPTION_LEN = 40
MAX_NEW_TOKENS = 20

# Data loading
BATCH_SIZE = 32
FEATURE_BATCH_SIZE = 2   # only used if Qwen image feature cache is missing
NUM_WORKERS = 0          # safer with Qwen/SentenceTransformer cache extraction
CAPTION_MODE = "all"    # all image-caption pairs for training
ADD_EOS_TOKEN = True
NORMALIZE_QWEN_FEATURES = True
CACHE_DTYPE = "float16"
PIN_MEMORY = True

# Split used for validation/early stopping.
# Use "val" for clean training. Set to "test" only if you intentionally want to reuse test cache.
TRAIN_EVAL_SPLIT = "val"

# Debug knobs. Set None for full run.
TRAIN_SAMPLE_SIZE: Optional[int] = None
VAL_SAMPLE_SIZE: Optional[int] = None

# Training
EPOCHS = 10
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 5000
GRAD_ACCUM_STEPS = 1
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE = 3
USE_AMP = True
SEED = 42
SAVE_EVERY_EPOCH = False
PRINT_SAMPLE_ON_BEST = True

# Final prediction generation on held-out Flickr30k test.
RUN_FINAL_TEST = True
TEST_SAMPLE_SIZE: Optional[int] = None

# Output
RUN_ID = "qwen3vl_clipcap_flickr30k_self_finetune_greedy"
MODEL_NAME = "qwen3vl_clipcap"
TRAIN_DATASET = "flickr30k"
TEST_DATASET = "flickr30k"
DECODE_METHOD = "greedy"
BEAM_WIDTH = None

OUTPUT_DIR = PROJECT_ROOT / "runs" / "flickr30k_qwen3vl_clipcap_self_finetune"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
HISTORY_PATH = OUTPUT_DIR / "history.json"
CONFIG_PATH = OUTPUT_DIR / "config.json"
PRED_OUTPUT_PATH = (
    PROJECT_ROOT
    / "runs"
    / "eval_outputs"
    / "flickr30k_test"
    / "qwen3vl_clipcap_flickr30k_self_finetune_greedy.jsonl"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_caption(text: str) -> str:
    text = str(text).replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    # light punctuation cleanup for GPT-2 BPE decoding artifacts
    text = text.replace(" .", ".").replace(" ,", ",")
    text = text.replace(" !", "!").replace(" ?", "?")
    text = text.replace(" ;", ";").replace(" :", ":")
    return text.strip()


def to_jsonable_id(x: Any) -> Any:
    if torch.is_tensor(x):
        x = x.detach().cpu().item() if x.ndim == 0 else x.detach().cpu().tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def unwrap_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model", "net"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        tensor_items = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
        if tensor_items:
            return tensor_items
    raise TypeError(f"Cannot unwrap checkpoint type: {type(checkpoint)}")


def freeze_gpt2_eval_if_needed(model: ClipCapModel) -> None:
    """Keep frozen GPT-2 deterministic while allowing mapper dropout/train mode."""
    if bool(getattr(model, "freeze_gpt2", False)):
        model.gpt2.eval()


def count_trainable_params(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
    }


def build_config_dict() -> Dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "qwen_model_name": QWEN_MODEL_NAME,
        "gpt2_name": GPT2_NAME,
        "tokenizer_name": TOKENIZER_NAME,
        "flickr30k_root": str(FLICKR30K_ROOT),
        "processed_dir": str(FLICKR30K_PROCESSED_DIR),
        "train_eval_split": TRAIN_EVAL_SPLIT,
        "batch_size": BATCH_SIZE,
        "feature_batch_size": FEATURE_BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "caption_mode": CAPTION_MODE,
        "max_caption_len": MAX_CAPTION_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "normalize_qwen_features": NORMALIZE_QWEN_FEATURES,
        "cache_dtype": CACHE_DTYPE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": WARMUP_STEPS,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "max_grad_norm": MAX_GRAD_NORM,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "use_amp": USE_AMP,
        "seed": SEED,
    }


def save_checkpoint(
    path: str | Path,
    model: ClipCapModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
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

    obj = {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "model_state_dict": model.state_dict(),
        "mapper_state_dict": model.mapper.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "best_val_loss": float(best_val_loss),
        "history": history,
        "clip_dim": int(clip_dim),
        "feature_dim": int(clip_dim),
        "pad_token_id": int(pad_token_id),
        "eos_token_id": int(eos_token_id),
        "qwen_model_name": QWEN_MODEL_NAME,
        "gpt2_name": GPT2_NAME,
        "tokenizer_name": TOKENIZER_NAME,
        "prefix_length": int(model.prefix_length),
        "prefix_length_clip": int(model.prefix_length_clip),
        "mapping_type": str(model.mapping_type),
        "freeze_gpt2": bool(model.freeze_gpt2),
        "caption_mode": CAPTION_MODE,
        "normalize_qwen_features": NORMALIZE_QWEN_FEATURES,
        "config": build_config_dict(),
    }
    torch.save(obj, path)


def load_model_for_eval(
    checkpoint_path: str | Path,
    clip_dim: int,
    pad_token_id: int,
) -> ClipCapModel:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    ckpt_clip_dim = int(checkpoint.get("clip_dim", checkpoint.get("feature_dim", clip_dim)))

    model = build_clipcap_transformer_frozen_gpt2(
        clip_dim=ckpt_clip_dim,
        gpt2_name=checkpoint.get("gpt2_name", GPT2_NAME),
        pad_token_id=int(checkpoint.get("pad_token_id", pad_token_id)),
    )

    state_dict = unwrap_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


# ============================================================
# 3. Train / eval loops
# ============================================================

def train_one_epoch(
    model: ClipCapModel,
    loader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: GradScaler,
    epoch: int,
) -> float:
    model.train()
    freeze_gpt2_eval_if_needed(model)

    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    running_loss = 0.0
    num_batches = 0

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=f"Train epoch {epoch}", leave=False)

    for step, batch in enumerate(pbar, start=1):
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
            loss_for_backward = loss / max(1, int(GRAD_ACCUM_STEPS))

        scaler.scale(loss_for_backward).backward()

        if step % GRAD_ACCUM_STEPS == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            if MAX_GRAD_NORM is not None and MAX_GRAD_NORM > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=float(MAX_GRAD_NORM),
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

            # model.train() may have been affected by nested calls; keep GPT-2 deterministic.
            freeze_gpt2_eval_if_needed(model)

        loss_value = float(loss.detach().item())
        running_loss += loss_value
        num_batches += 1
        pbar.set_postfix(loss=f"{running_loss / max(1, num_batches):.4f}")

    return running_loss / max(1, num_batches)


@torch.no_grad()
def evaluate_loss(model: ClipCapModel, loader, epoch: int, split: str) -> float:
    model.eval()
    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    running_loss = 0.0
    num_batches = 0

    for batch in tqdm(loader, desc=f"Eval {split} epoch {epoch}", leave=False):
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

        running_loss += float(loss.detach().item())
        num_batches += 1

    return running_loss / max(1, num_batches)


@torch.no_grad()
def print_sample_generation(
    model: ClipCapModel,
    loader,
    tokenizer,
    eos_token_id: int,
    num_samples: int = 3,
) -> None:
    model.eval()
    amp_enabled = USE_AMP and DEVICE.type == "cuda"

    try:
        batch = next(iter(loader))
    except StopIteration:
        print("[WARN] Empty loader, cannot print samples.")
        return

    clip_features = batch["clip_features"].to(DEVICE, non_blocking=True)

    with autocast(enabled=amp_enabled):
        generated_ids = model.generate_greedy(
            clip_features=clip_features,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=eos_token_id,
        )

    generated_ids = generated_ids.detach().cpu()
    n = min(int(num_samples), generated_ids.size(0))

    print("\n[SAMPLE GENERATION]")
    for i in range(n):
        pred = tokenizer.decode(
            generated_ids[i].tolist(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        pred = clean_caption(pred)
        refs = batch["all_captions"][i]
        print(f"- image_id={batch['image_ids'][i]} | file={batch['file_names'][i]}")
        print(f"  pred: {pred}")
        if refs:
            print(f"  ref : {refs[0]}")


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

    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    total = 0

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
                clean_up_tokenization_spaces=True,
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
                "qwen_model_name": QWEN_MODEL_NAME,
                "tokenizer_name": TOKENIZER_NAME,
                "gpt2_name": GPT2_NAME,
                "clip_dim": int(model.clip_dim),
                "feature_dim": int(model.clip_dim),
                "mapping_type": str(model.mapping_type),
                "prefix_length": int(model.prefix_length),
                "prefix_length_clip": int(model.prefix_length_clip),
                "freeze_gpt2": bool(model.freeze_gpt2),
                "caption_mode": CAPTION_MODE,
                "normalize_qwen_features": NORMALIZE_QWEN_FEATURES,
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
# 4. Main
# ============================================================

def main() -> None:
    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(build_config_dict(), f, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("Train Qwen3-VL-Embedding-2B + ClipCap on Flickr30k")
    print("=" * 100)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Device: {DEVICE}")
    print(f"Train eval split: {TRAIN_EVAL_SPLIT}")
    if TRAIN_EVAL_SPLIT == "test":
        print("[WARN] You are using test split for validation/early stopping. This is not a clean final test protocol.")

    # ----------------------------
    # Data
    # ----------------------------
    dm = Flickr30kQwen3VLEmbeddingFeatureDataModule(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        model_name=QWEN_MODEL_NAME,
        tokenizer_name=TOKENIZER_NAME,
        max_caption_len=MAX_CAPTION_LEN,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle_train=True,
        train_sample_size=TRAIN_SAMPLE_SIZE,
        val_sample_size=VAL_SAMPLE_SIZE,
        caption_mode=CAPTION_MODE,
        add_eos_token=ADD_EOS_TOKEN,
        normalize_features=NORMALIZE_QWEN_FEATURES,
        cache_dtype=CACHE_DTYPE,
        pin_memory=PIN_MEMORY,
        device=DEVICE,
        eval_split=TRAIN_EVAL_SPLIT,
        image_input_format=QWEN_IMAGE_INPUT_FORMAT,
        model_kwargs=QWEN_MODEL_KWARGS,
    )
    dm.prepare_data()
    dm.setup()

    tokenizer = dm.tokenizer
    assert tokenizer is not None

    pad_token_id = int(tokenizer.pad_token_id)
    eos_token_id = int(tokenizer.eos_token_id)
    clip_dim = int(dm.feature_dim)

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    print(f"[OK] Feature dim: {clip_dim}")
    print(f"[OK] Train batches: {len(train_loader)}")
    print(f"[OK] Eval batches:  {len(val_loader)}")

    # ----------------------------
    # Model
    # ----------------------------
    model = build_clipcap_transformer_frozen_gpt2(
        clip_dim=clip_dim,
        gpt2_name=GPT2_NAME,
        pad_token_id=pad_token_id,
    )
    model.to(DEVICE)

    # Avoid KV cache during training/eval forward.
    model.gpt2.config.use_cache = False

    counts = count_trainable_params(model)
    print(f"[OK] Total parameters:     {counts['total']:,}")
    print(f"[OK] Trainable parameters: {counts['trainable']:,}")
    print(f"[OK] Frozen parameters:    {counts['frozen']:,}")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    update_steps_per_epoch = math.ceil(len(train_loader) / max(1, int(GRAD_ACCUM_STEPS)))
    total_training_steps = int(EPOCHS * update_steps_per_epoch)
    warmup_steps = min(int(WARMUP_STEPS), max(0, total_training_steps - 1))

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    scaler = GradScaler(enabled=amp_enabled)

    print(f"[OK] AMP enabled: {amp_enabled}")
    print(f"[OK] Total optimizer steps: {total_training_steps}")
    print(f"[OK] Warmup steps: {warmup_steps}")

    # ----------------------------
    # Training
    # ----------------------------
    best_val_loss = float("inf")
    bad_epochs = 0
    history: List[Dict[str, Any]] = []

    latest_path = CHECKPOINT_DIR / "latest.pt"
    best_path = CHECKPOINT_DIR / "best.pt"

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
        )
        val_loss = evaluate_loss(
            model=model,
            loader=val_loader,
            epoch=epoch,
            split=TRAIN_EVAL_SPLIT,
        )

        current_lr = float(scheduler.get_last_lr()[0]) if scheduler is not None else LEARNING_RATE
        elapsed_min = (time.time() - start_time) / 60.0

        row = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "best_val_loss_before_update": float(best_val_loss),
            "lr": current_lr,
            "elapsed_min": elapsed_min,
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"{TRAIN_EVAL_SPLIT}_loss={val_loss:.4f} | "
            f"lr={current_lr:.2e} | "
            f"elapsed={elapsed_min:.1f}m"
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
            best_val_loss=min(best_val_loss, val_loss),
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

            if PRINT_SAMPLE_ON_BEST:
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

        if SAVE_EVERY_EPOCH:
            save_checkpoint(
                path=CHECKPOINT_DIR / f"epoch_{epoch:03d}.pt",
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

    # ----------------------------
    # Final test prediction generation
    # ----------------------------
    if RUN_FINAL_TEST:
        print("\n" + "=" * 100)
        print("Generating final Flickr30k test predictions from best checkpoint")
        print("=" * 100)

        test_dm = Flickr30kQwen3VLEmbeddingFeatureDataModule(
            flickr30k_root=FLICKR30K_ROOT,
            processed_dir=FLICKR30K_PROCESSED_DIR,
            model_name=QWEN_MODEL_NAME,
            tokenizer_name=TOKENIZER_NAME,
            max_caption_len=MAX_CAPTION_LEN,
            batch_size=BATCH_SIZE,
            feature_batch_size=FEATURE_BATCH_SIZE,
            num_workers=NUM_WORKERS,
            shuffle_train=False,
            train_sample_size=0,  # no need to load train cache during test-only stage
            val_sample_size=TEST_SAMPLE_SIZE,
            caption_mode=CAPTION_MODE,
            add_eos_token=ADD_EOS_TOKEN,
            normalize_features=NORMALIZE_QWEN_FEATURES,
            cache_dtype=CACHE_DTYPE,
            pin_memory=PIN_MEMORY,
            device=DEVICE,
            eval_split="test",
            image_input_format=QWEN_IMAGE_INPUT_FORMAT,
            model_kwargs=QWEN_MODEL_KWARGS,
        )
        test_dm.prepare_data()
        test_dm.setup()

        test_tokenizer = test_dm.tokenizer
        assert test_tokenizer is not None

        best_model = load_model_for_eval(
            checkpoint_path=best_path,
            clip_dim=int(test_dm.feature_dim),
            pad_token_id=int(test_tokenizer.pad_token_id),
        )

        generate_predictions_jsonl(
            model=best_model,
            loader=test_dm.val_dataloader(),
            tokenizer=test_tokenizer,
            output_path=PRED_OUTPUT_PATH,
            checkpoint_path=best_path,
            eos_token_id=int(test_tokenizer.eos_token_id),
            split="test",
        )

    print("\nDone.")
    print("Best checkpoint:", best_path)
    print("Latest checkpoint:", latest_path)
    print("History:", HISTORY_PATH)
    print("Config:", CONFIG_PATH)
    if RUN_FINAL_TEST:
        print("Prediction JSONL:", PRED_OUTPUT_PATH)


if __name__ == "__main__":
    main()
