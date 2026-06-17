from __future__ import annotations

import gc
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


from datamodules.coco_qwen3vl_embedding_feature_datamodule import (
    CocoQwen3VLEmbeddingFeatureDataModule,
)

from models.clipcap_model import (
    ClipCapModel,
    build_clipcap_transformer_frozen_gpt2,
)


# ============================================================
# 1. Config
# ============================================================

# ----------------------------
# Dataset paths
# ----------------------------
COCO_ROOT = Path("/content/coco2017")
PROCESSED_DIR = Path("/content/coco2017/processed")

# ----------------------------
# Output paths
# ----------------------------
RUN_NAME = "qwen3vl_embedding_cap_coco"
OUTPUT_DIR = PROJECT_ROOT / "runs" / RUN_NAME
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
HISTORY_PATH = OUTPUT_DIR / "history.json"
CONFIG_PATH = OUTPUT_DIR / "config.json"

# ----------------------------
# Qwen3-VL-Embedding encoder
# ----------------------------
QWEN3VL_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"

# Nếu dict_path lỗi với sentence-transformers/qwen-vl-utils,
# đổi thành "dict_file_uri".
IMAGE_INPUT_FORMAT = "dict_path"

# Qwen embedding thường dùng tốt hơn khi normalize cho cosine space.
# Nhưng vì ta train mapper captioning, normalize=True/False đều là ablation hợp lệ.
NORMALIZE_FEATURES = True

# Cache feature để lần sau không phải encode lại ảnh.
CACHE_DTYPE = "float16"

# Feature extraction batch size:
# - T4/L4: 1 hoặc 2
# - A100/H100: có thể thử 4/8 nếu VRAM ổn
FEATURE_BATCH_SIZE = 2

# None => tự dùng cuda nếu có.
FEATURE_DEVICE = None

# Model kwargs cho SentenceTransformer / HF model.
# Nếu bị lỗi dtype/device_map, bỏ model_kwargs hoặc đổi torch_dtype.
QWEN_MODEL_KWARGS: Optional[Dict[str, Any]] = {
    "torch_dtype": "auto",
}

# ----------------------------
# GPT-2 decoder / ClipCap mapper
# ----------------------------
TOKENIZER_NAME = "gpt2"
GPT2_NAME = "gpt2"

# ClipCap transformer mapper trong model của bạn đang dùng:
# prefix_length=40, prefix_length_clip=40, GPT-2 frozen.
# Config này nằm trong build_clipcap_transformer_frozen_gpt2().
MAX_CAPTION_LEN = 40
ADD_EOS_TOKEN = True
CAPTION_MODE = "all"

# ----------------------------
# Dataloader
# ----------------------------
BATCH_SIZE = 54
NUM_WORKERS = 2
PIN_MEMORY = True
SHUFFLE_TRAIN = True
CHECK_IMAGE_FILES = False
CREATE_FLAT_CSV = True

# Full train: không sample.
TRAIN_SAMPLE_SIZE = None
VAL_SAMPLE_SIZE = None

# ----------------------------
# Optimization
# ----------------------------
EPOCHS = 10
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
GRAD_ACCUM_STEPS = 1
MAX_GRAD_NORM = 1.0
USE_AMP = True

# ----------------------------
# Saving / early stopping
# ----------------------------
SAVE_EVERY_EPOCH = False
EARLY_STOP_PATIENCE: Optional[int] = 3

# In captioning, val loss không phải metric cuối cùng.
# Nhưng dùng để chọn checkpoint là hợp lý cho phase train mapper.
PRINT_SAMPLES_EVERY_EPOCH = True
NUM_PRINT_SAMPLES = 3
SAMPLE_MAX_NEW_TOKENS = 30

# Resume nếu cần.
RESUME_CHECKPOINT: Optional[Path] = None
# RESUME_CHECKPOINT = CHECKPOINT_DIR / "latest.pt"

PRED_OUTPUT_DIR = PROJECT_ROOT / "runs" / "eval_outputs" / "coco_val"
PRED_OUTPUT_PATH = PRED_OUTPUT_DIR / "qwen3vl_embedding_cap_coco_greedy.jsonl"

MODEL_NAME = "qwen3vl_embedding_cap"
RUN_ID = "qwen3vl_embedding_cap_coco_val_greedy"

TRAIN_DATASET = "coco"
TEST_DATASET = "coco"
SPLIT = "val"

DECODE_METHOD = "greedy"
BEAM_WIDTH = None
MAX_NEW_TOKENS = 20

SEED = 42


# ============================================================
# 2. Utils
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_history(row: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []

    history.append(row)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def get_param_count(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
    }


def format_num(x: int) -> str:
    return f"{int(x):,}"


def build_config_dict() -> Dict[str, Any]:
    return {
        "run_name": RUN_NAME,
        "project_root": str(PROJECT_ROOT),
        "coco_root": str(COCO_ROOT),
        "processed_dir": str(PROCESSED_DIR),
        "output_dir": str(OUTPUT_DIR),
        "checkpoint_dir": str(CHECKPOINT_DIR),

        "qwen3vl_model_name": QWEN3VL_MODEL_NAME,
        "image_input_format": IMAGE_INPUT_FORMAT,
        "normalize_features": NORMALIZE_FEATURES,
        "cache_dtype": CACHE_DTYPE,
        "feature_batch_size": FEATURE_BATCH_SIZE,
        "feature_device": str(FEATURE_DEVICE),
        "qwen_model_kwargs": QWEN_MODEL_KWARGS,

        "tokenizer_name": TOKENIZER_NAME,
        "gpt2_name": GPT2_NAME,
        "max_caption_len": MAX_CAPTION_LEN,
        "caption_mode": CAPTION_MODE,
        "add_eos_token": ADD_EOS_TOKEN,

        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "shuffle_train": SHUFFLE_TRAIN,
        "check_image_files": CHECK_IMAGE_FILES,
        "create_flat_csv": CREATE_FLAT_CSV,
        "train_sample_size": TRAIN_SAMPLE_SIZE,
        "val_sample_size": VAL_SAMPLE_SIZE,

        "epochs": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "max_grad_norm": MAX_GRAD_NORM,
        "use_amp": USE_AMP,

        "save_every_epoch": SAVE_EVERY_EPOCH,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "seed": SEED,
    }


def save_checkpoint(
    path: Path,
    model: ClipCapModel,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    epoch: int,
    global_step: int,
    train_loss: float,
    val_loss: float,
    best_val_loss: float,
    feature_dim: int,
    tokenizer_name: str,
    config: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "model_name": "qwen3vl_embedding_cap",
        "epoch": int(epoch),
        "global_step": int(global_step),

        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "best_val_loss": float(best_val_loss),

        # Critical reconstruction metadata
        "encoder_model_name": QWEN3VL_MODEL_NAME,
        "feature_dim": int(feature_dim),
        "clip_dim": int(feature_dim),

        "tokenizer_name": tokenizer_name,
        "gpt2_name": GPT2_NAME,

        "pad_token_id": int(model.pad_token_id),
        "prefix_length": int(model.prefix_length),
        "prefix_length_clip": int(model.prefix_length_clip),
        "mapping_type": str(model.mapping_type),
        "freeze_gpt2": bool(model.freeze_gpt2),

        # Main trained part.
        # GPT-2 is frozen in build_clipcap_transformer_frozen_gpt2,
        # so saving mapper_state_dict is enough and much smaller.
        "mapper_state_dict": model.mapper.state_dict(),

        # Also save full train states for resume.
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),

        "config": config,
    }

    torch.save(ckpt, path)


def load_resume_checkpoint(
    checkpoint_path: Optional[Path],
    model: ClipCapModel,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
) -> Tuple[int, int, float]:
    if checkpoint_path is None:
        return 1, 0, float("inf")

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    if "mapper_state_dict" in ckpt:
        model.mapper.load_state_dict(ckpt["mapper_state_dict"], strict=True)
    elif "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    else:
        raise KeyError(
            "Checkpoint must contain 'mapper_state_dict' or 'model_state_dict'."
        )

    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    global_step = int(ckpt.get("global_step", 0))
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    print(f"[OK] Resumed checkpoint: {checkpoint_path}")
    print(f"[OK] start_epoch={start_epoch}, global_step={global_step}, best_val_loss={best_val_loss:.4f}")

    return start_epoch, global_step, best_val_loss


# ============================================================
# 3. Train / Validate
# ============================================================

def train_one_epoch(
    model: ClipCapModel,
    train_loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    global_step: int,
) -> Tuple[float, int]:
    model.train()

    amp_enabled = bool(USE_AMP and device.type == "cuda")
    running_loss = 0.0

    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} train", dynamic_ncols=True)

    for step, batch in enumerate(pbar, start=1):
        clip_features = batch["clip_features"].to(device, non_blocking=True)
        caption_ids = batch["caption_ids"].to(device, non_blocking=True)
        caption_attention_mask = batch["caption_attention_mask"].to(
            device,
            non_blocking=True,
        )

        with autocast(enabled=amp_enabled):
            out = model(
                clip_features=clip_features,
                caption_ids=caption_ids,
                caption_attention_mask=caption_attention_mask,
            )

            loss = out.loss
            if loss is None:
                raise RuntimeError("model(...) returned loss=None.")

            loss_to_backward = loss / int(GRAD_ACCUM_STEPS)

        scaler.scale(loss_to_backward).backward()

        should_update = (
            step % int(GRAD_ACCUM_STEPS) == 0
            or step == len(train_loader)
        )

        if should_update:
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=float(MAX_GRAD_NORM),
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        loss_value = float(loss.detach().item())
        running_loss += loss_value

        avg_loss = running_loss / max(1, step)
        pbar.set_postfix(
            {
                "loss": f"{avg_loss:.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            }
        )

    return running_loss / max(1, len(train_loader)), global_step


@torch.no_grad()
def validate_one_epoch(
    model: ClipCapModel,
    val_loader,
    device: torch.device,
    epoch: int,
) -> float:
    model.eval()

    amp_enabled = bool(USE_AMP and device.type == "cuda")
    running_loss = 0.0

    pbar = tqdm(val_loader, desc=f"Epoch {epoch} val", dynamic_ncols=True)

    for step, batch in enumerate(pbar, start=1):
        clip_features = batch["clip_features"].to(device, non_blocking=True)
        caption_ids = batch["caption_ids"].to(device, non_blocking=True)
        caption_attention_mask = batch["caption_attention_mask"].to(
            device,
            non_blocking=True,
        )

        with autocast(enabled=amp_enabled):
            out = model(
                clip_features=clip_features,
                caption_ids=caption_ids,
                caption_attention_mask=caption_attention_mask,
            )

            loss = out.loss
            if loss is None:
                raise RuntimeError("model(...) returned loss=None during validation.")

        loss_value = float(loss.detach().item())
        running_loss += loss_value

        avg_loss = running_loss / max(1, step)
        pbar.set_postfix({"val_loss": f"{avg_loss:.4f}"})

    return running_loss / max(1, len(val_loader))


@torch.no_grad()
def print_sample_predictions(
    model: ClipCapModel,
    val_loader,
    tokenizer,
    device: torch.device,
    num_samples: int = 3,
    max_new_tokens: int = 30,
) -> None:
    model.eval()

    batch = next(iter(val_loader))
    clip_features = batch["clip_features"][:num_samples].to(device)

    generated_ids = model.generate_greedy(
        clip_features=clip_features,
        max_new_tokens=max_new_tokens,
        eos_token_id=int(tokenizer.eos_token_id),
    )

    if generated_ids.ndim == 1:
        generated_ids = generated_ids.unsqueeze(0)

    print("\n[SAMPLE PREDICTIONS]")

    n = min(num_samples, generated_ids.size(0))

    for i in range(n):
        ids = generated_ids[i].detach().cpu().tolist()

        pred = tokenizer.decode(
            ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()

        image_id = batch["image_ids"][i]
        file_name = batch["file_names"][i]
        refs = batch.get("all_captions", [[]])[i]
        ref0 = refs[0] if refs else ""

        print(f"[{i}] image_id={image_id} | file={file_name}")
        print(f"    pred: {pred}")
        print(f"    ref : {ref0}")

    print()


def to_jsonable_id(x: Any) -> Any:
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if torch.is_tensor(x):
        if x.ndim == 0:
            return x.detach().cpu().item()
        return x.detach().cpu().tolist()
    return x


def clean_caption_text(text: str) -> str:
    text = str(text).replace("\n", " ").replace("\t", " ")
    text = " ".join(text.split())
    return text.strip()


def write_jsonl_row(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_mapper_for_eval(
    model: ClipCapModel,
    checkpoint_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location=device)

    if "mapper_state_dict" not in ckpt:
        raise KeyError(f"Checkpoint does not contain mapper_state_dict: {checkpoint_path}")

    model.mapper.load_state_dict(ckpt["mapper_state_dict"], strict=True)
    model.to(device)
    model.eval()

    return ckpt


@torch.no_grad()
def generate_eval_jsonl(
    model: ClipCapModel,
    val_loader,
    tokenizer,
    device: torch.device,
    checkpoint_path: Path,
    feature_dim: int,
    image_path_by_id: Dict[str, str],
    output_path: Path = PRED_OUTPUT_PATH,
) -> None:
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    total = 0

    print(f"[INFO] Generating eval JSONL -> {output_path}")

    for batch in tqdm(val_loader, desc="Generating COCO val captions", dynamic_ncols=True):
        clip_features = batch["clip_features"].to(device, non_blocking=True)

        generated_ids = model.generate_greedy(
            clip_features=clip_features,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=int(tokenizer.eos_token_id),
        )

        if generated_ids.ndim == 1:
            generated_ids = generated_ids.unsqueeze(0)

        generated_ids = generated_ids.detach().cpu()

        image_ids = batch["image_ids"]
        file_names = batch["file_names"]
        all_captions = batch["all_captions"]

        for i in range(generated_ids.size(0)):
            image_id = to_jsonable_id(image_ids[i])
            file_name = str(file_names[i])

            generated_caption = tokenizer.decode(
                generated_ids[i].tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            generated_caption = clean_caption_text(generated_caption)

            image_path = image_path_by_id.get(
                str(image_id),
                f"val2017/{file_name}",
            )

            row = {
                "run_id": RUN_ID,
                "model_name": MODEL_NAME,
                "checkpoint": str(checkpoint_path),

                "train_dataset": TRAIN_DATASET,
                "test_dataset": TEST_DATASET,
                "split": SPLIT,

                "decode_method": DECODE_METHOD,
                "beam_width": BEAM_WIDTH,
                "max_new_tokens": MAX_NEW_TOKENS,

                "encoder_model_name": QWEN3VL_MODEL_NAME,
                "feature_dim": int(feature_dim),
                "normalize_features": bool(NORMALIZE_FEATURES),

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

        print("\n[DEBUG] First prediction row:")
        print(json.dumps(first_row, ensure_ascii=False, indent=2))

# ============================================================
# 4. Main
# ============================================================

def main() -> None:
    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    config = build_config_dict()
    save_json(config, CONFIG_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OK] Training device: {device}")
    print(f"[OK] Output dir: {OUTPUT_DIR}")

    # --------------------------------------------------------
    # DataModule
    # --------------------------------------------------------
    dm = CocoQwen3VLEmbeddingFeatureDataModule(
        coco_root=COCO_ROOT,
        processed_dir=PROCESSED_DIR,

        model_name=QWEN3VL_MODEL_NAME,
        tokenizer_name=TOKENIZER_NAME,

        max_caption_len=MAX_CAPTION_LEN,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,

        shuffle_train=SHUFFLE_TRAIN,
        check_image_files=CHECK_IMAGE_FILES,
        create_flat_csv=CREATE_FLAT_CSV,

        train_sample_size=TRAIN_SAMPLE_SIZE,
        val_sample_size=VAL_SAMPLE_SIZE,

        caption_mode=CAPTION_MODE,
        add_eos_token=ADD_EOS_TOKEN,

        normalize_features=NORMALIZE_FEATURES,
        cache_dtype=CACHE_DTYPE,
        pin_memory=PIN_MEMORY,

        device=FEATURE_DEVICE,
        image_input_format=IMAGE_INPUT_FORMAT,
        model_kwargs=QWEN_MODEL_KWARGS,
    )

    dm.prepare_data()
    dm.setup()

    # Sau khi feature đã cache/load xong, dọn VRAM nếu Qwen model vừa được dùng.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    if dm.feature_dim is None:
        raise RuntimeError("dm.feature_dim is None. Check datamodule setup().")

    if dm.tokenizer is None:
        raise RuntimeError("dm.tokenizer is None. Check datamodule setup().")

    feature_dim = int(dm.feature_dim)
    tokenizer = dm.tokenizer

    print(f"[OK] Qwen3VL feature dim: {feature_dim}")
    print(f"[OK] Train batches: {len(train_loader)}")
    print(f"[OK] Val batches: {len(val_loader)}")
    print(f"[OK] Tokenizer vocab size: {len(tokenizer)}")
    print(f"[OK] pad_token_id: {tokenizer.pad_token_id}")
    print(f"[OK] eos_token_id: {tokenizer.eos_token_id}")

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    model = build_clipcap_transformer_frozen_gpt2(
        clip_dim=feature_dim,
        gpt2_name=GPT2_NAME,
        pad_token_id=int(tokenizer.pad_token_id),
    ).to(device)

    counts = get_param_count(model)
    print("[OK] Model parameters:")
    print(f"     total:     {format_num(counts['total'])}")
    print(f"     trainable: {format_num(counts['trainable'])}")
    print(f"     frozen:    {format_num(counts['frozen'])}")

    # Sai lầm thường gặp: train cả GPT-2 mà không biết.
    # Với builder này, GPT-2 phải frozen.
    if counts["trainable"] <= 0:
        raise RuntimeError("No trainable parameters found.")

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = AdamW(
        trainable_params,
        lr=float(LR),
        weight_decay=float(WEIGHT_DECAY),
    )

    update_steps_per_epoch = math.ceil(len(train_loader) / int(GRAD_ACCUM_STEPS))
    total_training_steps = int(update_steps_per_epoch * EPOCHS)
    warmup_steps = int(total_training_steps * float(WARMUP_RATIO))

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    scaler = GradScaler(enabled=bool(USE_AMP and device.type == "cuda"))

    start_epoch, global_step, best_val_loss = load_resume_checkpoint(
        checkpoint_path=RESUME_CHECKPOINT,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=device,
    )

    print(f"[OK] Total training steps: {total_training_steps}")
    print(f"[OK] Warmup steps: {warmup_steps}")

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    bad_epochs = 0

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss, global_step = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            global_step=global_step,
        )

        val_loss = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            device=device,
            epoch=epoch,
        )

        current_lr = float(scheduler.get_last_lr()[0])

        row = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "lr": current_lr,
        }
        append_history(row, HISTORY_PATH)

        print(
            f"[EPOCH {epoch:03d}] "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"lr={current_lr:.2e}"
        )

        # Save latest every epoch
        save_checkpoint(
            path=CHECKPOINT_DIR / "latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            train_loss=train_loss,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
            feature_dim=feature_dim,
            tokenizer_name=TOKENIZER_NAME,
            config=config,
        )

        improved = val_loss < best_val_loss

        if improved:
            best_val_loss = float(val_loss)
            bad_epochs = 0

            save_checkpoint(
                path=CHECKPOINT_DIR / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                train_loss=train_loss,
                val_loss=val_loss,
                best_val_loss=best_val_loss,
                feature_dim=feature_dim,
                tokenizer_name=TOKENIZER_NAME,
                config=config,
            )

            print(f"[OK] Saved best checkpoint: {CHECKPOINT_DIR / 'best.pt'}")
        else:
            bad_epochs += 1
            print(f"[INFO] No val improvement. bad_epochs={bad_epochs}")

        if SAVE_EVERY_EPOCH:
            save_checkpoint(
                path=CHECKPOINT_DIR / f"epoch_{epoch:03d}.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                train_loss=train_loss,
                val_loss=val_loss,
                best_val_loss=best_val_loss,
                feature_dim=feature_dim,
                tokenizer_name=TOKENIZER_NAME,
                config=config,
            )

        if PRINT_SAMPLES_EVERY_EPOCH:
            print_sample_predictions(
                model=model,
                val_loader=val_loader,
                tokenizer=tokenizer,
                device=device,
                num_samples=NUM_PRINT_SAMPLES,
                max_new_tokens=SAMPLE_MAX_NEW_TOKENS,
            )

        if (
            EARLY_STOP_PATIENCE is not None
            and bad_epochs >= int(EARLY_STOP_PATIENCE)
        ):
            print(f"[STOP] Early stopping: bad_epochs={bad_epochs}")
            break

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("[DONE] Training finished.")
    print(f"[DONE] Best val loss: {best_val_loss:.4f}")
    print(f"[DONE] Best checkpoint: {CHECKPOINT_DIR / 'best.pt'}")
    print(f"[DONE] Latest checkpoint: {CHECKPOINT_DIR / 'latest.pt'}")
    print(f"[DONE] History: {HISTORY_PATH}")
    # --------------------------------------------------------
    # Generate eval JSONL from best checkpoint
    # --------------------------------------------------------
    best_checkpoint_path = CHECKPOINT_DIR / "best.pt"

    if best_checkpoint_path.exists():
        print(f"[INFO] Loading best checkpoint for eval output: {best_checkpoint_path}")
        load_mapper_for_eval(
            model=model,
            checkpoint_path=best_checkpoint_path,
            device=device,
        )

        if dm.val_items is None:
            raise RuntimeError("dm.val_items is None. Cannot build image_path_by_id.")

        image_path_by_id = {
            str(item["image_id"]): str(item.get("image_path", f"val2017/{item['file_name']}"))
            for item in dm.val_items
        }

        generate_eval_jsonl(
            model=model,
            val_loader=val_loader,
            tokenizer=tokenizer,
            device=device,
            checkpoint_path=best_checkpoint_path,
            feature_dim=feature_dim,
            image_path_by_id=image_path_by_id,
            output_path=PRED_OUTPUT_PATH,
        )
    else:
        print(f"[WARN] Best checkpoint not found, skip eval JSONL: {best_checkpoint_path}")
    print(f"[DONE] Config: {CONFIG_PATH}")


if __name__ == "__main__":
    main()