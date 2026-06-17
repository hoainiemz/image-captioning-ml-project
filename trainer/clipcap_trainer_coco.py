# clipcap_trainer.py

from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from datamodule.coco_clip_feature_datamodule import CocoClipFeatureDataModule
from models.clipcap_model import build_clipcap_transformer_frozen_gpt2


# ============================================================
# Config
# ============================================================

COCO_ROOT = "/content/coco2017"
PROCESSED_DIR = "/content/coco2017/processed"
OUTPUT_DIR = "/content/coco2017/runs/clipcap_transformer"

# Nếu muốn train tiếp từ checkpoint thì set đường dẫn .pt.
# Nếu không muốn load thì set = None.
INIT_CHECKPOINT = None
# INIT_CHECKPOINT = "/content/coco2017/runs/clipcap_transformer/best.pt"

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
TOKENIZER_NAME = "gpt2"
GPT2_NAME = "gpt2"

BATCH_SIZE = 40
FEATURE_BATCH_SIZE = 128
NUM_WORKERS = 2
EPOCHS = 40

MAX_CAPTION_LEN = 40
CAPTION_MODE = "all"  # "all" gần với paired image-caption training của ClipCap

LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 5000

MAX_GRAD_NORM = 1.0
USE_AMP = True

# Debug nhanh thì set số nhỏ, train thật thì để None.
TRAIN_SAMPLE_SIZE = None
VAL_SAMPLE_SIZE = None
# TRAIN_SAMPLE_SIZE = 1000
# VAL_SAMPLE_SIZE = 200

SAVE_EVERY_EPOCH = False
PRINT_SAMPLE_EVERY_EPOCH = True
MAX_NEW_TOKENS = 30


# ============================================================
# Setup
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

print(f"Device: {device}")


dm = CocoClipFeatureDataModule(
    coco_root=COCO_ROOT,
    processed_dir=PROCESSED_DIR,
    clip_model_name=CLIP_MODEL_NAME,
    tokenizer_name=TOKENIZER_NAME,
    batch_size=BATCH_SIZE,
    feature_batch_size=FEATURE_BATCH_SIZE,
    num_workers=NUM_WORKERS,
    max_caption_len=MAX_CAPTION_LEN,
    caption_mode=CAPTION_MODE,
    train_sample_size=TRAIN_SAMPLE_SIZE,
    val_sample_size=VAL_SAMPLE_SIZE,
)

dm.prepare_data()
dm.setup()

train_loader = dm.train_dataloader()
val_loader = dm.val_dataloader()

pad_token_id = dm.tokenizer.pad_token_id
eos_token_id = dm.tokenizer.eos_token_id


model = build_clipcap_transformer_frozen_gpt2(
    clip_dim=dm.feature_dim,
    gpt2_name=GPT2_NAME,
    pad_token_id=pad_token_id,
).to(device)

model.print_trainable_parameters()


optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

total_training_steps = EPOCHS * len(train_loader)
warmup_steps = min(WARMUP_STEPS, max(total_training_steps - 1, 0))

scheduler = get_linear_schedule_with_warmup(
    optimizer=optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=max(total_training_steps, 1),
)

scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and device.type == "cuda")

start_epoch = 1
best_val_loss = float("inf")


# ============================================================
# Optional resume
# ============================================================

if INIT_CHECKPOINT is not None and Path(INIT_CHECKPOINT).exists():
    checkpoint = torch.load(INIT_CHECKPOINT, map_location=device)

    if "mapper_state_dict" in checkpoint:
        model.mapper.load_state_dict(checkpoint["mapper_state_dict"])
        print("Loaded mapper_state_dict.")
    elif "model_state_dict" in checkpoint:
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=False,
        )
        print(f"Loaded model_state_dict.")
        print(f"Missing keys: {len(missing_keys)}")
        print(f"Unexpected keys: {len(unexpected_keys)}")
    else:
        raise KeyError("Checkpoint must contain mapper_state_dict or model_state_dict.")

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    if "epoch" in checkpoint:
        start_epoch = int(checkpoint["epoch"]) + 1

    if "best_val_loss" in checkpoint:
        best_val_loss = float(checkpoint["best_val_loss"])
    elif "val_loss" in checkpoint:
        best_val_loss = float(checkpoint["val_loss"])

    print(f"Loaded checkpoint: {INIT_CHECKPOINT}")
    print(f"Start epoch: {start_epoch}")
    print(f"Best val loss: {best_val_loss:.4f}")

else:
    print("No checkpoint loaded. Training ClipCap mapper from scratch.")


# ============================================================
# Helpers
# ============================================================

def save_checkpoint(path, epoch, train_loss, val_loss, best_val_loss):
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
        "clip_dim": dm.feature_dim,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
        "prefix_length": model.prefix_length,
        "prefix_length_clip": model.prefix_length_clip,
        "mapping_type": model.mapping_type,
        "freeze_gpt2": model.freeze_gpt2,
        "max_caption_len": MAX_CAPTION_LEN,
        "caption_mode": CAPTION_MODE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": WARMUP_STEPS,
    }

    torch.save(checkpoint_obj, path)


@torch.no_grad()
def print_sample_generation(num_samples=3):
    model.eval()

    batch = next(iter(val_loader))
    clip_features = batch["clip_features"][:num_samples].to(device, non_blocking=True)

    generated_ids = model.generate_greedy(
        clip_features=clip_features,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=eos_token_id,
    )

    print("\nSample generations:")
    for i in range(generated_ids.size(0)):
        pred = dm.tokenizer.decode(
            generated_ids[i].detach().cpu().tolist(),
            skip_special_tokens=True,
        ).strip()

        ref = batch["caption_texts"][i]

        print(f"[{i}] pred: {pred}")
        print(f"    ref : {ref}")


# ============================================================
# Training loop
# ============================================================

for epoch in range(start_epoch, EPOCHS + 1):
    model.train()
    train_loss = 0.0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch} train"):
        clip_features = batch["clip_features"].to(device, non_blocking=True)
        caption_ids = batch["caption_ids"].to(device, non_blocking=True)
        caption_attention_mask = batch["caption_attention_mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP and device.type == "cuda"):
            out = model(
                clip_features=clip_features,
                caption_ids=caption_ids,
                caption_attention_mask=caption_attention_mask,
            )
            loss = out.loss

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            MAX_GRAD_NORM,
        )

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch} val"):
            clip_features = batch["clip_features"].to(device, non_blocking=True)
            caption_ids = batch["caption_ids"].to(device, non_blocking=True)
            caption_attention_mask = batch["caption_attention_mask"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=USE_AMP and device.type == "cuda"):
                out = model(
                    clip_features=clip_features,
                    caption_ids=caption_ids,
                    caption_attention_mask=caption_attention_mask,
                )
                loss = out.loss

            val_loss += loss.item()

    val_loss /= len(val_loader)

    current_lr = scheduler.get_last_lr()[0]

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"train_loss={train_loss:.4f} | "
        f"val_loss={val_loss:.4f} | "
        f"lr={current_lr:.2e}"
    )

    save_checkpoint(
        output_dir / "latest.pt",
        epoch=epoch,
        train_loss=train_loss,
        val_loss=val_loss,
        best_val_loss=best_val_loss,
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        save_checkpoint(
            output_dir / "best.pt",
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
        )

        print(f"Saved best model with val_loss={best_val_loss:.4f}")

    if SAVE_EVERY_EPOCH:
        save_checkpoint(
            output_dir / f"epoch_{epoch:03d}.pt",
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
        )

    if PRINT_SAMPLE_EVERY_EPOCH:
        print_sample_generation(num_samples=3)


print(f"Done. Best val_loss={best_val_loss:.4f}")
print(f"Best checkpoint: {output_dir / 'best.pt'}")
print(f"Latest checkpoint: {output_dir / 'latest.pt'}")