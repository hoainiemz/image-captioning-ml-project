# coco_resnet_trainer.py

from pathlib import Path

import torch
from tqdm.auto import tqdm

from datamodules.coco_resnet_datamodule import CocoCaptionDataModule
from models.resnet_lstm_caption_model import (
    ResNet50LSTMCaptioner,
    caption_cross_entropy_loss,
    count_trainable_parameters,
    count_total_parameters,
)


COCO_ROOT = "/content/coco2017"
PROCESSED_DIR = "/content/coco2017/processed"
OUTPUT_DIR = "/content/coco2017/runs/resnet50_lstm_full"

# Có thể load từ checkpoint decoder đã train trước đó.
# Nếu không muốn load thì set = None.
INIT_CHECKPOINT = "/content/coco2017/runs/resnet50_lstm/best.pt"

BATCH_SIZE = 128
NUM_WORKERS = 4
EPOCHS = 40

# Full finetune nên LR của ResNet nhỏ hơn decoder.
RESNET_LR = 1e-5
DECODER_LR = 3e-4
WEIGHT_DECAY = 3e-4

EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.0

MAX_GRAD_NORM = 5.0
USE_AMP = True


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)


dm = CocoCaptionDataModule(
    coco_root=COCO_ROOT,
    processed_dir=PROCESSED_DIR,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

dm.prepare_data()
dm.setup()

train_loader = dm.train_dataloader()
val_loader = dm.val_dataloader()

vocab = dm.vocab
pad_id = vocab.pad_id


model = ResNet50LSTMCaptioner(
    vocab_size=vocab.vocab_size,
    pad_id=pad_id,
    trainable_resnet=True,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
).to(device)


optimizer = torch.optim.AdamW(
    [
        {
            "params": model.encoder.parameters(),
            "lr": RESNET_LR,
        },
        {
            "params": model.decoder.parameters(),
            "lr": DECODER_LR,
        },
    ],
    weight_decay=WEIGHT_DECAY,
)

scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and device.type == "cuda")

start_epoch = 1
best_val_loss = float("inf")


if INIT_CHECKPOINT is not None and Path(INIT_CHECKPOINT).exists():
    checkpoint = torch.load(INIT_CHECKPOINT, map_location=device)

    missing_keys, unexpected_keys = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=False,
    )

    if "val_loss" in checkpoint:
        best_val_loss = float(checkpoint["val_loss"])

    print(f"Loaded checkpoint: {INIT_CHECKPOINT}")
    print(f"Missing keys: {len(missing_keys)}")
    print(f"Unexpected keys: {len(unexpected_keys)}")

else:
    print("No checkpoint loaded. Training from ImageNet ResNet + random LSTM decoder.")


print(f"Device: {device}")
print(f"Vocab size: {vocab.vocab_size}")
print(f"Total parameters: {count_total_parameters(model):,}")
print(f"Trainable parameters: {count_trainable_parameters(model):,}")


for epoch in range(start_epoch, EPOCHS + 1):
    model.train()
    train_loss = 0.0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch} train"):
        images = batch["images"].to(device, non_blocking=True)
        caption_ids = batch["caption_ids"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP and device.type == "cuda"):
            logits = model(
                images=images,
                caption_ids=caption_ids,
            )

            loss = caption_cross_entropy_loss(
                logits=logits,
                caption_ids=caption_ids,
                pad_id=pad_id,
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch} val"):
            images = batch["images"].to(device, non_blocking=True)
            caption_ids = batch["caption_ids"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=USE_AMP and device.type == "cuda"):
                logits = model(
                    images=images,
                    caption_ids=caption_ids,
                )

                loss = caption_cross_entropy_loss(
                    logits=logits,
                    caption_ids=caption_ids,
                    pad_id=pad_id,
                )

            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"train_loss={train_loss:.4f} | "
        f"val_loss={val_loss:.4f}"
    )

    checkpoint_obj = {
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
        "trainable_resnet": True,
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "resnet_lr": RESNET_LR,
        "decoder_lr": DECODER_LR,
    }

    torch.save(checkpoint_obj, output_dir / "latest.pt")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(checkpoint_obj, output_dir / "best.pt")
        print(f"Saved best model with val_loss={best_val_loss:.4f}")