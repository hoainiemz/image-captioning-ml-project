# coco_resnet_feature_trainer.py

from pathlib import Path

import torch
from tqdm.auto import tqdm

from datamodule.coco_resnet_feature_datamodule import CocoResNetFeatureDataModule
from models.resnet_lstm_caption_model import (
    FeatureLSTMCaptioner,
    caption_cross_entropy_loss,
)


COCO_ROOT = "/content/coco2017"
PROCESSED_DIR = "/content/coco2017/processed"
OUTPUT_DIR = "/content/coco2017/runs/resnet50_lstm"

BATCH_SIZE = 256
NUM_WORKERS = 4
EPOCHS = 50
LR = 3e-4

EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.0


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

dm = CocoResNetFeatureDataModule(
    coco_root=COCO_ROOT,
    processed_dir=PROCESSED_DIR,
    backbone_name="resnet50",
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

dm.prepare_data()
dm.setup()

train_loader = dm.train_dataloader()
val_loader = dm.val_dataloader()

vocab = dm.vocab
pad_id = vocab.pad_id

model = FeatureLSTMCaptioner(
    vocab_size=vocab.vocab_size,
    pad_id=pad_id,
    image_feature_dim=dm.feature_dim,
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_val_loss = float("inf")

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch} train"):
        image_features = batch["image_features"].to(device)
        caption_ids = batch["caption_ids"].to(device)

        logits = model(
            image_features=image_features,
            caption_ids=caption_ids,
        )

        loss = caption_cross_entropy_loss(
            logits=logits,
            caption_ids=caption_ids,
            pad_id=pad_id,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch} val"):
            image_features = batch["image_features"].to(device)
            caption_ids = batch["caption_ids"].to(device)

            logits = model(
                image_features=image_features,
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

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "vocab_size": vocab.vocab_size,
            "pad_id": vocab.pad_id,
            "start_id": vocab.start_id,
            "end_id": vocab.end_id,
            "feature_dim": dm.feature_dim,
        },
        output_dir / "latest.pt",
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "vocab_size": vocab.vocab_size,
                "pad_id": vocab.pad_id,
                "start_id": vocab.start_id,
                "end_id": vocab.end_id,
                "feature_dim": dm.feature_dim,
            },
            output_dir / "best.pt",
        )

        print(f"Saved best model with val_loss={best_val_loss:.4f}")