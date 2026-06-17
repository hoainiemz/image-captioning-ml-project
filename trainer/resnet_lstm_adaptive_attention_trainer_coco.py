# coco_resnet50_adaptive_attention_trainer.py

from pathlib import Path

import torch
from tqdm.auto import tqdm

from datamodules.coco_resnet_datamodule import CocoCaptionDataModule
from models.resnet_lstm_adaptive_attention_model import (
    AdaptiveAttentionCaptioner,
    caption_loss,
)


COCO_ROOT = "/content/coco2017"
PROCESSED_DIR = "/content/coco2017/processed"
OUTPUT_DIR = "/content/coco2017/runs/resnet50_adaptive_attention_full"

# Resume checkpoint của chính method adaptive attention này.
# Nếu muốn train mới hoàn toàn thì set RESUME_CHECKPOINT = None.
RESUME_CHECKPOINT = "/content/coco2017/runs/resnet50_adaptive_attention_full/best.pt"

BATCH_SIZE = 80
NUM_WORKERS = 4
EPOCHS = 50

# Paper-aligned setting từ Knowing When to Look:
# LR language model = 5e-4, LR CNN = 1e-5, LSTM hidden = 512, beam size inference = 3.
RESNET_LR = 1e-5
DECODER_LR = 5e-4
ADAM_BETA1 = 0.8
ADAM_BETA2 = 0.999
WEIGHT_DECAY = 0.0

EMBED_DIM = 512
HIDDEN_DIM = 512
ATTENTION_DIM = 512
DROPOUT = 0.5

# Paper truncate COCO caption > 18 words. Với <start>/<end>, max length thực dụng là 20.
# Nếu muốn so sánh thật sát với baseline cũ dùng max_caption_len mặc định, đổi lại thành 30.
MAX_CAPTION_LEN = 20

MAX_GRAD_NORM = 5.0
USE_AMP = True
EARLY_STOP_PATIENCE = 6


def count_total_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def split_parameter_groups(model: AdaptiveAttentionCaptioner):
    encoder_params = list(model.encoder.parameters())
    decoder_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("encoder.")
    ]
    return encoder_params, decoder_params


def load_checkpoint_if_available(
    checkpoint_path: str | None,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
):
    start_epoch = 1
    best_val_loss = float("inf")

    if checkpoint_path is None:
        print("No checkpoint loaded. Training from ImageNet ResNet + random adaptive decoder.")
        return start_epoch, best_val_loss

    path = Path(checkpoint_path)
    if not path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        print("Training from ImageNet ResNet + random adaptive decoder.")
        return start_epoch, best_val_loss

    checkpoint = torch.load(path, map_location=device)

    # Support cả checkpoint format của trainer này và format từ file full_finetune trước đó.
    model_state = checkpoint.get("model_state_dict", checkpoint.get("model_state"))
    if model_state is None:
        raise KeyError("Checkpoint does not contain model_state_dict or model_state.")

    missing_keys, unexpected_keys = model.load_state_dict(model_state, strict=False)

    optimizer_state = checkpoint.get("optimizer_state_dict", checkpoint.get("optimizer_state"))
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler_state is not None:
        scaler.load_state_dict(scaler_state)

    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_val_loss = float(
        checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))
    )

    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Resume from epoch: {start_epoch}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Missing keys: {len(missing_keys)}")
    print(f"Unexpected keys: {len(unexpected_keys)}")

    return start_epoch, best_val_loss


@torch.no_grad()
def run_validation(model, val_loader, pad_id, device, scaler_enabled):
    model.eval()
    val_loss = 0.0

    for batch in tqdm(val_loader, desc="val"):
        images = batch["images"].to(device, non_blocking=True)
        caption_ids = batch["caption_ids"].to(device, non_blocking=True)

        input_ids = caption_ids[:, :-1]
        target_ids = caption_ids[:, 1:]

        with torch.cuda.amp.autocast(enabled=scaler_enabled):
            logits = model(
                images=images,
                input_ids=input_ids,
            )
            loss = caption_loss(
                logits=logits,
                target_ids=target_ids,
                pad_id=pad_id,
            )

        val_loss += loss.item()

    return val_loss / max(len(val_loader), 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    dm = CocoCaptionDataModule(
        coco_root=COCO_ROOT,
        processed_dir=PROCESSED_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        max_caption_len=MAX_CAPTION_LEN,
        image_size=224,
    )

    dm.prepare_data()
    dm.setup()

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    vocab = dm.vocab
    pad_id = vocab.pad_id

    model = AdaptiveAttentionCaptioner(
        vocab_size=vocab.vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        attention_dim=ATTENTION_DIM,
        dropout=DROPOUT,
        pretrained_encoder=True,
    ).to(device)

    encoder_params, decoder_params = split_parameter_groups(model)

    optimizer = torch.optim.Adam(
        [
            {
                "params": encoder_params,
                "lr": RESNET_LR,
            },
            {
                "params": decoder_params,
                "lr": DECODER_LR,
            },
        ],
        betas=(ADAM_BETA1, ADAM_BETA2),
        weight_decay=WEIGHT_DECAY,
    )

    scaler_enabled = USE_AMP and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    start_epoch, best_val_loss = load_checkpoint_if_available(
        checkpoint_path=RESUME_CHECKPOINT,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
    )

    print(f"Device: {device}")
    print(f"Vocab size: {vocab.vocab_size}")
    print(f"Pad/start/end: {vocab.pad_id}/{vocab.start_id}/{vocab.end_id}")
    print(f"Total parameters: {count_total_parameters(model):,}")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    bad_epochs = 0

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            images = batch["images"].to(device, non_blocking=True)
            caption_ids = batch["caption_ids"].to(device, non_blocking=True)

            # Teacher forcing:
            # input:  <start> a dog ...
            # target: a dog ... <end>
            input_ids = caption_ids[:, :-1]
            target_ids = caption_ids[:, 1:]

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler_enabled):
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
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)

        val_loss = run_validation(
            model=model,
            val_loader=val_loader,
            pad_id=pad_id,
            device=device,
            scaler_enabled=scaler_enabled,
        )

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
            "best_val_loss": min(best_val_loss, val_loss),
            "method": "resnet50_adaptive_attention_visual_sentinel_full_finetune",
            "vocab_size": vocab.vocab_size,
            "pad_id": vocab.pad_id,
            "start_id": vocab.start_id,
            "end_id": vocab.end_id,
            "trainable_resnet": True,
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "attention_dim": ATTENTION_DIM,
            "dropout": DROPOUT,
            "max_caption_len": MAX_CAPTION_LEN,
            "resnet_lr": RESNET_LR,
            "decoder_lr": DECODER_LR,
            "adam_beta1": ADAM_BETA1,
            "adam_beta2": ADAM_BETA2,
            "weight_decay": WEIGHT_DECAY,
        }

        torch.save(checkpoint_obj, output_dir / "latest.pt")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            bad_epochs = 0
            checkpoint_obj["best_val_loss"] = best_val_loss
            torch.save(checkpoint_obj, output_dir / "best.pt")
            print(f"Saved best model with val_loss={best_val_loss:.4f}")
        else:
            bad_epochs += 1
            print(f"No improvement: {bad_epochs}/{EARLY_STOP_PATIENCE}")

            if bad_epochs >= EARLY_STOP_PATIENCE:
                print("Early stopping.")
                break


if __name__ == "__main__":
    main()
