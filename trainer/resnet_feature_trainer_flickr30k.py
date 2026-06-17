from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm


# ============================================================
# 0. Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from datamodules.flickr30k_resnet_feature_datamodule import (
    Flickr30kResNetFeatureDataModule,
    Vocabulary,
)

from models.resnet_lstm_caption_model import (
    FeatureLSTMCaptioner,
    caption_cross_entropy_loss,
    count_total_parameters,
    count_trainable_parameters,
)


# ============================================================
# 1. Config
# ============================================================

# Dataset
FLICKR30K_ROOT = Path("/content/flickr30k")
FLICKR30K_PROCESSED_DIR = Path("/content/flickr30k/processed")

# Checkpoint COCO cũ
INIT_CHECKPOINT_PATH = None

# Nếu load checkpoint COCO thì phải dùng COCO vocab.
# Ưu tiên vocab trong project; fallback sang /content/coco2017 nếu bạn để dataset ở đó.
PROJECT_COCO_VOCAB = PROJECT_ROOT / "datasets" / "coco2017" / "processed" / "vocab.json"
CONTENT_COCO_VOCAB = Path("/content/coco2017/processed/vocab.json")

if PROJECT_COCO_VOCAB.exists():
    COCO_VOCAB_PATH = PROJECT_COCO_VOCAB
elif CONTENT_COCO_VOCAB.exists():
    COCO_VOCAB_PATH = CONTENT_COCO_VOCAB
else:
    COCO_VOCAB_PATH = None

# True: COCO checkpoint -> fine-tune Flickr30k.
# False: train from scratch bằng Flickr30k vocab.
INIT_FROM_COCO_CHECKPOINT = False

# Output
OUTPUT_DIR = PROJECT_ROOT / "runs" / "flickr30k_featured_resnet_lstm"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

PRED_OUTPUT_DIR = PROJECT_ROOT / "runs" / "eval_outputs" / "flickr30k_test"
PRED_OUTPUT_PATH = PRED_OUTPUT_DIR / "featured_resnet_lstm_flickr30k_greedy.jsonl"

HISTORY_PATH = OUTPUT_DIR / "history.json"

# Run metadata
MODEL_NAME = "featured_resnet_lstm"
RUN_ID = "featured_resnet_lstm_flickr30k_finetune_test_greedy"

TRAIN_DATASET = "flickr30k"
TEST_DATASET = "flickr30k"
SPLIT = "test"
DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

# Feature extraction / dataloader
BACKBONE_NAME = "resnet50"
BATCH_SIZE = 128
FEATURE_BATCH_SIZE = 128
NUM_WORKERS = 2

# Model
IMAGE_FEATURE_DIM = 2048
EMBED_DIM = 512
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.0

# Training
EPOCHS = 15
LR = 1e-4
WEIGHT_DECAY = 0.0
GRAD_CLIP_NORM = 5.0
EARLY_STOP_PATIENCE = 4

# Caption generation
MAX_NEW_TOKENS = 20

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


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_caption(text: str) -> str:
    text = str(text).strip()
    text = " ".join(text.split())

    # Fix spacing before punctuation from word-level tokenizer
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
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def unwrap_checkpoint(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict", "model", "net"]:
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


def build_model(vocab: Vocabulary, feature_dim: int) -> FeatureLSTMCaptioner:
    model = FeatureLSTMCaptioner(
        vocab_size=vocab.vocab_size,
        pad_id=vocab.pad_id,
        image_feature_dim=feature_dim,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    return model


def load_init_checkpoint_if_needed(
    model: FeatureLSTMCaptioner,
    checkpoint_path: str | Path,
) -> None:
    checkpoint_path = Path(checkpoint_path)

    if not INIT_FROM_COCO_CHECKPOINT:
        print("[INFO] INIT_FROM_COCO_CHECKPOINT=False. Training from scratch.")
        return

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Init checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    state_dict = normalize_state_dict_keys(unwrap_checkpoint(checkpoint))

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print(f"[OK] Loaded init checkpoint: {checkpoint_path}")
    print(f"[INFO] missing keys: {len(missing)}")
    print(f"[INFO] unexpected keys: {len(unexpected)}")

    # Với checkpoint cùng kiến trúc + cùng vocab, hai số này nên rất nhỏ hoặc bằng 0.
    if len(missing) > 0:
        print("[WARN] First missing keys:", missing[:10])
    if len(unexpected) > 0:
        print("[WARN] First unexpected keys:", unexpected[:10])


def save_checkpoint(
    path: str | Path,
    model: FeatureLSTMCaptioner,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    vocab: Vocabulary,
    feature_dim: int,
    history: List[Dict[str, Any]],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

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
            "feature_dim": feature_dim,
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "init_from_coco_checkpoint": INIT_FROM_COCO_CHECKPOINT,
            "init_checkpoint_path": None if INIT_CHECKPOINT_PATH is None else str(INIT_CHECKPOINT_PATH),
            "history": history,
        },
        path,
    )


def load_best_model_for_eval(
    checkpoint_path: str | Path,
    vocab: Vocabulary,
    feature_dim: int,
) -> FeatureLSTMCaptioner:
    model = build_model(vocab=vocab, feature_dim=feature_dim)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    state_dict = unwrap_checkpoint(checkpoint)
    state_dict = normalize_state_dict_keys(state_dict)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model


# ============================================================
# 3. Train / val
# ============================================================

def train_one_epoch(
    model: FeatureLSTMCaptioner,
    loader,
    optimizer: torch.optim.Optimizer,
    pad_id: int,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc=f"Epoch {epoch} train"):
        image_features = batch["image_features"].to(DEVICE, non_blocking=True)
        caption_ids = batch["caption_ids"].to(DEVICE, non_blocking=True)

        logits = model(
            image_features=image_features,
            caption_ids=caption_ids,
        )

        loss = caption_cross_entropy_loss(
            logits=logits,
            caption_ids=caption_ids,
            pad_id=pad_id,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if GRAD_CLIP_NORM is not None and GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)

        optimizer.step()

        total_loss += float(loss.item())

    return total_loss / max(1, len(loader))


@torch.no_grad()
def validate_one_epoch(
    model: FeatureLSTMCaptioner,
    loader,
    pad_id: int,
    epoch: int,
) -> float:
    model.eval()
    total_loss = 0.0

    for batch in tqdm(loader, desc=f"Epoch {epoch} val"):
        image_features = batch["image_features"].to(DEVICE, non_blocking=True)
        caption_ids = batch["caption_ids"].to(DEVICE, non_blocking=True)

        logits = model(
            image_features=image_features,
            caption_ids=caption_ids,
        )

        loss = caption_cross_entropy_loss(
            logits=logits,
            caption_ids=caption_ids,
            pad_id=pad_id,
        )

        total_loss += float(loss.item())

    return total_loss / max(1, len(loader))


# ============================================================
# 4. Prediction JSONL generation
# ============================================================

@torch.no_grad()
def generate_predictions_jsonl(
    model: FeatureLSTMCaptioner,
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

    for batch in tqdm(loader, desc=f"Generate {split} predictions"):
        image_features = batch["image_features"].to(DEVICE, non_blocking=True)

        generated_ids = model.generate_greedy(
            image_features=image_features,
            start_id=vocab.start_id,
            end_id=vocab.end_id,
            max_len=MAX_NEW_TOKENS,
        )

        generated_ids = generated_ids.detach().cpu()

        image_ids = batch["image_ids"]
        file_names = batch["file_names"]
        references = batch["all_captions"]
        image_paths = batch.get("image_paths", [""] * len(image_ids))

        for i in range(len(image_ids)):
            token_ids = generated_ids[i]
            generated_caption = vocab.decode(token_ids)
            generated_caption = clean_caption(generated_caption)

            row = {
                "run_id": RUN_ID,
                "model_name": MODEL_NAME,
                "checkpoint": str(checkpoint_path),
                "init_checkpoint": str(INIT_CHECKPOINT_PATH) if INIT_FROM_COCO_CHECKPOINT else None,
                "train_dataset": TRAIN_DATASET,
                "test_dataset": TEST_DATASET,
                "split": split,
                "decode_method": DECODE_METHOD,
                "beam_width": BEAM_WIDTH,
                "max_new_tokens": MAX_NEW_TOKENS,

                "backbone_name": BACKBONE_NAME,
                "image_feature_dim": IMAGE_FEATURE_DIM,
                "embed_dim": EMBED_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,

                "image_id": to_jsonable_id(image_ids[i]),
                "file_name": str(file_names[i]),
                "image_path": str(image_paths[i]),

                "prediction": generated_caption,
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
    print("Flickr30k Featured ResNet-LSTM experiment")
    print("=" * 100)
    print("DEVICE:", DEVICE)
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("FLICKR30K_ROOT:", FLICKR30K_ROOT)
    print("INIT_FROM_COCO_CHECKPOINT:", INIT_FROM_COCO_CHECKPOINT)
    print("INIT_CHECKPOINT_PATH:", INIT_CHECKPOINT_PATH)

    if INIT_FROM_COCO_CHECKPOINT:
        if COCO_VOCAB_PATH is None:
            raise FileNotFoundError(
                "COCO vocab not found. Because INIT_FROM_COCO_CHECKPOINT=True, "
                "you must provide COCO vocab to match the checkpoint output layer."
            )
        vocab_path = COCO_VOCAB_PATH
        print("Using COCO vocab:", vocab_path)
    else:
        vocab_path = None
        print("Training from scratch on Flickr30k. Using Flickr30k vocab.")

    # ----------------------------
    # Train/val datamodule
    # ----------------------------
    dm = Flickr30kResNetFeatureDataModule(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        backbone_name=BACKBONE_NAME,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        device=DEVICE,
        vocab_path=vocab_path,
        eval_split="val",
    )

    dm.prepare_data()
    dm.setup()

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    vocab = dm.vocab
    assert vocab is not None

    model = build_model(vocab=vocab, feature_dim=dm.feature_dim)

    print("[INFO] Training from scratch. No checkpoint is loaded.")

    print(f"[OK] Total parameters:     {count_total_parameters(model):,}")
    print(f"[OK] Trainable parameters: {count_trainable_parameters(model):,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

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
            "lr": optimizer.param_groups[0]["lr"],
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
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            vocab=vocab,
            feature_dim=dm.feature_dim,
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
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                vocab=vocab,
                feature_dim=dm.feature_dim,
                history=history,
            )

            print(f"[OK] Saved best model: {best_path} | val_loss={best_val_loss:.4f}")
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

    test_dm = Flickr30kResNetFeatureDataModule(
        flickr30k_root=FLICKR30K_ROOT,
        processed_dir=FLICKR30K_PROCESSED_DIR,
        backbone_name=BACKBONE_NAME,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        device=DEVICE,
        vocab_path=vocab_path,
        eval_split="test",
    )

    test_dm.prepare_data()
    test_dm.setup()

    test_vocab = test_dm.vocab
    assert test_vocab is not None

    best_model = load_best_model_for_eval(
        checkpoint_path=best_path,
        vocab=test_vocab,
        feature_dim=test_dm.feature_dim,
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
    print("Prediction JSONL:", PRED_OUTPUT_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()