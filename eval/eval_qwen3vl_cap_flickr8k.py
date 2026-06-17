# eval/eval_qwen3vl_cap_flickr8k.py

from __future__ import annotations

"""
Evaluate a Qwen3-VL-Embedding + ClipCap-style captioner on Flickr8k test.

This script is intended for a checkpoint trained by
trainer/qwen3vl_clipcap_trainer_flickr30k.py, e.g.:

    /kaggle/working/checkpoints/best.pt

It uses precomputed Qwen/Qwen3-VL-Embedding-2B image features from the
Flickr8k processed directory if they already exist. If the cache is missing,
the datamodule will extract and save test features first.

Expected relevant files:
    image-captioning-coco/
    ├── datamodules/
    │   └── flickr8k_qwen3vl_embedding_feature_datamodule.py
    ├── models/
    │   └── clipcap_model.py
    └── eval/
        └── eval_qwen3vl_cap_flickr8k.py

Typical run on Kaggle:
    python eval/eval_qwen3vl_cap_flickr8k.py

Output:
    runs/eval_outputs/flickr8k_test/qwen3vl_cap_flickr30k_ckpt_flickr8k_test_greedy.jsonl
"""

import json
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm.auto import tqdm


# ============================================================
# 0. Make project root importable
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datamodules.flickr8k_qwen3vl_embedding_feature_datamodule import (  # noqa: E402
    Flickr8kQwen3VLEmbeddingFeatureDataModule,
)
from models.clipcap_model import ClipCapModel  # noqa: E402


# ============================================================
# 1. Config
# ============================================================

# ---- Paths ----
# Your trained checkpoint path on Kaggle.
CHECKPOINT_PATH = Path(os.environ.get("QWEN3VL_CAP_CKPT", "/kaggle/working/checkpoints/best.pt"))

# Flickr8k root. If you already uploaded/created processed/ under /kaggle/working/flickr8k,
# this default should work. You can override by env var FLICKR8K_ROOT.
FLICKR8K_ROOT = Path(os.environ.get("FLICKR8K_ROOT", "/kaggle/working/flickr8k"))
PROCESSED_DIR = Path(os.environ.get("FLICKR8K_PROCESSED_DIR", str(FLICKR8K_ROOT / "processed")))

OUTPUT_PATH = Path(
    os.environ.get(
        "QWEN3VL_CAP_FLICKR8K_OUT",
        str(
            PROJECT_ROOT
            / "runs"
            / "eval_outputs"
            / "flickr8k_test"
            / "qwen3vl_cap_flickr30k_ckpt_flickr8k_test_greedy.jsonl"
        ),
    )
)

SUMMARY_PATH = OUTPUT_PATH.with_suffix(".summary.json")

# ---- Model / data ----
DEFAULT_QWEN_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_TOKENIZER_NAME = "gpt2"
DEFAULT_GPT2_NAME = "gpt2"

BATCH_SIZE = 32
FEATURE_BATCH_SIZE = 2  # only used if test Qwen feature cache is missing
NUM_WORKERS = 0 if platform.system().lower() == "windows" else 0
PIN_MEMORY = True

# Test-only eval: no need to extract/train split.
TRAIN_SAMPLE_SIZE = 0
TEST_SAMPLE_SIZE: Optional[int] = None  # set to 32 for debug, None for full Flickr8k test
EVAL_SPLIT = "test"

MAX_CAPTION_LEN = 40
MAX_NEW_TOKENS = 30

CACHE_DTYPE = "float16"
QWEN_IMAGE_INPUT_FORMAT = "dict_path"  # if local path fails, try "dict_file_uri"
QWEN_MODEL_KWARGS = {"torch_dtype": "auto"}

# Match the training setting. If checkpoint has normalize_qwen_features, script will use it.
DEFAULT_NORMALIZE_QWEN_FEATURES = True
ADD_EOS_TOKEN = True

# ---- Output metadata ----
MODEL_NAME = "qwen3vl_cap"
RUN_ID = "qwen3vl_cap_flickr30k_ckpt_flickr8k_test_greedy"
TRAIN_DATASET = "flickr30k"
TEST_DATASET = "flickr8k"
SPLIT = "test"
DECODE_METHOD = "greedy"
BEAM_WIDTH: Optional[int] = None

USE_AMP = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. Helpers
# ============================================================

def clean_caption(text: str) -> str:
    text = str(text).replace("\n", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace(" .", ".").replace(" ,", ",")
    text = text.replace(" !", "!").replace(" ?", "?")
    text = text.replace(" ;", ";").replace(" :", ":")
    return text.strip()


def write_jsonl_row(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_jsonable_id(x: Any) -> Any:
    if torch.is_tensor(x):
        if x.ndim == 0:
            x = x.detach().cpu().item()
        else:
            x = x.detach().cpu().tolist()
    try:
        return int(x)
    except Exception:
        return x


def load_checkpoint(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(checkpoint)}")
    return checkpoint


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if all(str(k).startswith("module.") for k in state_dict.keys()):
        return {str(k)[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def get_checkpoint_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    for key in ["model_state_dict", "state_dict", "model", "net"]:
        value = checkpoint.get(key)
        if isinstance(value, dict) and any(torch.is_tensor(v) for v in value.values()):
            return strip_module_prefix(value)

    tensor_items = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
    if tensor_items:
        return strip_module_prefix(tensor_items)

    raise KeyError(
        "Checkpoint does not contain a model state_dict. "
        f"Available keys: {list(checkpoint.keys())[:50]}"
    )


def build_model_from_checkpoint(
    checkpoint: Dict[str, Any],
    feature_dim: int,
    pad_token_id: int,
) -> ClipCapModel:
    ckpt_feature_dim = int(checkpoint.get("clip_dim", checkpoint.get("feature_dim", feature_dim)))
    if int(ckpt_feature_dim) != int(feature_dim):
        raise RuntimeError(
            f"Feature dim mismatch: checkpoint expects {ckpt_feature_dim}, "
            f"but Flickr8k datamodule produced {feature_dim}. "
            "Check that the same Qwen feature model / normalization / cache is used."
        )

    gpt2_name = str(checkpoint.get("gpt2_name", DEFAULT_GPT2_NAME))
    prefix_length = int(checkpoint.get("prefix_length", 40))
    prefix_length_clip = int(checkpoint.get("prefix_length_clip", 40))
    mapping_type = str(checkpoint.get("mapping_type", "transformer"))
    freeze_gpt2 = bool(checkpoint.get("freeze_gpt2", True))

    model = ClipCapModel(
        clip_dim=int(ckpt_feature_dim),
        gpt2_name=gpt2_name,
        prefix_length=prefix_length,
        prefix_length_clip=prefix_length_clip,
        mapping_type=mapping_type,
        num_layers=8,
        num_heads=8,
        dropout=0.1,
        freeze_gpt2=freeze_gpt2,
        pad_token_id=int(checkpoint.get("pad_token_id", pad_token_id)),
    )

    if "mapper_state_dict" in checkpoint and "model_state_dict" not in checkpoint:
        model.mapper.load_state_dict(strip_module_prefix(checkpoint["mapper_state_dict"]), strict=True)
        print("[OK] Loaded mapper_state_dict only")
    else:
        state_dict = get_checkpoint_state_dict(checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        # strict=False is used for compatibility across minor GPT-2 buffers/config differences.
        # For a normal checkpoint from the trainer, both lists should be empty.
        if len(missing) == 0 and len(unexpected) == 0:
            print("[OK] Loaded model_state_dict cleanly")
        else:
            print(f"[WARN] Loaded with missing keys: {len(missing)}")
            print(f"[WARN] Loaded with unexpected keys: {len(unexpected)}")
            if missing:
                print("[WARN] First missing keys:", missing[:10])
            if unexpected:
                print("[WARN] First unexpected keys:", unexpected[:10])

    model.to(DEVICE)
    model.eval()
    return model


def print_checkpoint_metadata(checkpoint: Dict[str, Any]) -> None:
    print("[INFO] Checkpoint metadata:")
    keys = [
        "run_id",
        "model_name",
        "epoch",
        "train_loss",
        "val_loss",
        "best_val_loss",
        "clip_dim",
        "feature_dim",
        "qwen_model_name",
        "gpt2_name",
        "tokenizer_name",
        "prefix_length",
        "prefix_length_clip",
        "mapping_type",
        "freeze_gpt2",
        "caption_mode",
        "normalize_qwen_features",
    ]
    for key in keys:
        if key in checkpoint:
            print(f"  {key}: {checkpoint[key]}")


@torch.no_grad()
def evaluate_loss(model: ClipCapModel, loader) -> float:
    model.eval()
    running = 0.0
    count = 0

    for batch in tqdm(loader, desc="Eval CE loss", leave=False):
        clip_features = batch["clip_features"].to(DEVICE, non_blocking=True)
        caption_ids = batch["caption_ids"].to(DEVICE, non_blocking=True)
        caption_attention_mask = batch["caption_attention_mask"].to(DEVICE, non_blocking=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(USE_AMP and DEVICE.type == "cuda"),
        ):
            out = model(
                clip_features=clip_features,
                caption_ids=caption_ids,
                caption_attention_mask=caption_attention_mask,
            )

        running += float(out.loss.detach().cpu().item())
        count += 1

    return running / max(1, count)


@torch.no_grad()
def generate_predictions_jsonl(
    model: ClipCapModel,
    loader,
    tokenizer,
    checkpoint: Dict[str, Any],
    output_path: str | Path,
) -> int:
    model.eval()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
        print(f"[INFO] Removed old output: {output_path}")

    eos_token_id = int(tokenizer.eos_token_id)
    total = 0

    for batch in tqdm(loader, desc="Generating Flickr8k captions"):
        clip_features = batch["clip_features"].to(DEVICE, non_blocking=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(USE_AMP and DEVICE.type == "cuda"),
        ):
            generated_ids = model.generate_greedy(
                clip_features=clip_features,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=eos_token_id,
            )

        generated_ids = generated_ids.detach().cpu()
        image_ids: List[Any] = batch["image_ids"]
        file_names: List[str] = batch["file_names"]
        image_paths: List[str] = batch.get("image_paths", [""] * len(image_ids))
        abs_image_paths: List[str] = batch.get("abs_image_paths", [""] * len(image_ids))
        all_captions: List[List[str]] = batch["all_captions"]

        for i in range(generated_ids.size(0)):
            token_ids = generated_ids[i].tolist()
            if eos_token_id in token_ids:
                token_ids = token_ids[: token_ids.index(eos_token_id)]

            prediction = tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            prediction = clean_caption(prediction)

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
                "qwen_model_name": str(checkpoint.get("qwen_model_name", DEFAULT_QWEN_MODEL_NAME)),
                "tokenizer_name": str(checkpoint.get("tokenizer_name", DEFAULT_TOKENIZER_NAME)),
                "gpt2_name": str(checkpoint.get("gpt2_name", DEFAULT_GPT2_NAME)),
                "clip_dim": int(model.clip_dim),
                "feature_dim": int(model.clip_dim),
                "mapping_type": str(model.mapping_type),
                "prefix_length": int(model.prefix_length),
                "prefix_length_clip": int(model.prefix_length_clip),
                "freeze_gpt2": bool(model.freeze_gpt2),
                "normalize_qwen_features": bool(
                    checkpoint.get("normalize_qwen_features", DEFAULT_NORMALIZE_QWEN_FEATURES)
                ),
                "checkpoint_epoch": checkpoint.get("epoch"),
                "checkpoint_train_loss": checkpoint.get("train_loss"),
                "checkpoint_val_loss": checkpoint.get("val_loss"),
                "checkpoint_best_val_loss": checkpoint.get("best_val_loss"),
                "image_id": to_jsonable_id(image_ids[i]),
                "file_name": str(file_names[i]),
                "image_path": str(image_paths[i]),
                "abs_image_path": str(abs_image_paths[i]),
                "prediction": prediction,
                "generated_caption": prediction,
                "references": all_captions[i],
            }

            write_jsonl_row(output_path, row)
            total += 1

    return total


def save_summary(summary_path: str | Path, obj: Dict[str, Any]) -> None:
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ============================================================
# 3. Main
# ============================================================

def main() -> None:
    print(f"[INFO] Device: {DEVICE}")
    print(f"[INFO] Project root: {PROJECT_ROOT}")
    print(f"[INFO] Checkpoint: {CHECKPOINT_PATH}")
    print(f"[INFO] Flickr8k root: {FLICKR8K_ROOT}")
    print(f"[INFO] Processed dir: {PROCESSED_DIR}")
    print(f"[INFO] Output path: {OUTPUT_PATH}")

    checkpoint = load_checkpoint(CHECKPOINT_PATH)
    print_checkpoint_metadata(checkpoint)

    qwen_model_name = str(checkpoint.get("qwen_model_name", DEFAULT_QWEN_MODEL_NAME))
    tokenizer_name = str(checkpoint.get("tokenizer_name", DEFAULT_TOKENIZER_NAME))
    normalize_qwen_features = bool(
        checkpoint.get("normalize_qwen_features", DEFAULT_NORMALIZE_QWEN_FEATURES)
    )

    dm = Flickr8kQwen3VLEmbeddingFeatureDataModule(
        flickr8k_root=str(FLICKR8K_ROOT),
        processed_dir=str(PROCESSED_DIR),
        model_name=qwen_model_name,
        tokenizer_name=tokenizer_name,
        max_caption_len=MAX_CAPTION_LEN,
        batch_size=BATCH_SIZE,
        feature_batch_size=FEATURE_BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle_train=False,
        check_image_files=False,
        create_flat_csv=True,
        train_sample_size=TRAIN_SAMPLE_SIZE,
        val_sample_size=TEST_SAMPLE_SIZE,
        caption_mode="all",
        add_eos_token=ADD_EOS_TOKEN,
        normalize_features=normalize_qwen_features,
        cache_dtype=CACHE_DTYPE,
        pin_memory=PIN_MEMORY,
        device=str(DEVICE),
        eval_split=EVAL_SPLIT,
        image_input_format=QWEN_IMAGE_INPUT_FORMAT,
        prompt=None,
        model_kwargs=QWEN_MODEL_KWARGS,
    )

    dm.prepare_data()
    dm.setup()

    if dm.tokenizer is None:
        raise RuntimeError("Tokenizer is not loaded. Did dm.setup() finish?")
    if dm.feature_dim is None:
        raise RuntimeError("Feature dim is not available. Did dm.setup() finish?")

    tokenizer = dm.tokenizer
    loader = dm.test_dataloader()

    model = build_model_from_checkpoint(
        checkpoint=checkpoint,
        feature_dim=int(dm.feature_dim),
        pad_token_id=int(tokenizer.pad_token_id),
    )

    print(f"[INFO] Test batches: {len(loader)}")
    print(f"[INFO] Qwen feature dim: {dm.feature_dim}")
    print(f"[INFO] Tokenizer vocab size: {len(tokenizer)}")

    ce_loss = evaluate_loss(model, loader)
    print(f"[OK] Flickr8k test CE loss: {ce_loss:.4f}")

    total = generate_predictions_jsonl(
        model=model,
        loader=loader,
        tokenizer=tokenizer,
        checkpoint=checkpoint,
        output_path=OUTPUT_PATH,
    )

    summary = {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "checkpoint": str(CHECKPOINT_PATH),
        "output_path": str(OUTPUT_PATH),
        "num_predictions": int(total),
        "test_ce_loss": float(ce_loss),
        "train_dataset": TRAIN_DATASET,
        "test_dataset": TEST_DATASET,
        "split": SPLIT,
        "decode_method": DECODE_METHOD,
        "max_new_tokens": MAX_NEW_TOKENS,
        "qwen_model_name": qwen_model_name,
        "normalize_qwen_features": normalize_qwen_features,
        "feature_dim": int(dm.feature_dim),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "checkpoint_best_val_loss": checkpoint.get("best_val_loss"),
    }
    save_summary(SUMMARY_PATH, summary)

    print(f"[OK] Wrote {total} predictions -> {OUTPUT_PATH}")
    print(f"[OK] Wrote summary -> {SUMMARY_PATH}")

    if total > 0:
        with Path(OUTPUT_PATH).open("r", encoding="utf-8") as f:
            first = json.loads(next(f))
        print("\n[DEBUG] First prediction row:")
        print(json.dumps(first, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
