"""
coco_qwen3vl_embedding_feature_datamodule.py

Feature-based DataModule for MS COCO 2017 image captioning with
Qwen/Qwen3-VL-Embedding-2B image embeddings.

Purpose
-------
This module is intended as a drop-in replacement for coco_clip_feature_datamodule.py
when adapting ClipCap-style training to a modern multimodal embedding encoder.

It does three things:
    1) Build/load COCO image manifests from captions_train2017.json / captions_val2017.json.
    2) Extract frozen Qwen3-VL-Embedding image embeddings once and cache them to disk.
    3) Return batches with aliases that keep old ClipCap trainers easy to reuse:
        - qwen3vl_features: [B, D]
        - vlm_features:     [B, D]
        - clip_features:    [B, D]  # compatibility alias for old ClipCap code
        - caption_ids: GPT-2 token ids, padded dynamically
        - caption_attention_mask

Expected COCO folder structure:
    /content/coco2017/
    ├── train2017/
    ├── val2017/
    └── annotations/
        ├── captions_train2017.json
        └── captions_val2017.json

Install on Colab:
    pip install -U sentence-transformers transformers qwen-vl-utils accelerate pillow

Typical usage:
    from datamodules.coco_qwen3vl_embedding_feature_datamodule import (
        CocoQwen3VLEmbeddingFeatureDataModule,
    )

    dm = CocoQwen3VLEmbeddingFeatureDataModule(
        coco_root="/content/coco2017",
        processed_dir="/content/coco2017/processed",
        batch_size=32,
        feature_batch_size=2,     # start small for 2B VLM; raise on A100/H100
        num_workers=2,
        caption_mode="all",
        cache_dtype="float16",
        train_sample_size=128,    # debug first; set None for full train
        val_sample_size=32,
    )

    dm.prepare_data()
    dm.setup()

    batch = next(iter(dm.train_dataloader()))
    print(batch["clip_features"].shape)  # [B, 2048] for Qwen3-VL-Embedding-2B
    print(batch["caption_ids"].shape)

Important
---------
Existing ClipCap checkpoints trained with CLIP ViT-B/32 features are NOT compatible
with Qwen3-VL features because the input feature dimension changes from 512 to 2048.
You must initialize/train a new mapper with clip_dim=dm.feature_dim.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise ImportError(
        "This datamodule requires sentence-transformers. Install with: "
        "pip install -U sentence-transformers transformers qwen-vl-utils accelerate"
    ) from exc

try:
    from transformers import GPT2Tokenizer
except ImportError as exc:
    raise ImportError("This datamodule requires transformers. Install with: pip install -U transformers") from exc

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ============================================================
# Generic helpers
# ============================================================


def safe_model_name(model_name: str) -> str:
    """Convert a Hugging Face model name into a cache-file-safe tag."""
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(model_name).strip())


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    items: List[Dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    return items


def save_jsonl(items: List[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_coco_manifest(
    coco_root: str | Path,
    split: str,
    output_path: str | Path,
    check_files: bool = False,
) -> List[Dict[str, Any]]:
    """Convert COCO caption JSON to grouped JSONL manifest. One line = one image."""
    coco_root = Path(coco_root)
    output_path = Path(output_path)

    if split == "train":
        img_dir_name = "train2017"
        ann_name = "captions_train2017.json"
    elif split == "val":
        img_dir_name = "val2017"
        ann_name = "captions_val2017.json"
    else:
        raise ValueError("split must be 'train' or 'val'.")

    ann_path = coco_root / "annotations" / ann_name
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    id_to_image = {image["id"]: image for image in coco["images"]}

    image_to_captions: Dict[int, List[str]] = defaultdict(list)
    image_to_caption_ids: Dict[int, List[int]] = defaultdict(list)

    for ann in coco["annotations"]:
        image_to_captions[ann["image_id"]].append(ann["caption"])
        image_to_caption_ids[ann["image_id"]].append(ann["id"])

    items: List[Dict[str, Any]] = []
    missing_files = 0

    for image_id, image_info in id_to_image.items():
        file_name = image_info["file_name"]
        rel_path = f"{img_dir_name}/{file_name}"
        abs_path = coco_root / rel_path

        if check_files and not abs_path.exists():
            missing_files += 1
            continue

        items.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "image_path": rel_path,
                "height": image_info.get("height"),
                "width": image_info.get("width"),
                "caption_ids": image_to_caption_ids.get(image_id, []),
                "captions": image_to_captions.get(image_id, []),
                "split": split,
            }
        )

    save_jsonl(items, output_path)

    print(f"[OK] Built {split} manifest: {len(items)} images -> {output_path}")
    if check_files and missing_files:
        print(f"[WARN] Missing image files skipped: {missing_files}")

    return items


def build_flat_caption_csv(
    manifest_items: List[Dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Write a flat CSV for quick inspection/debug."""
    import csv

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "file_name",
                "image_path",
                "caption_id",
                "caption",
                "split",
            ],
        )
        writer.writeheader()

        for item in manifest_items:
            caption_ids = item.get("caption_ids", [])
            captions = item.get("captions", [])
            for caption_id, caption in zip(caption_ids, captions):
                writer.writerow(
                    {
                        "image_id": item["image_id"],
                        "file_name": item["file_name"],
                        "image_path": item["image_path"],
                        "caption_id": caption_id,
                        "caption": caption,
                        "split": item["split"],
                    }
                )

    print(f"[OK] Wrote flat caption CSV -> {output_path}")


def load_image_pil(image_path: str | Path) -> Image.Image:
    """Only used for optional format='pil'."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        return img.convert("RGB")


def cast_cache_dtype(features: torch.Tensor, cache_dtype: str) -> torch.Tensor:
    cache_dtype = str(cache_dtype).lower().strip()

    if cache_dtype in {"float16", "fp16", "half"}:
        return features.half()
    if cache_dtype in {"bfloat16", "bf16"}:
        return features.bfloat16()
    if cache_dtype in {"float32", "fp32", "float"}:
        return features.float()

    raise ValueError("cache_dtype must be one of: 'float32', 'float16', 'bfloat16'.")


# ============================================================
# GPT-2 tokenizer for ClipCap-style decoder
# ============================================================


def build_gpt2_tokenizer(tokenizer_name: str = "gpt2") -> GPT2Tokenizer:
    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name)
    # GPT-2 has no pad token by default. Using EOS as PAD is the common practical fix.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# ============================================================
# Qwen3-VL-Embedding feature extraction
# ============================================================


class CocoImageQwen3VLExtractionDataset(Dataset):
    """Returns image paths for one-time frozen Qwen3-VL embedding extraction."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        coco_root: str | Path,
        image_input_format: str = "dict_path",
    ):
        self.items = items
        self.coco_root = Path(coco_root)
        self.image_input_format = str(image_input_format).lower().strip()

        allowed = {"dict_path", "dict_file_uri", "path", "file_uri", "pil"}
        if self.image_input_format not in allowed:
            raise ValueError(f"image_input_format must be one of: {sorted(allowed)}")

    def __len__(self) -> int:
        return len(self.items)

    def _image_path(self, item: Dict[str, Any]) -> Path:
        image_path = self.coco_root / item["image_path"]
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        return image_path

    def _to_model_input(self, image_path: Path) -> Any:
        resolved = str(image_path.resolve())

        if self.image_input_format == "dict_path":
            return {"image": resolved}
        if self.image_input_format == "dict_file_uri":
            return {"image": "file://" + resolved}
        if self.image_input_format == "path":
            return resolved
        if self.image_input_format == "file_uri":
            return "file://" + resolved
        if self.image_input_format == "pil":
            return {"image": load_image_pil(image_path)}

        raise RuntimeError(f"Unsupported image_input_format={self.image_input_format}")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        image_path = self._image_path(item)

        return {
            "model_input": self._to_model_input(image_path),
            "image_id": item["image_id"],
            "file_name": item["file_name"],
        }


def qwen3vl_extraction_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "model_inputs": [x["model_input"] for x in batch],
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
    }


def _build_sentence_transformer(
    model_name: str,
    device: str | torch.device | None,
    model_kwargs: Optional[Dict[str, Any]],
) -> SentenceTransformer:
    """
    Build SentenceTransformer robustly across sentence-transformers versions.

    Newer versions support model_kwargs. Older versions may reject some kwargs,
    so we progressively fall back while keeping the model usable.
    """
    kwargs: Dict[str, Any] = {"trust_remote_code": True}

    if model_kwargs is not None:
        kwargs["model_kwargs"] = dict(model_kwargs)

    # If device_map='auto' is used inside model_kwargs, passing device as well can conflict.
    has_device_map = bool(model_kwargs and "device_map" in model_kwargs)
    if device is not None and not has_device_map:
        kwargs["device"] = str(device)

    try:
        return SentenceTransformer(model_name, **kwargs)
    except TypeError:
        kwargs.pop("model_kwargs", None)
        try:
            return SentenceTransformer(model_name, **kwargs)
        except TypeError:
            kwargs.pop("trust_remote_code", None)
            return SentenceTransformer(model_name, **kwargs)


def _encode_with_sentence_transformer(
    model: SentenceTransformer,
    inputs: List[Any],
    normalize_embeddings: bool,
    prompt: Optional[str],
) -> torch.Tensor:
    """Encode a batch and return a CPU float tensor."""
    encode_kwargs: Dict[str, Any] = {
        "batch_size": len(inputs),
        "convert_to_tensor": True,
        "normalize_embeddings": bool(normalize_embeddings),
        "show_progress_bar": False,
    }

    if prompt is not None:
        encode_kwargs["prompt"] = str(prompt)

    try:
        embeddings = model.encode(inputs, **encode_kwargs)
    except TypeError:
        # Older sentence-transformers may not accept prompt.
        encode_kwargs.pop("prompt", None)
        embeddings = model.encode(inputs, **encode_kwargs)

    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected embeddings [B,D], got shape={tuple(embeddings.shape)}")

    return embeddings.detach().cpu().float()


def extract_qwen3vl_embedding_features_for_items(
    items: List[Dict[str, Any]],
    coco_root: str | Path,
    output_path: str | Path,
    model_name: str = "Qwen/Qwen3-VL-Embedding-2B",
    batch_size: int = 2,
    num_workers: int = 0,
    device: str | torch.device | None = None,
    normalize_features: bool = True,
    cache_dtype: str = "float16",
    image_input_format: str = "dict_path",
    prompt: Optional[str] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extract frozen Qwen3-VL-Embedding image features and save one .pt cache file.

    Notes:
        - Qwen3-VL-Embedding-2B normally returns 2048-d vectors.
        - Start with batch_size=1 or 2 on T4/L4, then raise on A100/H100.
        - image_input_format='dict_path' matches the model-card style: {"image": path}.
          If local paths fail in your environment, retry with 'dict_file_uri'.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if model_kwargs is None:
        # Safe default. You can pass {'torch_dtype': 'auto', 'device_map': 'auto'} if your
        # sentence-transformers / transformers stack supports it.
        model_kwargs = {"torch_dtype": "auto"}

    print(f"[INFO] Loading Qwen3-VL embedding model: {model_name}")
    print(f"[INFO] Device: {device}; image_input_format={image_input_format}; cache_dtype={cache_dtype}")

    model = _build_sentence_transformer(
        model_name=model_name,
        device=device,
        model_kwargs=model_kwargs,
    )

    dataset = CocoImageQwen3VLExtractionDataset(
        items=items,
        coco_root=coco_root,
        image_input_format=image_input_format,
    )

    loader_kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
        "collate_fn": qwen3vl_extraction_collate_fn,
    }

    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(dataset, **loader_kwargs)

    features_list: List[torch.Tensor] = []
    image_ids: List[Any] = []
    file_names: List[str] = []

    print(f"[INFO] Extracting Qwen3-VL embeddings for {len(items)} images")

    for step, batch in enumerate(loader, start=1):
        with torch.no_grad():
            features = _encode_with_sentence_transformer(
                model=model,
                inputs=batch["model_inputs"],
                normalize_embeddings=normalize_features,
                prompt=prompt,
            )

        features = cast_cache_dtype(features, cache_dtype)
        features_list.append(features)
        image_ids.extend(batch["image_ids"])
        file_names.extend(batch["file_names"])

        if step == 1 or step % 20 == 0 or step == len(loader):
            done = min(step * int(batch_size), len(items))
            print(f"[INFO] Extracted {done}/{len(items)} images")

    if features_list:
        features = torch.cat(features_list, dim=0)
        feature_dim = int(features.shape[-1])
    else:
        feature_dim = 2048
        features = torch.empty(0, feature_dim)

    obj = {
        "features": features,
        "image_ids": image_ids,
        "file_names": file_names,
        "feature_dim": feature_dim,
        "config": {
            "model_name": model_name,
            "normalize_features": bool(normalize_features),
            "cache_dtype": str(cache_dtype),
            "num_items": len(items),
            "image_input_format": str(image_input_format),
            "prompt": prompt,
            "model_kwargs": model_kwargs,
        },
    }

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(output_path)

    print(f"[OK] Saved Qwen3-VL features: {tuple(features.shape)} -> {output_path}")
    return obj


# ============================================================
# Caption feature dataset and dataloader
# ============================================================


class CocoQwen3VLEmbeddingCaptionFeatureDataset(Dataset):
    """
    COCO captioning dataset backed by precomputed Qwen3-VL image embeddings.

    caption_mode:
        - "all": training dataset is flattened into all image-caption pairs.
        - "random": one item per image; a random caption is sampled each epoch.
        - "first": one item per image; always use the first caption.

    For validation, use training=False and caption_mode="first"; all_captions are
    still returned for metric computation.
    """

    def __init__(
        self,
        items: List[Dict[str, Any]],
        features: torch.Tensor,
        tokenizer: GPT2Tokenizer,
        max_caption_len: int = 40,
        training: bool = True,
        caption_mode: str = "all",
        add_eos_token: bool = True,
    ):
        if len(items) != int(features.shape[0]):
            raise ValueError(
                f"items length ({len(items)}) must match features length ({features.shape[0]})."
            )

        caption_mode = str(caption_mode).lower().strip()
        if caption_mode not in {"all", "random", "first"}:
            raise ValueError("caption_mode must be one of: 'all', 'random', 'first'.")

        self.items = items
        self.features = features.float()
        self.tokenizer = tokenizer
        self.max_caption_len = int(max_caption_len)
        self.training = bool(training)
        self.caption_mode = caption_mode
        self.add_eos_token = bool(add_eos_token)

        self.examples: Optional[List[Tuple[int, int]]] = None
        if self.training and self.caption_mode == "all":
            examples: List[Tuple[int, int]] = []
            for image_idx, item in enumerate(self.items):
                captions = item.get("captions", [])
                if captions:
                    for caption_idx in range(len(captions)):
                        examples.append((image_idx, caption_idx))
                else:
                    examples.append((image_idx, 0))
            self.examples = examples

    def __len__(self) -> int:
        if self.examples is not None:
            return len(self.examples)
        return len(self.items)

    def _select_caption(self, idx: int) -> Tuple[int, str]:
        if self.examples is not None:
            image_idx, caption_idx = self.examples[idx]
            captions = self.items[image_idx].get("captions", [])
            caption = captions[caption_idx] if captions else ""
            return image_idx, caption

        image_idx = idx
        captions = self.items[image_idx].get("captions", [])

        if not captions:
            caption = ""
        elif self.training and self.caption_mode == "random":
            caption = random.choice(captions)
        else:
            caption = captions[0]

        return image_idx, caption

    def _encode_caption(self, caption: str) -> torch.Tensor:
        usable_len = self.max_caption_len - 1 if self.add_eos_token else self.max_caption_len
        usable_len = max(1, int(usable_len))

        token_ids = self.tokenizer(
            caption,
            add_special_tokens=False,
            truncation=True,
            max_length=usable_len,
        )["input_ids"]

        if self.add_eos_token:
            token_ids = list(token_ids) + [int(self.tokenizer.eos_token_id)]

        if not token_ids:
            token_ids = [int(self.tokenizer.eos_token_id)]

        return torch.tensor(token_ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image_idx, caption = self._select_caption(idx)
        item = self.items[image_idx]
        feature = self.features[image_idx]
        caption_ids = self._encode_caption(caption)

        return {
            "qwen3vl_features": feature,
            "vlm_features": feature,
            "clip_features": feature,  # compatibility alias for old ClipCap trainer
            "caption_ids": caption_ids,
            "caption_text": caption,
            "all_captions": item.get("captions", []),
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "image_path": item.get("image_path", ""),
        }


def coco_qwen3vl_embedding_feature_collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int,
) -> Dict[str, Any]:
    qwen3vl_features = torch.stack([x["qwen3vl_features"] for x in batch], dim=0)

    caption_lengths = torch.tensor(
        [len(x["caption_ids"]) for x in batch],
        dtype=torch.long,
    )

    max_len = int(caption_lengths.max().item())
    caption_ids = torch.full(
        (len(batch), max_len),
        fill_value=int(pad_token_id),
        dtype=torch.long,
    )
    caption_attention_mask = torch.zeros(
        (len(batch), max_len),
        dtype=torch.long,
    )

    for i, x in enumerate(batch):
        ids = x["caption_ids"]
        caption_ids[i, : len(ids)] = ids
        caption_attention_mask[i, : len(ids)] = 1

    return {
        "qwen3vl_features": qwen3vl_features,
        "vlm_features": qwen3vl_features,
        "clip_features": qwen3vl_features,  # compatibility alias
        "caption_ids": caption_ids,
        "caption_attention_mask": caption_attention_mask,
        "caption_lengths": caption_lengths,
        "caption_texts": [x["caption_text"] for x in batch],
        "all_captions": [x["all_captions"] for x in batch],
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
        "image_paths": [x.get("image_path", "") for x in batch],
    }


class CocoQwen3VLEmbeddingFeatureDataModule:
    """Lightweight DataModule-like class for cached Qwen3-VL-Embedding features."""

    def __init__(
        self,
        coco_root: str | Path = "/content/coco2017",
        processed_dir: str | Path = "/content/coco2017/processed",
        features_dir: str | Path | None = None,
        model_name: str = "Qwen/Qwen3-VL-Embedding-2B",
        tokenizer_name: str = "gpt2",
        max_caption_len: int = 40,
        batch_size: int = 32,
        feature_batch_size: int = 2,
        num_workers: int = 0,
        shuffle_train: bool = True,
        check_image_files: bool = False,
        create_flat_csv: bool = True,
        train_sample_size: Optional[int] = None,
        val_sample_size: Optional[int] = None,
        caption_mode: str = "all",
        add_eos_token: bool = True,
        normalize_features: bool = True,
        cache_dtype: str = "float16",
        pin_memory: bool = True,
        device: str | torch.device | None = None,
        image_input_format: str = "dict_path",
        prompt: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.coco_root = Path(coco_root)
        self.processed_dir = Path(processed_dir)
        self.features_dir = (
            Path(features_dir)
            if features_dir is not None
            else self.processed_dir / "qwen3vl_embedding_features"
        )

        self.model_name = str(model_name)
        self.tokenizer_name = str(tokenizer_name)
        self.max_caption_len = int(max_caption_len)
        self.batch_size = int(batch_size)
        self.feature_batch_size = int(feature_batch_size)
        self.num_workers = int(num_workers)
        self.shuffle_train = bool(shuffle_train)
        self.check_image_files = bool(check_image_files)
        self.create_flat_csv = bool(create_flat_csv)
        self.train_sample_size = train_sample_size
        self.val_sample_size = val_sample_size
        self.caption_mode = str(caption_mode).lower().strip()
        self.add_eos_token = bool(add_eos_token)
        self.normalize_features = bool(normalize_features)
        self.cache_dtype = str(cache_dtype)
        self.pin_memory = bool(pin_memory)
        self.device = device
        self.image_input_format = str(image_input_format).lower().strip()
        self.prompt = prompt
        self.model_kwargs = model_kwargs

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.val_manifest_path = self.processed_dir / "val_images.jsonl"
        self.train_flat_csv_path = self.processed_dir / "train_captions_flat.csv"
        self.val_flat_csv_path = self.processed_dir / "val_captions_flat.csv"

        self.tokenizer: Optional[GPT2Tokenizer] = None
        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None
        self.train_features: Optional[torch.Tensor] = None
        self.val_features: Optional[torch.Tensor] = None
        self.feature_dim: Optional[int] = None
        self.train_dataset: Optional[CocoQwen3VLEmbeddingCaptionFeatureDataset] = None
        self.val_dataset: Optional[CocoQwen3VLEmbeddingCaptionFeatureDataset] = None

    def prepare_data(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        if not self.train_manifest_path.exists():
            train_items = build_coco_manifest(
                coco_root=self.coco_root,
                split="train",
                output_path=self.train_manifest_path,
                check_files=self.check_image_files,
            )
        else:
            train_items = load_jsonl(self.train_manifest_path)
            print(f"[OK] Found train manifest: {self.train_manifest_path}")

        if not self.val_manifest_path.exists():
            val_items = build_coco_manifest(
                coco_root=self.coco_root,
                split="val",
                output_path=self.val_manifest_path,
                check_files=self.check_image_files,
            )
        else:
            val_items = load_jsonl(self.val_manifest_path)
            print(f"[OK] Found val manifest: {self.val_manifest_path}")

        if self.create_flat_csv:
            if not self.train_flat_csv_path.exists():
                build_flat_caption_csv(train_items, self.train_flat_csv_path)
            if not self.val_flat_csv_path.exists():
                build_flat_caption_csv(val_items, self.val_flat_csv_path)

        # Download tokenizer config early. The embedding model itself is loaded in setup()
        # only when feature extraction is needed.
        _ = build_gpt2_tokenizer(self.tokenizer_name)
        print(f"[OK] Tokenizer ready: {self.tokenizer_name}")
        print(f"[OK] Qwen3-VL embedding model configured: {self.model_name}")

    def _cache_path(self, split: str, num_items: int) -> Path:
        model_tag = safe_model_name(self.model_name)
        norm_tag = "norm" if self.normalize_features else "raw"
        prompt_tag = "prompt" if self.prompt else "defaultprompt"
        fmt_tag = safe_model_name(self.image_input_format)
        filename = (
            f"{split}_{model_tag}_{fmt_tag}_{prompt_tag}_"
            f"{norm_tag}_{self.cache_dtype}_n{num_items}.pt"
        )
        return self.features_dir / filename

    def _load_or_extract_features(self, split: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        feature_path = self._cache_path(split=split, num_items=len(items))

        if feature_path.exists():
            print(f"[OK] Loading cached {split} Qwen3-VL features: {feature_path}")
            obj = torch.load(feature_path, map_location="cpu")
        else:
            obj = extract_qwen3vl_embedding_features_for_items(
                items=items,
                coco_root=self.coco_root,
                output_path=feature_path,
                model_name=self.model_name,
                batch_size=self.feature_batch_size,
                num_workers=self.num_workers,
                device=self.device,
                normalize_features=self.normalize_features,
                cache_dtype=self.cache_dtype,
                image_input_format=self.image_input_format,
                prompt=self.prompt,
                model_kwargs=self.model_kwargs,
            )

        expected_ids = [item["image_id"] for item in items]
        cached_ids = obj.get("image_ids", [])
        if list(cached_ids) != list(expected_ids):
            raise RuntimeError(
                f"Cached {split} Qwen3-VL features do not match current items. "
                f"Delete the cache file and run setup() again: {feature_path}"
            )

        return obj

    def setup(self) -> None:
        self.train_items = load_jsonl(self.train_manifest_path)
        self.val_items = load_jsonl(self.val_manifest_path)

        if self.train_sample_size is not None:
            self.train_items = self.train_items[: int(self.train_sample_size)]
        if self.val_sample_size is not None:
            self.val_items = self.val_items[: int(self.val_sample_size)]

        self.tokenizer = build_gpt2_tokenizer(self.tokenizer_name)

        train_obj = self._load_or_extract_features("train", self.train_items)
        val_obj = self._load_or_extract_features("val", self.val_items)

        self.train_features = train_obj["features"].float()
        self.val_features = val_obj["features"].float()
        self.feature_dim = int(train_obj["feature_dim"])

        if int(val_obj["feature_dim"]) != self.feature_dim:
            raise RuntimeError("Train and val Qwen3-VL feature dimensions do not match.")

        self.train_dataset = CocoQwen3VLEmbeddingCaptionFeatureDataset(
            items=self.train_items,
            features=self.train_features,
            tokenizer=self.tokenizer,
            max_caption_len=self.max_caption_len,
            training=True,
            caption_mode=self.caption_mode,
            add_eos_token=self.add_eos_token,
        )

        self.val_dataset = CocoQwen3VLEmbeddingCaptionFeatureDataset(
            items=self.val_items,
            features=self.val_features,
            tokenizer=self.tokenizer,
            max_caption_len=self.max_caption_len,
            training=False,
            caption_mode="first",
            add_eos_token=self.add_eos_token,
        )

        print(f"[OK] Train images: {len(self.train_items)}")
        print(f"[OK] Train samples: {len(self.train_dataset)}")
        print(f"[OK] Val images/samples: {len(self.val_dataset)}")
        print(f"[OK] Qwen3-VL feature dim: {self.feature_dim}")
        print(f"[OK] Tokenizer vocab size: {len(self.tokenizer)}")
        print(f"[OK] Caption mode: train={self.caption_mode}, val=first")
        print("[OK] Batch aliases: qwen3vl_features == vlm_features == clip_features")

    def _loader_kwargs(self, train: bool) -> Dict[str, Any]:
        if self.tokenizer is None:
            raise RuntimeError("Call setup() before creating dataloaders.")

        kwargs: Dict[str, Any] = {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle_train if train else False,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": lambda batch: coco_qwen3vl_embedding_feature_collate_fn(
                batch,
                pad_token_id=int(self.tokenizer.pad_token_id),
            ),
        }

        if self.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2

        return kwargs

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Call setup() before train_dataloader().")
        return DataLoader(self.train_dataset, **self._loader_kwargs(train=True))

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Call setup() before val_dataloader().")
        return DataLoader(self.val_dataset, **self._loader_kwargs(train=False))


__all__ = [
    "safe_model_name",
    "load_jsonl",
    "save_jsonl",
    "build_coco_manifest",
    "build_flat_caption_csv",
    "load_image_pil",
    "cast_cache_dtype",
    "build_gpt2_tokenizer",
    "CocoImageQwen3VLExtractionDataset",
    "qwen3vl_extraction_collate_fn",
    "extract_qwen3vl_embedding_features_for_items",
    "CocoQwen3VLEmbeddingCaptionFeatureDataset",
    "coco_qwen3vl_embedding_feature_collate_fn",
    "CocoQwen3VLEmbeddingFeatureDataModule",
]
