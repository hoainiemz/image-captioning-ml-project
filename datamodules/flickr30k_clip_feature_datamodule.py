from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

from transformers import CLIPModel, CLIPProcessor, GPT2Tokenizer

ImageFile.LOAD_TRUNCATED_IMAGES = True


from datamodules.flickr30k_resnet_feature_datamodule import (
    prepare_flickr30k_processed,
    load_jsonl,
    clean_caption,
)


# ============================================================
# 1. Helpers
# ============================================================

def safe_model_name(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(model_name).strip())


def load_image_pil(image_path: str | Path) -> Image.Image:
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        return img.convert("RGB")


def cast_cache_dtype(features: torch.Tensor, cache_dtype: str) -> torch.Tensor:
    cache_dtype = str(cache_dtype).lower().strip()

    if cache_dtype in {"float16", "fp16", "half"}:
        return features.half()

    if cache_dtype in {"float32", "fp32", "float"}:
        return features.float()

    raise ValueError("cache_dtype must be 'float32' or 'float16'.")


@torch.no_grad()
def get_clip_image_features_robust(
    model: CLIPModel,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    """
    Robust CLIP image feature extraction.

    For openai/clip-vit-base-patch32:
        vision_model pooler_output: [B, 768]
        visual_projection output  : [B, 512]

    ClipCap usually expects the final projected 512-d CLIP embedding.
    """
    if hasattr(model, "vision_model") and hasattr(model, "visual_projection"):
        vision_outputs = model.vision_model(
            pixel_values=pixel_values,
            return_dict=True,
        )
        pooled = vision_outputs.pooler_output
        features = model.visual_projection(pooled)
        return features

    output = model.get_image_features(pixel_values=pixel_values)

    if torch.is_tensor(output):
        return output

    if hasattr(output, "image_embeds") and torch.is_tensor(output.image_embeds):
        return output.image_embeds

    if hasattr(output, "pooler_output") and torch.is_tensor(output.pooler_output):
        if hasattr(model, "visual_projection"):
            return model.visual_projection(output.pooler_output)
        return output.pooler_output

    raise TypeError(f"Unsupported CLIP output type: {type(output)}")


def resolve_image_path(item: Dict[str, Any], flickr30k_root: str | Path) -> Path:
    root = Path(flickr30k_root)

    if item.get("abs_image_path"):
        path = Path(str(item["abs_image_path"]))
        if path.exists():
            return path

    image_path = Path(str(item["image_path"]))

    if image_path.is_absolute():
        return image_path

    return root / image_path


# ============================================================
# 2. CLIP feature extraction dataset
# ============================================================

class Flickr30kImageClipExtractionDataset(Dataset):
    def __init__(
        self,
        items: List[Dict[str, Any]],
        flickr30k_root: str | Path,
        processor: CLIPProcessor,
    ):
        self.items = items
        self.flickr30k_root = Path(flickr30k_root)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]

        image_path = resolve_image_path(
            item=item,
            flickr30k_root=self.flickr30k_root,
        )

        image = load_image_pil(image_path)
        encoded = self.processor(images=image, return_tensors="pt")
        pixel_values = encoded["pixel_values"].squeeze(0)

        return {
            "pixel_values": pixel_values,
            "image_id": item["image_id"],
            "file_name": item["file_name"],
        }


def clip_extraction_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "pixel_values": torch.stack([x["pixel_values"] for x in batch], dim=0),
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
    }


@torch.no_grad()
def extract_clip_features_for_items(
    items: List[Dict[str, Any]],
    flickr30k_root: str | Path,
    output_path: str | Path,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    normalize_features: bool = False,
    cache_dtype: str = "float32",
    batch_size: int = 128,
    num_workers: int = 2,
    device: str | torch.device | None = None,
) -> Dict[str, Any]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    print(f"[INFO] Loading CLIP model: {clip_model_name}")
    processor = CLIPProcessor.from_pretrained(clip_model_name)
    model = CLIPModel.from_pretrained(clip_model_name)
    model.to(device)
    model.eval()

    dataset = Flickr30kImageClipExtractionDataset(
        items=items,
        flickr30k_root=flickr30k_root,
        processor=processor,
    )

    loader_kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
        "collate_fn": clip_extraction_collate_fn,
    }

    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(dataset, **loader_kwargs)

    features_list: List[torch.Tensor] = []
    image_ids: List[Any] = []
    file_names: List[str] = []

    print(f"[INFO] Extracting CLIP features for {len(items)} Flickr30k images on {device}")

    for step, batch in enumerate(loader, start=1):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)

        features = get_clip_image_features_robust(model, pixel_values)
        features = features.float()

        if normalize_features:
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        features = features.detach().cpu()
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
        feature_dim = 512
        features = torch.empty(0, feature_dim)

    features_to_save = cast_cache_dtype(features, cache_dtype)

    obj = {
        "features": features_to_save,
        "image_ids": image_ids,
        "file_names": file_names,
        "feature_dim": feature_dim,
        "config": {
            "clip_model_name": clip_model_name,
            "normalize_features": bool(normalize_features),
            "cache_dtype": str(cache_dtype),
            "num_items": len(items),
        },
    }

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(output_path)

    print(f"[OK] Saved CLIP features: {tuple(features_to_save.shape)} -> {output_path}")

    return obj


# ============================================================
# 3. Caption dataset from cached CLIP features
# ============================================================

class Flickr30kClipFeatureDataset(Dataset):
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

        self.items = items
        self.features = features.float()
        self.tokenizer = tokenizer
        self.max_caption_len = int(max_caption_len)
        self.training = bool(training)
        self.caption_mode = str(caption_mode).lower().strip()
        self.add_eos_token = bool(add_eos_token)

        if self.caption_mode not in {"all", "random", "first"}:
            raise ValueError("caption_mode must be one of: all, random, first")

    def __len__(self) -> int:
        return len(self.items)

    def encode_caption(self, caption: str) -> torch.Tensor:
        caption = clean_caption(caption)

        ids = self.tokenizer.encode(
            caption,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_caption_len,
        )

        if self.add_eos_token:
            eos_id = int(self.tokenizer.eos_token_id)

            if len(ids) < self.max_caption_len:
                ids = ids + [eos_id]
            elif len(ids) > 0:
                ids[-1] = eos_id

        if len(ids) == 0:
            ids = [int(self.tokenizer.eos_token_id)]

        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        captions = item.get("captions", [])

        if len(captions) == 0:
            caption = ""
        elif self.training and self.caption_mode in {"all", "random"}:
            caption = random.choice(captions)
        else:
            caption = captions[0]

        caption_ids = self.encode_caption(caption)

        return {
            "clip_features": self.features[idx],
            "caption_ids": caption_ids,
            "caption_text": caption,
            "all_captions": captions,
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "image_path": item.get("image_path", ""),
            "abs_image_path": item.get("abs_image_path", ""),
        }


def flickr30k_clip_feature_collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int,
) -> Dict[str, Any]:
    clip_features = torch.stack([x["clip_features"] for x in batch], dim=0)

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
        "clip_features": clip_features,
        "caption_ids": caption_ids,
        "caption_attention_mask": caption_attention_mask,
        "caption_lengths": caption_lengths,
        "caption_texts": [x["caption_text"] for x in batch],
        "all_captions": [x["all_captions"] for x in batch],
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
        "image_paths": [x["image_path"] for x in batch],
        "abs_image_paths": [x["abs_image_path"] for x in batch],
    }


# ============================================================
# 4. DataModule
# ============================================================

class Flickr30kClipFeatureDataModule:
    def __init__(
        self,
        flickr30k_root: str | Path = "/content/flickr30k",
        processed_dir: str | Path = "/content/flickr30k/processed",
        features_dir: str | Path | None = None,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        tokenizer_name: str = "gpt2",
        max_caption_len: int = 40,
        batch_size: int = 40,
        feature_batch_size: int = 128,
        num_workers: int = 2,
        shuffle_train: bool = True,
        check_image_files: bool = True,
        train_sample_size: Optional[int] = None,
        val_sample_size: Optional[int] = None,
        caption_mode: str = "all",
        add_eos_token: bool = True,
        normalize_features: bool = False,
        cache_dtype: str = "float32",
        pin_memory: bool = True,
        device: str | torch.device | None = None,
        eval_split: str = "test",
    ):
        self.flickr30k_root = Path(flickr30k_root)
        self.processed_dir = Path(processed_dir)

        self.features_dir = (
            Path(features_dir)
            if features_dir is not None
            else self.processed_dir / "clip_features"
        )

        self.clip_model_name = str(clip_model_name)
        self.tokenizer_name = str(tokenizer_name)

        self.max_caption_len = int(max_caption_len)
        self.batch_size = int(batch_size)
        self.feature_batch_size = int(feature_batch_size)
        self.num_workers = int(num_workers)

        self.shuffle_train = bool(shuffle_train)
        self.check_image_files = bool(check_image_files)

        self.train_sample_size = train_sample_size
        self.val_sample_size = val_sample_size

        self.caption_mode = str(caption_mode).lower().strip()
        if self.caption_mode not in {"all", "random", "first"}:
            raise ValueError("caption_mode must be one of: all, random, first")

        self.add_eos_token = bool(add_eos_token)
        self.normalize_features = bool(normalize_features)
        self.cache_dtype = str(cache_dtype)
        self.pin_memory = bool(pin_memory)
        self.device = device

        self.eval_split = str(eval_split).lower().strip()
        if self.eval_split not in {"val", "test"}:
            raise ValueError("eval_split must be one of: 'val', 'test'.")

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.val_manifest_path = self.processed_dir / f"{self.eval_split}_images.jsonl"

        self.tokenizer: Optional[GPT2Tokenizer] = None

        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None

        self.train_features: Optional[torch.Tensor] = None
        self.val_features: Optional[torch.Tensor] = None

        self.feature_dim: Optional[int] = None

        self.train_dataset: Optional[Flickr30kClipFeatureDataset] = None
        self.val_dataset: Optional[Flickr30kClipFeatureDataset] = None

    def prepare_data(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        required_paths = [
            self.processed_dir / "train_images.jsonl",
            self.processed_dir / "val_images.jsonl",
            self.processed_dir / "test_images.jsonl",
        ]

        if not all(p.exists() for p in required_paths):
            prepare_flickr30k_processed(
                flickr30k_root=self.flickr30k_root,
                processed_dir=self.processed_dir,
                check_files=self.check_image_files,
                force_rebuild=False,
            )
        else:
            print(f"[OK] Found Flickr30k processed manifests in: {self.processed_dir}")

    def _cache_path(self, split: str, num_items: int) -> Path:
        model_tag = safe_model_name(self.clip_model_name)
        norm_tag = "norm" if self.normalize_features else "raw"

        filename = (
            f"{split}_{model_tag}_{norm_tag}_"
            f"{self.cache_dtype}_n{num_items}.pt"
        )

        return self.features_dir / filename

    def _load_or_extract_features(
        self,
        split: str,
        items: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        feature_path = self._cache_path(split=split, num_items=len(items))

        if feature_path.exists():
            print(f"[OK] Loading cached {split} CLIP features: {feature_path}")
            obj = torch.load(feature_path, map_location="cpu")
        else:
            obj = extract_clip_features_for_items(
                items=items,
                flickr30k_root=self.flickr30k_root,
                output_path=feature_path,
                clip_model_name=self.clip_model_name,
                normalize_features=self.normalize_features,
                cache_dtype=self.cache_dtype,
                batch_size=self.feature_batch_size,
                num_workers=self.num_workers,
                device=self.device,
            )

        expected_ids = [item["image_id"] for item in items]
        cached_ids = obj.get("image_ids", [])

        if list(cached_ids) != list(expected_ids):
            raise RuntimeError(
                f"Cached {split} CLIP features do not match current items. "
                f"Delete cache and run setup() again: {feature_path}"
            )

        return obj

    def setup(self) -> None:
        self.prepare_data()

        self.train_items = load_jsonl(self.train_manifest_path)
        self.val_items = load_jsonl(self.val_manifest_path)

        if self.train_sample_size is not None:
            self.train_items = self.train_items[: int(self.train_sample_size)]

        if self.val_sample_size is not None:
            self.val_items = self.val_items[: int(self.val_sample_size)]

        self.tokenizer = GPT2Tokenizer.from_pretrained(self.tokenizer_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if len(self.train_items) > 0:
            train_obj = self._load_or_extract_features("train", self.train_items)
            self.train_features = train_obj["features"].float()
            self.feature_dim = int(train_obj["feature_dim"])

            self.train_dataset = Flickr30kClipFeatureDataset(
                items=self.train_items,
                features=self.train_features,
                tokenizer=self.tokenizer,
                max_caption_len=self.max_caption_len,
                training=True,
                caption_mode=self.caption_mode,
                add_eos_token=self.add_eos_token,
            )
        else:
            self.train_dataset = None
            self.train_features = None
            print("[WARN] Flickr30k train split is empty. train_dataloader() will be unavailable.")

        val_obj = self._load_or_extract_features(self.eval_split, self.val_items)
        self.val_features = val_obj["features"].float()

        val_feature_dim = int(val_obj["feature_dim"])

        if self.feature_dim is None:
            self.feature_dim = val_feature_dim
        elif self.feature_dim != val_feature_dim:
            raise RuntimeError("Train and eval CLIP feature dimensions do not match.")

        self.val_dataset = Flickr30kClipFeatureDataset(
            items=self.val_items,
            features=self.val_features,
            tokenizer=self.tokenizer,
            max_caption_len=self.max_caption_len,
            training=False,
            caption_mode="first",
            add_eos_token=self.add_eos_token,
        )

        print(f"[OK] Flickr30k train images/features: {0 if self.train_dataset is None else len(self.train_dataset)}")
        print(f"[OK] Flickr30k {self.eval_split} images/features: {len(self.val_dataset)}")
        print(f"[OK] CLIP feature dim: {self.feature_dim}")
        print(f"[OK] Tokenizer: {self.tokenizer_name}")
        print(f"[OK] CLIP model: {self.clip_model_name}")
        print(f"[OK] normalize_features: {self.normalize_features}")

    def _loader_kwargs(self, train: bool) -> Dict[str, Any]:
        if self.tokenizer is None:
            raise RuntimeError("Call setup() before dataloaders.")

        kwargs = {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle_train if train else False,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": lambda batch: flickr30k_clip_feature_collate_fn(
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
            raise RuntimeError(
                "Flickr30k train_dataset is empty/unavailable."
            )

        return DataLoader(self.train_dataset, **self._loader_kwargs(train=True))

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Call setup() before val_dataloader().")

        return DataLoader(self.val_dataset, **self._loader_kwargs(train=False))


__all__ = [
    "safe_model_name",
    "load_image_pil",
    "cast_cache_dtype",
    "get_clip_image_features_robust",
    "extract_clip_features_for_items",
    "Flickr30kImageClipExtractionDataset",
    "clip_extraction_collate_fn",
    "Flickr30kClipFeatureDataset",
    "flickr30k_clip_feature_collate_fn",
    "Flickr30kClipFeatureDataModule",
]