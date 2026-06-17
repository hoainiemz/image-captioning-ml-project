"""
flickr8k_resnet_datamodule.py

Raw-image DataModule for Flickr8k image captioning.

This mirrors the API of coco_resnet_datamodule.py as much as possible.

Used for:
    - resnet-lstm.pt
    - possibly adaptive-attention model if it consumes raw images

Important for COCO-trained checkpoint evaluation:
    pass vocab_path="/content/coco2017/processed/vocab.json"

Expected Kaggle-like Flickr8k structure:
    /content/flickr8k/
    ├── Images/
    └── captions.txt
"""

from __future__ import annotations

import json
import random
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ============================================================
# 0. Reuse Flickr8k parser + Vocabulary from feature datamodule
# ============================================================

from datamodules.flickr8k_resnet_feature_datamodule import (
    SPECIAL_TOKENS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    Vocabulary,
    simple_tokenize,
    load_jsonl,
    save_jsonl,
    build_flickr8k_manifests,
    build_flat_caption_csv,
    build_vocab_from_items,
)


# ============================================================
# 1. Image transforms
# ============================================================

def _as_float_list(values: Sequence[float]) -> List[float]:
    return [float(x) for x in values]


def build_resnet_image_transform(
    split: str,
    image_size: int = 224,
    train_resize_size: int = 256,
    eval_resize_size: int = 256,
    train_crop: str = "random",
    eval_crop: str = "center",
    normalize: bool = True,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    split = split.lower().strip()
    tfms: List[Callable[[Any], Any]] = []

    if split in {"train", "training"}:
        tfms.append(transforms.Resize(int(train_resize_size)))

        if train_crop == "random":
            tfms.append(transforms.RandomCrop(int(image_size)))
        elif train_crop == "center":
            tfms.append(transforms.CenterCrop(int(image_size)))
        elif train_crop in {"none", None}:
            pass
        else:
            raise ValueError("train_crop must be 'random', 'center', or 'none'.")

    elif split in {"val", "valid", "validation", "test", "eval", "inference"}:
        tfms.append(transforms.Resize(int(eval_resize_size)))

        if eval_crop == "center":
            tfms.append(transforms.CenterCrop(int(image_size)))
        elif eval_crop == "random":
            tfms.append(transforms.RandomCrop(int(image_size)))
        elif eval_crop in {"none", None}:
            pass
        else:
            raise ValueError("eval_crop must be 'center', 'random', or 'none'.")

    else:
        raise ValueError("split must be train/val/test/eval/inference.")

    tfms.append(transforms.ToTensor())

    if normalize:
        tfms.append(
            transforms.Normalize(
                mean=_as_float_list(mean),
                std=_as_float_list(std),
            )
        )

    return transforms.Compose(tfms)


def load_image_pil(image_path: str | Path) -> Image.Image:
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        return img.convert("RGB")


def denormalize_image(
    image_tensor: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    if image_tensor.ndim != 3:
        raise ValueError("image_tensor must have shape [3, H, W].")

    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)

    img = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    img = img * std_arr + mean_arr
    img = np.clip(img, 0.0, 1.0)

    return img


# ============================================================
# 2. Dataset and collate
# ============================================================

class Flickr8kCaptionDataset(Dataset):
    """
    Flickr8k captioning dataset.

    Each item returns:
        image tensor [3, H, W]
        one encoded caption
        all captions for evaluation
    """

    def __init__(
        self,
        items: List[Dict[str, Any]],
        flickr8k_root: str | Path,
        vocab: Vocabulary,
        image_transform: Callable[[Image.Image], torch.Tensor],
        max_caption_len: int = 30,
        training: bool = True,
    ):
        self.items = items
        self.flickr8k_root = Path(flickr8k_root)
        self.vocab = vocab
        self.image_transform = image_transform
        self.max_caption_len = int(max_caption_len)
        self.training = bool(training)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]

        image_path = self.flickr8k_root / item["image_path"]
        image = load_image_pil(image_path)
        image_tensor = self.image_transform(image)

        captions = item.get("captions", [])

        if len(captions) == 0:
            caption = ""
        elif self.training:
            caption = random.choice(captions)
        else:
            caption = captions[0]

        caption_ids = self.vocab.encode(
            caption,
            max_len=self.max_caption_len,
        )

        return {
            "image": image_tensor,
            "caption_ids": torch.tensor(caption_ids, dtype=torch.long),
            "caption_text": caption,
            "all_captions": captions,
            "image_id": item["image_id"],
            "file_name": item["file_name"],
        }


def flickr8k_collate_fn(
    batch: List[Dict[str, Any]],
    pad_id: int,
) -> Dict[str, Any]:
    images = torch.stack([x["image"] for x in batch], dim=0)

    caption_lengths = torch.tensor(
        [len(x["caption_ids"]) for x in batch],
        dtype=torch.long,
    )

    max_len = int(caption_lengths.max().item())
    captions_padded = torch.full(
        (len(batch), max_len),
        fill_value=int(pad_id),
        dtype=torch.long,
    )

    for i, x in enumerate(batch):
        cap = x["caption_ids"]
        captions_padded[i, : len(cap)] = cap

    return {
        "images": images,
        "caption_ids": captions_padded,
        "caption_lengths": caption_lengths,
        "caption_texts": [x["caption_text"] for x in batch],
        "all_captions": [x["all_captions"] for x in batch],
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
    }


# ============================================================
# 3. DataModule
# ============================================================

class Flickr8kCaptionDataModule:
    """
    Lightweight DataModule-like class for Flickr8k raw-image captioning.

    API is intentionally close to CocoCaptionDataModule.

    Main differences:
        - flickr8k_root replaces coco_root.
        - vocab_path can point to external COCO vocab.
        - eval_split chooses which Flickr8k split is used by val_dataloader().
    """

    def __init__(
        self,
        flickr8k_root: str | Path = "/content/flickr8k",
        processed_dir: str | Path = "/content/flickr8k/processed",
        image_size: int = 224,
        train_resize_size: int = 256,
        eval_resize_size: int = 256,
        train_crop: str = "random",
        eval_crop: str = "center",
        normalize: bool = True,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        max_caption_len: int = 30,
        min_freq: int = 5,
        batch_size: int = 64,
        num_workers: int = 4,
        train_sample_size: Optional[int] = None,
        val_sample_size: Optional[int] = None,
        shuffle_train: bool = True,
        check_image_files: bool = True,
        create_flat_csv: bool = True,
        pin_memory: bool = True,
        vocab_path: str | Path | None = None,
        eval_split: str = "test",
    ):
        self.flickr8k_root = Path(flickr8k_root)
        self.processed_dir = Path(processed_dir)

        self.image_size = int(image_size)
        self.train_resize_size = int(train_resize_size)
        self.eval_resize_size = int(eval_resize_size)
        self.train_crop = train_crop
        self.eval_crop = eval_crop
        self.normalize = bool(normalize)
        self.mean = _as_float_list(mean)
        self.std = _as_float_list(std)

        self.max_caption_len = int(max_caption_len)
        self.min_freq = int(min_freq)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)

        self.train_sample_size = train_sample_size
        self.val_sample_size = val_sample_size
        self.shuffle_train = bool(shuffle_train)
        self.check_image_files = bool(check_image_files)
        self.create_flat_csv = bool(create_flat_csv)

        self.eval_split = str(eval_split).lower().strip()
        if self.eval_split not in {"val", "test", "all"}:
            raise ValueError("eval_split must be one of: 'val', 'test', 'all'.")

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.val_manifest_path = self.processed_dir / f"{self.eval_split}_images.jsonl"

        self.train_flat_csv_path = self.processed_dir / "train_captions_flat.csv"
        self.val_flat_csv_path = self.processed_dir / f"{self.eval_split}_captions_flat.csv"

        self.vocab_path = Path(vocab_path) if vocab_path is not None else self.processed_dir / "vocab.json"
        self.uses_external_vocab = vocab_path is not None

        self.vocab: Optional[Vocabulary] = None
        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None
        self.train_dataset: Optional[Flickr8kCaptionDataset] = None
        self.val_dataset: Optional[Flickr8kCaptionDataset] = None

    def prepare_data(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        required_paths = [
            self.processed_dir / "train_images.jsonl",
            self.processed_dir / "val_images.jsonl",
            self.processed_dir / "test_images.jsonl",
            self.processed_dir / "all_images.jsonl",
        ]

        if not all(p.exists() for p in required_paths):
            build_flickr8k_manifests(
                flickr8k_root=self.flickr8k_root,
                processed_dir=self.processed_dir,
                check_files=self.check_image_files,
                create_flat_csv=self.create_flat_csv,
            )
        else:
            print(f"[OK] Found Flickr8k processed manifests in: {self.processed_dir}")

        if self.uses_external_vocab:
            if not self.vocab_path.exists():
                raise FileNotFoundError(f"External vocab_path not found: {self.vocab_path}")

            print(f"[OK] Using external vocab: {self.vocab_path}")
            return

        if not self.vocab_path.exists():
            train_items = load_jsonl(self.train_manifest_path)

            if len(train_items) == 0:
                train_items = load_jsonl(self.processed_dir / "all_images.jsonl")
                print("[WARN] Train split is empty. Building Flickr8k vocab from all images.")

            vocab = build_vocab_from_items(train_items, min_freq=self.min_freq)
            vocab.save(self.vocab_path)
            print(f"[OK] Built Flickr8k vocab: {vocab.vocab_size} tokens -> {self.vocab_path}")
        else:
            print(f"[OK] Found vocab: {self.vocab_path}")

    def setup(self) -> None:
        self.train_items = load_jsonl(self.train_manifest_path)
        self.val_items = load_jsonl(self.val_manifest_path)

        if self.train_sample_size is not None:
            self.train_items = self.train_items[: int(self.train_sample_size)]

        if self.val_sample_size is not None:
            self.val_items = self.val_items[: int(self.val_sample_size)]

        self.vocab = Vocabulary.load(self.vocab_path)

        train_transform = build_resnet_image_transform(
            split="train",
            image_size=self.image_size,
            train_resize_size=self.train_resize_size,
            eval_resize_size=self.eval_resize_size,
            train_crop=self.train_crop,
            eval_crop=self.eval_crop,
            normalize=self.normalize,
            mean=self.mean,
            std=self.std,
        )

        val_transform = build_resnet_image_transform(
            split="val",
            image_size=self.image_size,
            train_resize_size=self.train_resize_size,
            eval_resize_size=self.eval_resize_size,
            train_crop=self.train_crop,
            eval_crop=self.eval_crop,
            normalize=self.normalize,
            mean=self.mean,
            std=self.std,
        )

        if len(self.train_items) > 0:
            self.train_dataset = Flickr8kCaptionDataset(
                items=self.train_items,
                flickr8k_root=self.flickr8k_root,
                vocab=self.vocab,
                image_transform=train_transform,
                max_caption_len=self.max_caption_len,
                training=True,
            )
        else:
            self.train_dataset = None
            print("[WARN] Flickr8k train split is empty. train_dataloader() will be unavailable.")

        self.val_dataset = Flickr8kCaptionDataset(
            items=self.val_items,
            flickr8k_root=self.flickr8k_root,
            vocab=self.vocab,
            image_transform=val_transform,
            max_caption_len=self.max_caption_len,
            training=False,
        )

        print(f"[OK] Flickr8k train images: {0 if self.train_dataset is None else len(self.train_dataset)}")
        print(f"[OK] Flickr8k {self.eval_split} images: {len(self.val_dataset)}")
        print(f"[OK] Vocab size: {self.vocab.vocab_size}")
        print(f"[OK] Vocab path: {self.vocab_path}")
        print(
            "[OK] ResNet image pipeline: "
            f"train=Resize({self.train_resize_size})+{self.train_crop}Crop({self.image_size}), "
            f"eval=Resize({self.eval_resize_size})+{self.eval_crop}Crop({self.image_size}), "
            f"normalize={self.normalize}"
        )

    def _loader_kwargs(self, train: bool) -> Dict[str, Any]:
        if self.vocab is None:
            raise RuntimeError("Call setup() before creating dataloaders.")

        kwargs: Dict[str, Any] = {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle_train if train else False,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": partial(flickr8k_collate_fn, pad_id=self.vocab.pad_id),
        }

        if self.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2

        return kwargs

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError(
                "Flickr8k train_dataset is empty/unavailable. "
                "For COCO-trained checkpoint evaluation, use val_dataloader()."
            )

        return DataLoader(self.train_dataset, **self._loader_kwargs(train=True))

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Call setup() before val_dataloader().")

        return DataLoader(self.val_dataset, **self._loader_kwargs(train=False))


__all__ = [
    "SPECIAL_TOKENS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "simple_tokenize",
    "Vocabulary",
    "load_jsonl",
    "save_jsonl",
    "build_flickr8k_manifests",
    "build_flat_caption_csv",
    "build_vocab_from_items",
    "build_resnet_image_transform",
    "load_image_pil",
    "denormalize_image",
    "Flickr8kCaptionDataset",
    "flickr8k_collate_fn",
    "Flickr8kCaptionDataModule",
]