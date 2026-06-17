"""
coco_resnet_feature_datamodule_simple.py

Feature-based DataModule for MS COCO 2017 image captioning.

Purpose:
    Extract frozen ResNet features once, save them to disk, then train the
    LSTM decoder from feature vectors instead of raw images.

Expected COCO folder structure:
    /content/coco2017/
    ├── train2017/
    ├── val2017/
    └── annotations/
        ├── captions_train2017.json
        └── captions_val2017.json

Typical usage:
    from coco_resnet_feature_datamodule_simple import CocoResNetFeatureDataModule

    dm = CocoResNetFeatureDataModule(
        coco_root="/content/coco2017",
        processed_dir="/content/coco2017/processed",
        batch_size=8,
        num_workers=2,
    )

    dm.prepare_data()
    dm.setup()  # first run extracts features, later runs load cached features

    batch = next(iter(dm.train_dataloader()))
    print(batch["image_features"].shape)  # [B, 2048] for ResNet50
    print(batch["caption_ids"].shape)     # [B, T]
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    ResNet101_Weights,
    ResNet152_Weights,
    resnet18,
    resnet34,
    resnet50,
    resnet101,
    resnet152,
)


SPECIAL_TOKENS = {
    "pad": "<pad>",
    "start": "<start>",
    "end": "<end>",
    "unk": "<unk>",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# Text preprocessing and vocabulary
# ============================================================


def simple_tokenize(text: str) -> List[str]:
    """Simple word-level tokenizer for the LSTM captioning baseline."""
    text = text.lower().strip()
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.split()


class Vocabulary:
    """Word-level vocabulary for classic LSTM captioning."""

    def __init__(self, min_freq: int = 5):
        self.min_freq = int(min_freq)
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}

        for token in [
            SPECIAL_TOKENS["pad"],
            SPECIAL_TOKENS["start"],
            SPECIAL_TOKENS["end"],
            SPECIAL_TOKENS["unk"],
        ]:
            self.add_word(token)

    def add_word(self, word: str) -> None:
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def build(self, captions: List[str]) -> None:
        counter = Counter()
        for caption in captions:
            counter.update(simple_tokenize(caption))

        for word, freq in counter.items():
            if freq >= self.min_freq:
                self.add_word(word)

    def encode(self, caption: str, max_len: Optional[int] = None) -> List[int]:
        tokens = simple_tokenize(caption)
        tokens = [SPECIAL_TOKENS["start"]] + tokens + [SPECIAL_TOKENS["end"]]

        if max_len is not None:
            tokens = tokens[:max_len]
            if tokens and tokens[-1] != SPECIAL_TOKENS["end"]:
                tokens[-1] = SPECIAL_TOKENS["end"]

        unk_id = self.word2idx[SPECIAL_TOKENS["unk"]]
        return [self.word2idx.get(token, unk_id) for token in tokens]

    def decode(self, ids: List[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()

        words = []
        for idx in ids:
            word = self.idx2word.get(int(idx), SPECIAL_TOKENS["unk"])
            if word in [SPECIAL_TOKENS["pad"], SPECIAL_TOKENS["start"]]:
                continue
            if word == SPECIAL_TOKENS["end"]:
                break
            words.append(word)
        return " ".join(words)

    @property
    def pad_id(self) -> int:
        return self.word2idx[SPECIAL_TOKENS["pad"]]

    @property
    def start_id(self) -> int:
        return self.word2idx[SPECIAL_TOKENS["start"]]

    @property
    def end_id(self) -> int:
        return self.word2idx[SPECIAL_TOKENS["end"]]

    @property
    def unk_id(self) -> int:
        return self.word2idx[SPECIAL_TOKENS["unk"]]

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "min_freq": self.min_freq,
                    "word2idx": self.word2idx,
                    "idx2word": {str(k): v for k, v in self.idx2word.items()},
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)

        vocab = cls(min_freq=int(obj.get("min_freq", 5)))
        vocab.word2idx = {str(k): int(v) for k, v in obj["word2idx"].items()}
        vocab.idx2word = {int(k): str(v) for k, v in obj["idx2word"].items()}
        return vocab


# ============================================================
# Manifest helpers
# ============================================================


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
    """Convert COCO caption JSON to grouped JSONL manifest."""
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
    """Write a flat CSV for quick inspection/debug, same behavior as the image datamodule."""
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


def build_vocab_from_items(
    train_items: List[Dict[str, Any]],
    min_freq: int = 5,
) -> Vocabulary:
    all_captions: List[str] = []
    for item in train_items:
        all_captions.extend(item.get("captions", []))

    vocab = Vocabulary(min_freq=min_freq)
    vocab.build(all_captions)
    return vocab


# ============================================================
# ResNet feature extraction
# ============================================================


_RESNET_REGISTRY = {
    "resnet18": (resnet18, ResNet18_Weights),
    "resnet34": (resnet34, ResNet34_Weights),
    "resnet50": (resnet50, ResNet50_Weights),
    "resnet101": (resnet101, ResNet101_Weights),
    "resnet152": (resnet152, ResNet152_Weights),
}


def build_resnet_image_transform(
    resize_size: int = 256,
    image_size: int = 224,
    normalize: bool = True,
) -> transforms.Compose:
    """
    Fixed preprocessing for cached ResNet features.

    We intentionally use CenterCrop for both train and val, because a cached
    feature should be deterministic. RandomCrop is better for raw-image training,
    not for one-feature-per-image caching.
    """
    tfms: List[Any] = [
        transforms.Resize(int(resize_size)),
        transforms.CenterCrop(int(image_size)),
        transforms.ToTensor(),
    ]

    if normalize:
        tfms.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    return transforms.Compose(tfms)


def build_resnet_feature_extractor(backbone_name: str = "resnet50") -> Tuple[nn.Module, int]:
    """
    Build ImageNet-pretrained torchvision ResNet without classification head.

    Returns:
        model: maps [B, 3, H, W] -> [B, D]
        feature_dim: D, e.g. 2048 for ResNet50/101/152
    """
    backbone_name = str(backbone_name).lower()
    if backbone_name not in _RESNET_REGISTRY:
        raise ValueError(
            f"Unsupported backbone_name={backbone_name!r}. "
            f"Supported: {sorted(_RESNET_REGISTRY.keys())}"
        )

    builder, weights_enum = _RESNET_REGISTRY[backbone_name]
    model = builder(weights=weights_enum.DEFAULT)
    feature_dim = int(model.fc.in_features)
    model.fc = nn.Identity()
    return model, feature_dim


class CocoImageFeatureExtractionDataset(Dataset):
    """Loads images for one-time frozen ResNet feature extraction."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        coco_root: str | Path,
        transform: transforms.Compose,
    ):
        self.items = items
        self.coco_root = Path(coco_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        image_path = self.coco_root / item["image_path"]

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            image = self.transform(img)

        return {
            "image": image,
            "image_id": item["image_id"],
            "file_name": item["file_name"],
        }


def _feature_extraction_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "images": torch.stack([x["image"] for x in batch], dim=0),
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
    }


def extract_resnet_features_for_items(
    items: List[Dict[str, Any]],
    coco_root: str | Path,
    output_path: str | Path,
    backbone_name: str = "resnet50",
    resize_size: int = 256,
    image_size: int = 224,
    normalize: bool = True,
    batch_size: int = 128,
    num_workers: int = 2,
    device: str | torch.device | None = None,
) -> Dict[str, Any]:
    """Extract frozen ResNet features and save one .pt cache file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    transform = build_resnet_image_transform(
        resize_size=resize_size,
        image_size=image_size,
        normalize=normalize,
    )

    dataset = CocoImageFeatureExtractionDataset(
        items=items,
        coco_root=coco_root,
        transform=transform,
    )

    loader_kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
        "collate_fn": _feature_extraction_collate_fn,
    }
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(dataset, **loader_kwargs)

    model, feature_dim = build_resnet_feature_extractor(backbone_name=backbone_name)
    model.to(device)
    model.eval()

    features_list: List[torch.Tensor] = []
    image_ids: List[Any] = []
    file_names: List[str] = []

    print(f"[INFO] Extracting {backbone_name} features for {len(items)} images on {device}")

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            images = batch["images"].to(device, non_blocking=True)
            features = model(images).detach().cpu().float()

            features_list.append(features)
            image_ids.extend(batch["image_ids"])
            file_names.extend(batch["file_names"])

            if step == 1 or step % 50 == 0 or step == len(loader):
                done = min(step * int(batch_size), len(items))
                print(f"[INFO] Extracted {done}/{len(items)} images")

    features = torch.cat(features_list, dim=0) if features_list else torch.empty(0, feature_dim)

    obj = {
        "features": features,  # always float32 for simplicity
        "image_ids": image_ids,
        "file_names": file_names,
        "feature_dim": feature_dim,
        "config": {
            "backbone_name": backbone_name,
            "resize_size": int(resize_size),
            "image_size": int(image_size),
            "normalize": bool(normalize),
            "num_items": len(items),
        },
    }

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(output_path)

    print(f"[OK] Saved features: {tuple(features.shape)} -> {output_path}")
    return obj


# ============================================================
# Caption feature dataset and dataloader
# ============================================================


class CocoCaptionFeatureDataset(Dataset):
    """COCO captioning dataset backed by precomputed image features."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        features: torch.Tensor,
        vocab: Vocabulary,
        max_caption_len: int = 30,
        training: bool = True,
    ):
        if len(items) != int(features.shape[0]):
            raise ValueError(
                f"items length ({len(items)}) must match features length ({features.shape[0]})."
            )

        self.items = items
        self.features = features.float()
        self.vocab = vocab
        self.max_caption_len = int(max_caption_len)
        self.training = bool(training)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        feature = self.features[idx]

        captions = item.get("captions", [])
        if len(captions) == 0:
            caption = ""
        elif self.training:
            caption = random.choice(captions)
        else:
            caption = captions[0]

        caption_ids = self.vocab.encode(caption, max_len=self.max_caption_len)

        return {
            "image_features": feature,
            "caption_ids": torch.tensor(caption_ids, dtype=torch.long),
            "caption_text": caption,
            "all_captions": captions,
            "image_id": item["image_id"],
            "file_name": item["file_name"],
        }


def coco_feature_collate_fn(
    batch: List[Dict[str, Any]],
    pad_id: int,
) -> Dict[str, Any]:
    image_features = torch.stack([x["image_features"] for x in batch], dim=0)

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
        "image_features": image_features,
        "caption_ids": captions_padded,
        "caption_lengths": caption_lengths,
        "caption_texts": [x["caption_text"] for x in batch],
        "all_captions": [x["all_captions"] for x in batch],
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
    }


class CocoResNetFeatureDataModule:
    """Lightweight DataModule-like class for cached ResNet features."""

    def __init__(
        self,
        coco_root: str | Path = "/content/coco2017",
        processed_dir: str | Path = "/content/coco2017/processed",
        features_dir: str | Path | None = None,
        backbone_name: str = "resnet50",
        image_size: int = 224,
        resize_size: int = 256,
        max_caption_len: int = 30,
        min_freq: int = 5,
        batch_size: int = 64,
        feature_batch_size: int = 128,
        num_workers: int = 2,
        shuffle_train: bool = True,
        check_image_files: bool = False,
        device: str | torch.device | None = None,
    ):
        self.coco_root = Path(coco_root)
        self.processed_dir = Path(processed_dir)
        self.features_dir = Path(features_dir) if features_dir is not None else self.processed_dir / "resnet_features"

        self.backbone_name = str(backbone_name).lower()
        self.image_size = int(image_size)
        self.resize_size = int(resize_size)

        self.max_caption_len = int(max_caption_len)
        self.min_freq = int(min_freq)
        self.batch_size = int(batch_size)
        self.feature_batch_size = int(feature_batch_size)
        self.num_workers = int(num_workers)

        self.shuffle_train = bool(shuffle_train)
        self.check_image_files = bool(check_image_files)
        self.device = device

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.val_manifest_path = self.processed_dir / "val_images.jsonl"
        self.train_flat_csv_path = self.processed_dir / "train_captions_flat.csv"
        self.val_flat_csv_path = self.processed_dir / "val_captions_flat.csv"
        self.vocab_path = self.processed_dir / "vocab.json"

        self.vocab: Optional[Vocabulary] = None
        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None
        self.train_features: Optional[torch.Tensor] = None
        self.val_features: Optional[torch.Tensor] = None
        self.feature_dim: Optional[int] = None
        self.train_dataset: Optional[CocoCaptionFeatureDataset] = None
        self.val_dataset: Optional[CocoCaptionFeatureDataset] = None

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

        # Same as the old datamodule: always create CSV if it is missing.
        if not self.train_flat_csv_path.exists():
            build_flat_caption_csv(train_items, self.train_flat_csv_path)
        if not self.val_flat_csv_path.exists():
            build_flat_caption_csv(val_items, self.val_flat_csv_path)

        if not self.vocab_path.exists():
            vocab = build_vocab_from_items(train_items, min_freq=self.min_freq)
            vocab.save(self.vocab_path)
            print(f"[OK] Built vocab: {vocab.vocab_size} tokens -> {self.vocab_path}")
        else:
            print(f"[OK] Found vocab: {self.vocab_path}")

    def _cache_path(self, split: str, num_items: int) -> Path:
        norm_tag = "norm"
        filename = (
            f"{split}_{self.backbone_name}_default_"
            f"r{self.resize_size}_c{self.image_size}_{norm_tag}_n{num_items}.pt"
        )
        return self.features_dir / filename

    def _load_or_extract_features(self, split: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        feature_path = self._cache_path(split=split, num_items=len(items))

        if feature_path.exists():
            print(f"[OK] Loading cached {split} features: {feature_path}")
            obj = torch.load(feature_path, map_location="cpu")
        else:
            obj = extract_resnet_features_for_items(
                items=items,
                coco_root=self.coco_root,
                output_path=feature_path,
                backbone_name=self.backbone_name,
                resize_size=self.resize_size,
                image_size=self.image_size,
                batch_size=self.feature_batch_size,
                num_workers=self.num_workers,
                device=self.device,
            )

        expected_ids = [item["image_id"] for item in items]
        cached_ids = obj.get("image_ids", [])
        if list(cached_ids) != list(expected_ids):
            raise RuntimeError(
                f"Cached {split} features do not match current items. "
                f"Delete the cache file and run setup() again: {feature_path}"
            )

        return obj

    def setup(self) -> None:
        self.train_items = load_jsonl(self.train_manifest_path)
        self.val_items = load_jsonl(self.val_manifest_path)

        self.vocab = Vocabulary.load(self.vocab_path)

        train_obj = self._load_or_extract_features("train", self.train_items)
        val_obj = self._load_or_extract_features("val", self.val_items)

        self.train_features = train_obj["features"].float()
        self.val_features = val_obj["features"].float()
        self.feature_dim = int(train_obj["feature_dim"])

        if int(val_obj["feature_dim"]) != self.feature_dim:
            raise RuntimeError("Train and val feature dimensions do not match.")

        self.train_dataset = CocoCaptionFeatureDataset(
            items=self.train_items,
            features=self.train_features,
            vocab=self.vocab,
            max_caption_len=self.max_caption_len,
            training=True,
        )

        self.val_dataset = CocoCaptionFeatureDataset(
            items=self.val_items,
            features=self.val_features,
            vocab=self.vocab,
            max_caption_len=self.max_caption_len,
            training=False,
        )

        print(f"[OK] Train images/features: {len(self.train_dataset)}")
        print(f"[OK] Val images/features: {len(self.val_dataset)}")
        print(f"[OK] Feature dim: {self.feature_dim}")
        print(f"[OK] Vocab size: {self.vocab.vocab_size}")

    def _loader_kwargs(self, train: bool) -> Dict[str, Any]:
        if self.vocab is None:
            raise RuntimeError("Call setup() before creating dataloaders.")

        kwargs: Dict[str, Any] = {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle_train if train else False,
            "num_workers": self.num_workers,
            "pin_memory": True,
            "collate_fn": lambda batch: coco_feature_collate_fn(batch, self.vocab.pad_id),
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
    "SPECIAL_TOKENS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "simple_tokenize",
    "Vocabulary",
    "load_jsonl",
    "save_jsonl",
    "build_coco_manifest",
    "build_flat_caption_csv",
    "build_vocab_from_items",
    "build_resnet_image_transform",
    "build_resnet_feature_extractor",
    "extract_resnet_features_for_items",
    "CocoImageFeatureExtractionDataset",
    "CocoCaptionFeatureDataset",
    "coco_feature_collate_fn",
    "CocoResNetFeatureDataModule",
]
