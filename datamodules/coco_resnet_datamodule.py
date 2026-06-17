"""
coco_resnet_datamodule.py

PyTorch data module for MS COCO 2017 image captioning with ResNet-style
pretrained CNN backbones.

Main image pipeline:
    train: Resize(short side) -> RandomCrop -> ToTensor -> ImageNet Normalize
    val/test: Resize(short side) -> CenterCrop -> ToTensor -> ImageNet Normalize

Expected COCO folder structure:
    /content/coco2017/
    ├── train2017/
    ├── val2017/
    └── annotations/
        ├── captions_train2017.json
        └── captions_val2017.json

Typical usage:
    from coco_resnet_datamodule import CocoCaptionDataModule, denormalize_image

    dm = CocoCaptionDataModule(
        coco_root="/content/coco2017",
        processed_dir="/content/coco2017/processed",
        batch_size=64,
        num_workers=4,
        train_sample_size=1000,
        val_sample_size=200,
    )

    dm.prepare_data()
    dm.setup()

    batch = next(iter(dm.train_dataloader()))
    print(batch["images"].shape)       # [B, 3, 224, 224]
    print(batch["caption_ids"].shape)  # [B, T]
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Robustness for occasional truncated JPEGs in large datasets.
ImageFile.LOAD_TRUNCATED_IMAGES = True


SPECIAL_TOKENS = {
    "pad": "<pad>",
    "start": "<start>",
    "end": "<end>",
    "unk": "<unk>",
}

# ImageNet normalization used by standard torchvision ResNet pretrained weights.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# Text preprocessing and vocabulary
# ============================================================

def simple_tokenize(text: str) -> List[str]:
    """Simple word-level tokenizer for classic LSTM caption baselines."""
    text = text.lower().strip()
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.split()


class Vocabulary:
    """Word-level vocabulary for classic LSTM captioning baselines."""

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
            if len(tokens) > 0 and tokens[-1] != SPECIAL_TOKENS["end"]:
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
    """Optional helper: write a flat CSV for quick inspection/debug."""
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
# ResNet image transforms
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
    """
    Shared preprocessing pipeline for torchvision ResNet-style backbones.

    Resize(int) keeps aspect ratio by resizing the shorter side. This avoids the
    distortion caused by directly resizing every image to (224, 224).
    """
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
    """Load an image as RGB PIL.Image, suitable for torchvision transforms."""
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
    """
    Convert normalized image tensor [3,H,W] back to numpy RGB [H,W,3] in [0,1].
    Useful for plt.imshow().
    """
    if image_tensor.ndim != 3:
        raise ValueError("image_tensor must have shape [3, H, W].")

    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)

    img = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    img = img * std_arr + mean_arr
    img = np.clip(img, 0.0, 1.0)
    return img


# ============================================================
# Dataset and DataLoader
# ============================================================

class CocoCaptionDataset(Dataset):
    """
    COCO captioning dataset.

    Each item returns one image and one caption.
    During training, one random caption is selected from the list of captions.
    During validation, the first caption is selected as input, while all captions
    are still returned for evaluation/reference.
    """

    def __init__(
        self,
        items: List[Dict[str, Any]],
        coco_root: str | Path,
        vocab: Vocabulary,
        image_transform: Callable[[Image.Image], torch.Tensor],
        max_caption_len: int = 30,
        training: bool = True,
    ):
        self.items = items
        self.coco_root = Path(coco_root)
        self.vocab = vocab
        self.image_transform = image_transform
        self.max_caption_len = int(max_caption_len)
        self.training = bool(training)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        image_path = self.coco_root / item["image_path"]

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


def coco_collate_fn(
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


class CocoCaptionDataModule:
    """Lightweight DataModule-like class without PyTorch Lightning dependency."""

    def __init__(
        self,
        coco_root: str | Path = "/content/coco2017",
        processed_dir: str | Path = "/content/coco2017/processed",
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
        check_image_files: bool = False,
        create_flat_csv: bool = True,
        pin_memory: bool = True,
    ):
        self.coco_root = Path(coco_root)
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

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.val_manifest_path = self.processed_dir / "val_images.jsonl"
        self.train_flat_csv_path = self.processed_dir / "train_captions_flat.csv"
        self.val_flat_csv_path = self.processed_dir / "val_captions_flat.csv"
        self.vocab_path = self.processed_dir / "vocab.json"

        self.vocab: Optional[Vocabulary] = None
        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None
        self.train_dataset: Optional[CocoCaptionDataset] = None
        self.val_dataset: Optional[CocoCaptionDataset] = None

    def prepare_data(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)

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

        if not self.vocab_path.exists():
            vocab = build_vocab_from_items(train_items, min_freq=self.min_freq)
            vocab.save(self.vocab_path)
            print(f"[OK] Built vocab: {vocab.vocab_size} tokens -> {self.vocab_path}")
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

        self.train_dataset = CocoCaptionDataset(
            items=self.train_items,
            coco_root=self.coco_root,
            vocab=self.vocab,
            image_transform=train_transform,
            max_caption_len=self.max_caption_len,
            training=True,
        )

        self.val_dataset = CocoCaptionDataset(
            items=self.val_items,
            coco_root=self.coco_root,
            vocab=self.vocab,
            image_transform=val_transform,
            max_caption_len=self.max_caption_len,
            training=False,
        )

        print(f"[OK] Train images: {len(self.train_dataset)}")
        print(f"[OK] Val images: {len(self.val_dataset)}")
        print(f"[OK] Vocab size: {self.vocab.vocab_size}")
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
            "collate_fn": partial(coco_collate_fn, pad_id=self.vocab.pad_id),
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
    "load_image_pil",
    "denormalize_image",
    "CocoCaptionDataset",
    "coco_collate_fn",
    "CocoCaptionDataModule",
]
