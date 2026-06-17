"""
flickr8k_resnet_feature_datamodule.py

Feature-based DataModule for Flickr8k image captioning.

Purpose:
    Extract frozen ResNet features once, save them to disk, then evaluate/train
    LSTM-style caption models using the same API as coco_resnet_feature_datamodule.py.

Important for cross-dataset evaluation:
    If you evaluate COCO-trained checkpoints on Flickr8k, pass the COCO vocab path:
        vocab_path="/content/coco2017/processed/vocab.json"

Expected Kaggle-like structure:
    /content/flickr8k/
    ├── Images/
    └── captions.txt

Also supports original Flickr8k text layout:
    /content/flickr8k/
    ├── Flickr8k_Dataset/
    ├── Flickr8k.token.txt
    ├── Flickr_8k.trainImages.txt
    ├── Flickr_8k.devImages.txt
    └── Flickr_8k.testImages.txt
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image, ImageFile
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

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ============================================================
# 0. Defaults
# ============================================================

SPECIAL_TOKENS = {
    "pad": "<pad>",
    "start": "<start>",
    "end": "<end>",
    "unk": "<unk>",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 1. Text preprocessing and vocabulary
# ============================================================

def simple_tokenize(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.split()


class Vocabulary:
    """Word-level vocabulary, same behavior as COCO feature datamodule."""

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
# 2. Generic file helpers
# ============================================================

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    items: List[Dict[str, Any]] = []

    if not path.exists():
        return items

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


def clean_caption(text: str) -> str:
    text = str(text).strip()

    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()

    text = " ".join(text.split())
    return text


# ============================================================
# 3. Flickr8k discovery and parsing
# ============================================================

def find_images_dir(flickr8k_root: str | Path) -> Path:
    root = Path(flickr8k_root)

    candidates = [
        root / "Images",
        root / "images",
        root / "Flickr8k_Dataset",
        root / "Flicker8k_Dataset",
        root / "Flickr8k" / "Images",
        root / "flickr8k" / "Images",
    ]

    for p in candidates:
        if p.exists() and p.is_dir():
            return p

    raise FileNotFoundError(
        "Cannot find Flickr8k image folder. Tried:\n"
        + "\n".join(str(x) for x in candidates)
    )


def find_caption_file(flickr8k_root: str | Path) -> Path:
    root = Path(flickr8k_root)

    candidates = [
        root / "captions.txt",
        root / "Flickr8k.token.txt",
        root / "Flickr8k_text" / "captions.txt",
        root / "Flickr8k_text" / "Flickr8k.token.txt",
        root / "flickr8k" / "captions.txt",
    ]

    for p in candidates:
        if p.exists() and p.is_file():
            return p

    raise FileNotFoundError(
        "Cannot find Flickr8k captions file. Tried:\n"
        + "\n".join(str(x) for x in candidates)
    )


def find_split_file(flickr8k_root: str | Path, split: str) -> Optional[Path]:
    root = Path(flickr8k_root)
    split = split.lower().strip()

    candidates_by_split = {
        "train": [
            root / "Flickr_8k.trainImages.txt",
            root / "Flickr8k_text" / "Flickr_8k.trainImages.txt",
            root / "trainImages.txt",
            root / "train_images.txt",
            root / "train.txt",
        ],
        "val": [
            root / "Flickr_8k.devImages.txt",
            root / "Flickr_8k.valImages.txt",
            root / "Flickr8k_text" / "Flickr_8k.devImages.txt",
            root / "devImages.txt",
            root / "valImages.txt",
            root / "dev_images.txt",
            root / "val_images.txt",
            root / "dev.txt",
            root / "val.txt",
        ],
        "test": [
            root / "Flickr_8k.testImages.txt",
            root / "Flickr8k_text" / "Flickr_8k.testImages.txt",
            root / "testImages.txt",
            root / "test_images.txt",
            root / "test.txt",
        ],
    }

    for p in candidates_by_split[split]:
        if p.exists() and p.is_file():
            return p

    return None


def collect_image_files(images_dir: str | Path) -> List[str]:
    images_dir = Path(images_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    return sorted([p.name for p in images_dir.iterdir() if p.suffix.lower() in exts])


def load_flickr8k_captions(caption_file: str | Path) -> Dict[str, List[str]]:
    """
    Supports:
    1. Kaggle captions.txt:
       image,caption

    2. Original Flickr8k.token.txt:
       1000268201_693b08cb0e.jpg#0\\tA child ...
    """
    caption_file = Path(caption_file)
    captions_by_file: Dict[str, List[str]] = defaultdict(list)

    with open(caption_file, "r", encoding="utf-8-sig", newline="") as f:
        first_line = f.readline()

    first_lower = first_line.strip().lower()

    if first_lower.startswith("image,caption") or first_lower.startswith("filename,caption"):
        with open(caption_file, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:
                file_name = (
                    row.get("image")
                    or row.get("filename")
                    or row.get("file_name")
                    or row.get("img")
                )
                caption = row.get("caption") or row.get("comment") or row.get("text")

                if file_name is None or caption is None:
                    continue

                file_name = Path(str(file_name).strip()).name
                caption = clean_caption(caption)

                if file_name and caption:
                    captions_by_file[file_name].append(caption)

        return dict(captions_by_file)

    with open(caption_file, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if "\t" in line:
                left, caption = line.split("\t", 1)
            elif "," in line:
                left, caption = line.split(",", 1)
            else:
                continue

            file_name = left.split("#", 1)[0]
            file_name = Path(file_name.strip()).name
            caption = clean_caption(caption)

            if file_name and caption:
                captions_by_file[file_name].append(caption)

    return dict(captions_by_file)


def load_split_file(split_file: str | Path) -> List[str]:
    split_file = Path(split_file)
    file_names: List[str] = []

    with open(split_file, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if "," in line:
                line = line.split(",", 1)[0]

            file_names.append(Path(line).name)

    return file_names


# ============================================================
# 4. Manifest building
# ============================================================

def make_relative_image_path(
    image_abs_path: str | Path,
    flickr8k_root: str | Path,
    images_dir: str | Path,
) -> str:
    image_abs_path = Path(image_abs_path)
    flickr8k_root = Path(flickr8k_root)
    images_dir = Path(images_dir)

    try:
        rel = image_abs_path.relative_to(flickr8k_root)
    except ValueError:
        rel = Path(images_dir.name) / image_abs_path.name

    return str(rel).replace("\\", "/")


def build_flickr8k_manifest_items(
    flickr8k_root: str | Path,
    file_names: List[str],
    split: str,
    captions_by_file: Dict[str, List[str]],
    global_id_by_file: Dict[str, int],
    check_files: bool = True,
) -> List[Dict[str, Any]]:
    flickr8k_root = Path(flickr8k_root)
    images_dir = find_images_dir(flickr8k_root)

    items: List[Dict[str, Any]] = []
    missing_images = 0
    missing_captions = 0

    for file_name in file_names:
        file_name = Path(file_name).name
        image_abs_path = images_dir / file_name

        if check_files and not image_abs_path.exists():
            missing_images += 1
            continue

        captions = captions_by_file.get(file_name, [])
        captions = [clean_caption(x) for x in captions if clean_caption(x)]

        if len(captions) == 0:
            missing_captions += 1
            continue

        image_path = make_relative_image_path(
            image_abs_path=image_abs_path,
            flickr8k_root=flickr8k_root,
            images_dir=images_dir,
        )

        items.append(
            {
                "image_id": int(global_id_by_file[file_name]),
                "file_name": file_name,
                "image_path": image_path,
                "height": None,
                "width": None,
                "caption_ids": list(range(len(captions))),
                "captions": captions,
                "split": split,
                "dataset": "flickr8k",
            }
        )

    print(f"[OK] Built Flickr8k {split} manifest: {len(items)} images")
    if missing_images:
        print(f"[WARN] {split}: missing images skipped = {missing_images}")
    if missing_captions:
        print(f"[WARN] {split}: missing captions skipped = {missing_captions}")

    return items


def build_flat_caption_csv(
    manifest_items: List[Dict[str, Any]],
    output_path: str | Path,
) -> None:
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
                "dataset",
            ],
        )
        writer.writeheader()

        for item in manifest_items:
            captions = item.get("captions", [])
            for caption_id, caption in enumerate(captions):
                writer.writerow(
                    {
                        "image_id": item["image_id"],
                        "file_name": item["file_name"],
                        "image_path": item["image_path"],
                        "caption_id": caption_id,
                        "caption": caption,
                        "split": item["split"],
                        "dataset": item.get("dataset", "flickr8k"),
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


def build_flickr8k_manifests(
    flickr8k_root: str | Path,
    processed_dir: str | Path,
    check_files: bool = True,
    create_flat_csv: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    flickr8k_root = Path(flickr8k_root)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    images_dir = find_images_dir(flickr8k_root)
    caption_file = find_caption_file(flickr8k_root)

    print(f"[INFO] Flickr8k root : {flickr8k_root}")
    print(f"[INFO] Images dir    : {images_dir}")
    print(f"[INFO] Caption file  : {caption_file}")
    print(f"[INFO] Processed dir : {processed_dir}")

    captions_by_file = load_flickr8k_captions(caption_file)
    image_files = collect_image_files(images_dir)

    matched_files = sorted(set(image_files).intersection(captions_by_file.keys()))
    global_id_by_file = {file_name: idx for idx, file_name in enumerate(matched_files)}

    print(f"[INFO] Image files    : {len(image_files)}")
    print(f"[INFO] Captioned files: {len(captions_by_file)}")
    print(f"[INFO] Matched files  : {len(matched_files)}")

    split_paths = {
        "train": find_split_file(flickr8k_root, "train"),
        "val": find_split_file(flickr8k_root, "val"),
        "test": find_split_file(flickr8k_root, "test"),
    }

    has_split_files = any(p is not None for p in split_paths.values())

    split_to_files: Dict[str, List[str]] = {}

    if has_split_files:
        for split, path in split_paths.items():
            if path is None:
                split_to_files[split] = []
                print(f"[WARN] No split file found for split={split}")
                continue

            files = load_split_file(path)
            files = [x for x in files if x in global_id_by_file]
            split_to_files[split] = files

            print(f"[INFO] Split={split}: {len(files)} matched files from {path}")
    else:
        # Kaggle adityajn105/flickr8k usually has no official split files.
        # For cross-dataset evaluation, put all matched images into val/test.
        split_to_files = {
            "train": [],
            "val": matched_files,
            "test": matched_files,
        }
        print("[WARN] No official split files found.")
        print("[WARN] Writing all matched images to val and test; train is empty.")

    split_to_items: Dict[str, List[Dict[str, Any]]] = {}

    for split in ["train", "val", "test"]:
        files = split_to_files.get(split, [])

        items = build_flickr8k_manifest_items(
            flickr8k_root=flickr8k_root,
            file_names=files,
            split=split,
            captions_by_file=captions_by_file,
            global_id_by_file=global_id_by_file,
            check_files=check_files,
        )

        split_to_items[split] = items

        jsonl_path = processed_dir / f"{split}_images.jsonl"
        save_jsonl(items, jsonl_path)
        print(f"[OK] Saved {split} manifest -> {jsonl_path}")

        if create_flat_csv:
            csv_path = processed_dir / f"{split}_captions_flat.csv"
            build_flat_caption_csv(items, csv_path)

    all_items = build_flickr8k_manifest_items(
        flickr8k_root=flickr8k_root,
        file_names=matched_files,
        split="all",
        captions_by_file=captions_by_file,
        global_id_by_file=global_id_by_file,
        check_files=check_files,
    )

    save_jsonl(all_items, processed_dir / "all_images.jsonl")
    if create_flat_csv:
        build_flat_caption_csv(all_items, processed_dir / "all_captions_flat.csv")

    print(f"[OK] Saved all manifest -> {processed_dir / 'all_images.jsonl'}")

    return split_to_items


# ============================================================
# 5. ResNet feature extraction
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
    tfms: List[Any] = [
        transforms.Resize(int(resize_size)),
        transforms.CenterCrop(int(image_size)),
        transforms.ToTensor(),
    ]

    if normalize:
        tfms.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    return transforms.Compose(tfms)


def build_resnet_feature_extractor(backbone_name: str = "resnet50") -> Tuple[nn.Module, int]:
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


class Flickr8kImageFeatureExtractionDataset(Dataset):
    def __init__(
        self,
        items: List[Dict[str, Any]],
        flickr8k_root: str | Path,
        transform: transforms.Compose,
    ):
        self.items = items
        self.flickr8k_root = Path(flickr8k_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        image_path = self.flickr8k_root / item["image_path"]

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
    flickr8k_root: str | Path,
    output_path: str | Path,
    backbone_name: str = "resnet50",
    resize_size: int = 256,
    image_size: int = 224,
    normalize: bool = True,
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

    transform = build_resnet_image_transform(
        resize_size=resize_size,
        image_size=image_size,
        normalize=normalize,
    )

    model, feature_dim = build_resnet_feature_extractor(backbone_name=backbone_name)
    model.to(device)
    model.eval()

    if len(items) == 0:
        features = torch.empty(0, feature_dim, dtype=torch.float32)
        obj = {
            "features": features,
            "image_ids": [],
            "file_names": [],
            "feature_dim": feature_dim,
            "config": {
                "backbone_name": backbone_name,
                "resize_size": int(resize_size),
                "image_size": int(image_size),
                "normalize": bool(normalize),
                "num_items": 0,
            },
        }

        torch.save(obj, output_path)
        print(f"[OK] Saved empty features: {tuple(features.shape)} -> {output_path}")
        return obj

    dataset = Flickr8kImageFeatureExtractionDataset(
        items=items,
        flickr8k_root=flickr8k_root,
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

    features_list: List[torch.Tensor] = []
    image_ids: List[Any] = []
    file_names: List[str] = []

    print(f"[INFO] Extracting {backbone_name} features for {len(items)} Flickr8k images on {device}")

    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            images = batch["images"].to(device, non_blocking=True)
            features = model(images).detach().cpu().float()

            features_list.append(features)
            image_ids.extend(batch["image_ids"])
            file_names.extend(batch["file_names"])

            if step == 1 or step % 20 == 0 or step == len(loader):
                done = min(step * int(batch_size), len(items))
                print(f"[INFO] Extracted {done}/{len(items)} images")

    features = torch.cat(features_list, dim=0)

    obj = {
        "features": features,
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
# 6. Feature dataset and collate
# ============================================================

class Flickr8kCaptionFeatureDataset(Dataset):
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


def flickr8k_feature_collate_fn(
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


# ============================================================
# 7. DataModule
# ============================================================

class Flickr8kResNetFeatureDataModule:
    """
    API-compatible with CocoResNetFeatureDataModule as much as possible.

    Key difference:
        - flickr8k_root replaces coco_root.
        - vocab_path can point to COCO vocab for COCO-trained checkpoint eval.
        - eval_split controls which Flickr8k split is returned by val_dataloader().
    """

    def __init__(
        self,
        flickr8k_root: str | Path = "/content/flickr8k",
        processed_dir: str | Path = "/content/flickr8k/processed",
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
        check_image_files: bool = True,
        device: str | torch.device | None = None,
        vocab_path: str | Path | None = None,
        eval_split: str = "test",
    ):
        self.flickr8k_root = Path(flickr8k_root)
        self.processed_dir = Path(processed_dir)
        self.features_dir = (
            Path(features_dir)
            if features_dir is not None
            else self.processed_dir / "resnet_features"
        )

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

        self.eval_split = str(eval_split).lower().strip()
        if self.eval_split not in {"val", "test", "all"}:
            raise ValueError("eval_split must be one of: 'val', 'test', 'all'.")

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.eval_manifest_path = self.processed_dir / f"{self.eval_split}_images.jsonl"

        # Keep old-style names too.
        self.val_manifest_path = self.eval_manifest_path

        self.train_flat_csv_path = self.processed_dir / "train_captions_flat.csv"
        self.val_flat_csv_path = self.processed_dir / f"{self.eval_split}_captions_flat.csv"

        self.vocab_path = Path(vocab_path) if vocab_path is not None else self.processed_dir / "vocab.json"
        self.uses_external_vocab = vocab_path is not None

        self.vocab: Optional[Vocabulary] = None
        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None

        self.train_features: Optional[torch.Tensor] = None
        self.val_features: Optional[torch.Tensor] = None
        self.feature_dim: Optional[int] = None

        self.train_dataset: Optional[Flickr8kCaptionFeatureDataset] = None
        self.val_dataset: Optional[Flickr8kCaptionFeatureDataset] = None

    def prepare_data(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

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
                create_flat_csv=True,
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

            # If Kaggle dataset has no train split, build fallback vocab from all images.
            if len(train_items) == 0:
                train_items = load_jsonl(self.processed_dir / "all_images.jsonl")
                print("[WARN] Train split is empty. Building Flickr8k vocab from all images.")

            vocab = build_vocab_from_items(train_items, min_freq=self.min_freq)
            vocab.save(self.vocab_path)
            print(f"[OK] Built Flickr8k vocab: {vocab.vocab_size} tokens -> {self.vocab_path}")
        else:
            print(f"[OK] Found vocab: {self.vocab_path}")

    def _cache_path(self, split: str, num_items: int) -> Path:
        norm_tag = "norm"
        filename = (
            f"{split}_{self.backbone_name}_default_"
            f"r{self.resize_size}_c{self.image_size}_{norm_tag}_n{num_items}.pt"
        )
        return self.features_dir / filename

    def _load_or_extract_features(
        self,
        split: str,
        items: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        feature_path = self._cache_path(split=split, num_items=len(items))

        if feature_path.exists():
            print(f"[OK] Loading cached {split} features: {feature_path}")
            obj = torch.load(feature_path, map_location="cpu")
        else:
            obj = extract_resnet_features_for_items(
                items=items,
                flickr8k_root=self.flickr8k_root,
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
                f"Cached {split} Flickr8k features do not match current items. "
                f"Delete cache file and run setup() again: {feature_path}"
            )

        return obj

    def setup(self) -> None:
        self.train_items = load_jsonl(self.train_manifest_path)
        self.val_items = load_jsonl(self.eval_manifest_path)

        if not self.eval_manifest_path.exists():
            raise FileNotFoundError(f"Eval manifest not found: {self.eval_manifest_path}")

        self.vocab = Vocabulary.load(self.vocab_path)

        # Train may be empty for Kaggle Flickr8k if no official split file exists.
        if len(self.train_items) > 0:
            train_obj = self._load_or_extract_features("train", self.train_items)
            self.train_features = train_obj["features"].float()
            self.feature_dim = int(train_obj["feature_dim"])

            self.train_dataset = Flickr8kCaptionFeatureDataset(
                items=self.train_items,
                features=self.train_features,
                vocab=self.vocab,
                max_caption_len=self.max_caption_len,
                training=True,
            )
        else:
            self.train_features = None
            self.train_dataset = None
            print("[WARN] Flickr8k train split is empty. train_dataloader() will be unavailable.")

        val_obj = self._load_or_extract_features(self.eval_split, self.val_items)
        self.val_features = val_obj["features"].float()

        val_feature_dim = int(val_obj["feature_dim"])
        if self.feature_dim is None:
            self.feature_dim = val_feature_dim
        elif val_feature_dim != self.feature_dim:
            raise RuntimeError("Train and eval feature dimensions do not match.")

        self.val_dataset = Flickr8kCaptionFeatureDataset(
            items=self.val_items,
            features=self.val_features,
            vocab=self.vocab,
            max_caption_len=self.max_caption_len,
            training=False,
        )

        print(f"[OK] Flickr8k train images/features: {0 if self.train_dataset is None else len(self.train_dataset)}")
        print(f"[OK] Flickr8k {self.eval_split} images/features: {len(self.val_dataset)}")
        print(f"[OK] Feature dim: {self.feature_dim}")
        print(f"[OK] Vocab size: {self.vocab.vocab_size}")
        print(f"[OK] Vocab path: {self.vocab_path}")

    def _loader_kwargs(self, train: bool) -> Dict[str, Any]:
        if self.vocab is None:
            raise RuntimeError("Call setup() before creating dataloaders.")

        kwargs: Dict[str, Any] = {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle_train if train else False,
            "num_workers": self.num_workers,
            "pin_memory": True,
            "collate_fn": lambda batch: flickr8k_feature_collate_fn(batch, self.vocab.pad_id),
        }

        if self.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2

        return kwargs

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError(
                "Flickr8k train_dataset is empty/unavailable. "
                "For cross-dataset evaluation, use val_dataloader()."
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
    "clean_caption",
    "find_images_dir",
    "find_caption_file",
    "find_split_file",
    "collect_image_files",
    "load_flickr8k_captions",
    "load_split_file",
    "build_flickr8k_manifest_items",
    "build_flat_caption_csv",
    "build_vocab_from_items",
    "build_flickr8k_manifests",
    "build_resnet_image_transform",
    "build_resnet_feature_extractor",
    "extract_resnet_features_for_items",
    "Flickr8kImageFeatureExtractionDataset",
    "Flickr8kCaptionFeatureDataset",
    "flickr8k_feature_collate_fn",
    "Flickr8kResNetFeatureDataModule",
]