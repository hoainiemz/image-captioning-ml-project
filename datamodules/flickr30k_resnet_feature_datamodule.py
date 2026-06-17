from __future__ import annotations

import json
import random
import re
from collections import Counter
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


SPECIAL_TOKENS = {
    "pad": "<pad>",
    "start": "<start>",
    "end": "<end>",
    "unk": "<unk>",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 1. Vocab giống COCO/Flickr8k
# ============================================================

def simple_tokenize(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.split()


class Vocabulary:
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

        with path.open("w", encoding="utf-8") as f:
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
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)

        vocab = cls(min_freq=int(obj.get("min_freq", 5)))
        vocab.word2idx = {str(k): int(v) for k, v in obj["word2idx"].items()}
        vocab.idx2word = {int(k): str(v) for k, v in obj["idx2word"].items()}
        return vocab


# ============================================================
# 2. JSONL helpers
# ============================================================

def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    items: List[Dict[str, Any]] = []

    if not path.exists():
        return items

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    return items


def save_jsonl(items: List[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def clean_caption(text: str) -> str:
    text = str(text).strip()
    text = " ".join(text.split())
    return text


def normalize_flickr30k_item(item: Dict[str, Any], flickr30k_root: str | Path) -> Dict[str, Any]:
    """
    Chuẩn hóa record từ JSONL đã tạo:
        filename -> file_name
        image_path absolute hoặc relative đều dùng được
    """
    root = Path(flickr30k_root)

    file_name = item.get("file_name") or item.get("filename")
    if file_name is None:
        image_path = item.get("image_path")
        file_name = Path(str(image_path)).name

    image_path = Path(str(item["image_path"]))

    if image_path.is_absolute():
        abs_image_path = image_path
        try:
            rel_image_path = str(abs_image_path.relative_to(root)).replace("\\", "/")
        except ValueError:
            rel_image_path = str(abs_image_path)
    else:
        rel_image_path = str(image_path).replace("\\", "/")
        abs_image_path = root / rel_image_path

    captions = [clean_caption(x) for x in item.get("captions", []) if clean_caption(x)]

    image_id = item.get("image_id")
    if image_id is None:
        image_id = Path(str(file_name)).stem

    return {
        "image_id": image_id,
        "file_name": str(file_name),
        "image_path": rel_image_path,
        "abs_image_path": str(abs_image_path),
        "height": item.get("height"),
        "width": item.get("width"),
        "caption_ids": list(range(len(captions))),
        "captions": captions,
        "split": item.get("split", "unknown"),
        "dataset": "flickr30k",
    }


def load_flickr30k_split(
    flickr30k_root: str | Path,
    split: str,
    processed_dir: str | Path | None = None,
    check_files: bool = True,
) -> List[Dict[str, Any]]:
    root = Path(flickr30k_root)
    split = str(split).lower().strip()

    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of: train, val, test")

    # Ưu tiên manifest ở root; nếu không có thì tìm trong processed_dir.
    candidates = [root / f"{split}.jsonl"]
    if processed_dir is not None:
        candidates.append(Path(processed_dir) / f"{split}_images.jsonl")
        candidates.append(Path(processed_dir) / f"{split}.jsonl")

    jsonl_path = None
    for p in candidates:
        if p.exists():
            jsonl_path = p
            break

    if jsonl_path is None:
        raise FileNotFoundError(
            "Cannot find Flickr30k split JSONL. Tried:\n"
            + "\n".join(str(x) for x in candidates)
        )

    raw_items = load_jsonl(jsonl_path)
    items = [normalize_flickr30k_item(x, root) for x in raw_items]

    if check_files:
        before = len(items)
        items = [x for x in items if Path(x["abs_image_path"]).exists()]
        missing = before - len(items)
        if missing:
            print(f"[WARN] {split}: missing image files skipped = {missing}")

    print(f"[OK] Loaded Flickr30k {split}: {len(items)} images from {jsonl_path}")
    return items


def build_vocab_from_items(items: List[Dict[str, Any]], min_freq: int = 5) -> Vocabulary:
    all_captions: List[str] = []
    for item in items:
        all_captions.extend(item.get("captions", []))

    vocab = Vocabulary(min_freq=min_freq)
    vocab.build(all_captions)
    return vocab


def prepare_flickr30k_processed(
    flickr30k_root: str | Path,
    processed_dir: str | Path,
    min_freq: int = 5,
    check_files: bool = True,
    force_rebuild: bool = False,
) -> None:
    root = Path(flickr30k_root)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        out_path = processed_dir / f"{split}_images.jsonl"

        if out_path.exists() and not force_rebuild:
            print(f"[OK] Found {split} manifest: {out_path}")
            continue

        items = load_flickr30k_split(
            flickr30k_root=root,
            split=split,
            processed_dir=processed_dir,
            check_files=check_files,
        )
        save_jsonl(items, out_path)
        print(f"[OK] Saved {split} manifest -> {out_path}")

    vocab_path = processed_dir / "vocab.json"
    if not vocab_path.exists() or force_rebuild:
        train_items = load_jsonl(processed_dir / "train_images.jsonl")
        vocab = build_vocab_from_items(train_items, min_freq=min_freq)
        vocab.save(vocab_path)
        print(f"[OK] Built Flickr30k vocab: {vocab.vocab_size} -> {vocab_path}")
    else:
        print(f"[OK] Found vocab: {vocab_path}")


# ============================================================
# 3. ResNet feature extraction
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
    backbone_name = str(backbone_name).lower().strip()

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


class Flickr30kImageFeatureExtractionDataset(Dataset):
    def __init__(
        self,
        items: List[Dict[str, Any]],
        transform: transforms.Compose,
    ):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        image_path = Path(item["abs_image_path"])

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


@torch.no_grad()
def extract_resnet_features_for_items(
    items: List[Dict[str, Any]],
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

    model, feature_dim = build_resnet_feature_extractor(backbone_name)
    model.to(device)
    model.eval()

    if len(items) == 0:
        obj = {
            "features": torch.empty(0, feature_dim, dtype=torch.float32),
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
        return obj

    dataset = Flickr30kImageFeatureExtractionDataset(items, transform)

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

    print(f"[INFO] Extracting {backbone_name} features for {len(items)} Flickr30k images on {device}")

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
# 4. Caption feature dataset
# ============================================================

class Flickr30kCaptionFeatureDataset(Dataset):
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
            "image_path": item["image_path"],
        }


def flickr30k_feature_collate_fn(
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
        "image_paths": [x["image_path"] for x in batch],
    }


class Flickr30kResNetFeatureDataModule:
    def __init__(
        self,
        flickr30k_root: str | Path = "/content/flickr30k",
        processed_dir: str | Path = "/content/flickr30k/processed",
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
        self.flickr30k_root = Path(flickr30k_root)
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
        if self.eval_split not in {"val", "test"}:
            raise ValueError("eval_split must be one of: val, test")

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.eval_manifest_path = self.processed_dir / f"{self.eval_split}_images.jsonl"
        self.val_manifest_path = self.eval_manifest_path

        self.vocab_path = (
            Path(vocab_path)
            if vocab_path is not None
            else self.processed_dir / "vocab.json"
        )
        self.uses_external_vocab = vocab_path is not None

        self.vocab: Optional[Vocabulary] = None
        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None

        self.train_features: Optional[torch.Tensor] = None
        self.val_features: Optional[torch.Tensor] = None
        self.feature_dim: Optional[int] = None

        self.train_dataset: Optional[Flickr30kCaptionFeatureDataset] = None
        self.val_dataset: Optional[Flickr30kCaptionFeatureDataset] = None

    def prepare_data(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        prepare_flickr30k_processed(
            flickr30k_root=self.flickr30k_root,
            processed_dir=self.processed_dir,
            min_freq=self.min_freq,
            check_files=self.check_image_files,
            force_rebuild=False,
        )

        if self.uses_external_vocab:
            if not self.vocab_path.exists():
                raise FileNotFoundError(f"External vocab_path not found: {self.vocab_path}")
            print(f"[OK] Using external vocab: {self.vocab_path}")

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
                f"Cached {split} Flickr30k features do not match current items. "
                f"Delete cache file and run setup() again: {feature_path}"
            )

        return obj

    def setup(self) -> None:
        if not self.train_manifest_path.exists() or not self.eval_manifest_path.exists():
            self.prepare_data()

        self.train_items = load_jsonl(self.train_manifest_path)
        self.val_items = load_jsonl(self.eval_manifest_path)

        self.vocab = Vocabulary.load(self.vocab_path)

        train_obj = self._load_or_extract_features("train", self.train_items)
        self.train_features = train_obj["features"].float()
        self.feature_dim = int(train_obj["feature_dim"])

        self.train_dataset = Flickr30kCaptionFeatureDataset(
            items=self.train_items,
            features=self.train_features,
            vocab=self.vocab,
            max_caption_len=self.max_caption_len,
            training=True,
        )

        val_obj = self._load_or_extract_features(self.eval_split, self.val_items)
        self.val_features = val_obj["features"].float()

        val_feature_dim = int(val_obj["feature_dim"])
        if val_feature_dim != self.feature_dim:
            raise RuntimeError("Train and eval feature dimensions do not match.")

        self.val_dataset = Flickr30kCaptionFeatureDataset(
            items=self.val_items,
            features=self.val_features,
            vocab=self.vocab,
            max_caption_len=self.max_caption_len,
            training=False,
        )

        print(f"[OK] Flickr30k train images/features: {len(self.train_dataset)}")
        print(f"[OK] Flickr30k {self.eval_split} images/features: {len(self.val_dataset)}")
        print(f"[OK] Feature dim: {self.feature_dim}")
        print(f"[OK] Vocab size: {self.vocab.vocab_size}")
        print(f"[OK] Vocab path: {self.vocab_path}")

    def _loader_kwargs(self, train: bool) -> Dict[str, Any]:
        if self.vocab is None:
            raise RuntimeError("Call setup() before creating dataloaders.")

        kwargs = {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle_train if train else False,
            "num_workers": self.num_workers,
            "pin_memory": True,
            "collate_fn": lambda batch: flickr30k_feature_collate_fn(
                batch,
                pad_id=self.vocab.pad_id,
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
    "SPECIAL_TOKENS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "simple_tokenize",
    "Vocabulary",
    "load_jsonl",
    "save_jsonl",
    "clean_caption",
    "prepare_flickr30k_processed",
    "load_flickr30k_split",
    "build_vocab_from_items",
    "build_resnet_image_transform",
    "build_resnet_feature_extractor",
    "extract_resnet_features_for_items",
    "Flickr30kImageFeatureExtractionDataset",
    "Flickr30kCaptionFeatureDataset",
    "flickr30k_feature_collate_fn",
    "Flickr30kResNetFeatureDataModule",
]