"""
flickr8k_qwen3vl_embedding_feature_datamodule.py

Feature-based DataModule for Flickr8k test/eval with Qwen/Qwen3-VL-Embedding-2B
or another SentenceTransformer-compatible multimodal embedding model.

Why this file exists
--------------------
Your repo already has:
    - flickr8k_resnet_feature_datamodule.py
    - flickr8k_clip_feature_datamodule.py
    - flickr30k_qwen3vl_embedding_feature_datamodule.py

This module fills the missing Flickr8k Qwen embedding path and keeps the batch API
compatible with ClipCap-style trainers/evaluators:
    - qwen3vl_features: [B, D]
    - vlm_features:     [B, D]
    - clip_features:    [B, D]  # compatibility alias for old ClipCap code
    - caption_ids: GPT-2 token ids
    - caption_attention_mask
    - all_captions / image_ids / file_names / image_paths

Important
---------
Existing ClipCap checkpoints trained with CLIP ViT-B/32 features are not directly
compatible with Qwen features because feature dim changes, normally 512 -> 2048.
For a Qwen-feature ClipCap ablation, initialize/train a new mapper with:
    clip_dim = dm.feature_dim

Expected Flickr8k layouts supported by the existing repo helper:
    /content/flickr8k/
    ├── Images/
    └── captions.txt

or original Flickr8k layout:
    /content/flickr8k/
    ├── Flickr8k_Dataset/
    ├── Flickr8k.token.txt
    ├── Flickr_8k.trainImages.txt
    ├── Flickr_8k.devImages.txt
    └── Flickr_8k.testImages.txt

Typical test-only usage
-----------------------
    from datamodules.flickr8k_qwen3vl_embedding_feature_datamodule import (
        Flickr8kQwen3VLEmbeddingFeatureDataModule,
    )

    dm = Flickr8kQwen3VLEmbeddingFeatureDataModule(
        flickr8k_root="/content/flickr8k",
        processed_dir="/content/flickr8k/processed",
        model_name="Qwen/Qwen3-VL-Embedding-2B",
        batch_size=32,
        feature_batch_size=2,
        num_workers=0,
        eval_split="test",
        cache_dtype="float16",
        normalize_features=True,
        train_sample_size=0,   # test-only: skip train feature extraction
        val_sample_size=64,    # debug first; set None for full test
    )

    dm.prepare_data()
    dm.setup()

    batch = next(iter(dm.test_dataloader()))
    print(batch["clip_features"].shape)
    print(batch["caption_ids"].shape)
    print(dm.feature_dim)

Install on Colab
----------------
    pip install -U sentence-transformers transformers qwen-vl-utils accelerate pillow
"""

from __future__ import annotations

import random
import re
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
        "pip install -U sentence-transformers transformers qwen-vl-utils accelerate pillow"
    ) from exc

try:
    from transformers import GPT2Tokenizer
except ImportError as exc:
    raise ImportError(
        "This datamodule requires transformers. Install with: pip install -U transformers"
    ) from exc

from datamodules.flickr8k_resnet_feature_datamodule import (
    build_flickr8k_manifests,
    clean_caption,
    load_jsonl,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ============================================================
# 1. Generic helpers
# ============================================================


def safe_model_name(model_name: str) -> str:
    """Convert a Hugging Face model name into a cache-file-safe tag."""
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(model_name).strip())


def load_image_pil(image_path: str | Path) -> Image.Image:
    """Load one image as RGB PIL.Image. Used only for image_input_format='pil'."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        return img.convert("RGB")


def cast_cache_dtype(features: torch.Tensor, cache_dtype: str) -> torch.Tensor:
    """Cast cached feature tensor to reduce disk/RAM usage."""
    cache_dtype = str(cache_dtype).lower().strip()

    if cache_dtype in {"float16", "fp16", "half"}:
        return features.half()
    if cache_dtype in {"bfloat16", "bf16"}:
        return features.bfloat16()
    if cache_dtype in {"float32", "fp32", "float"}:
        return features.float()

    raise ValueError("cache_dtype must be one of: 'float32', 'float16', 'bfloat16'.")


def resolve_image_path(item: Dict[str, Any], flickr8k_root: str | Path) -> Path:
    """
    Resolve image path robustly from Flickr8k manifests.

    Existing repo manifests normally store image_path relative to flickr8k_root,
    e.g. "Images/xxx.jpg". This helper also accepts abs_image_path if present.
    """
    root = Path(flickr8k_root)

    if item.get("abs_image_path"):
        path = Path(str(item["abs_image_path"]))
        if path.exists():
            return path

    image_path = Path(str(item.get("image_path", "")))
    if image_path.is_absolute():
        return image_path

    if str(image_path):
        candidate = root / image_path
        if candidate.exists():
            return candidate

    # Fallbacks for common Flickr8k layouts.
    file_name = str(item.get("file_name", ""))
    candidates = [
        root / "Images" / file_name,
        root / "Flickr8k_Dataset" / file_name,
        root / "Flicker8k_Dataset" / file_name,  # common typo in some mirrors
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Return the most likely path; caller will raise a helpful FileNotFoundError.
    return root / image_path


# ============================================================
# 2. GPT-2 tokenizer for ClipCap-style decoder
# ============================================================


def build_gpt2_tokenizer(tokenizer_name: str = "gpt2") -> GPT2Tokenizer:
    tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name)

    # GPT-2 has no pad token by default. EOS-as-PAD is the common practical fix.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


# ============================================================
# 3. Qwen embedding extraction
# ============================================================


class Flickr8kImageQwen3VLExtractionDataset(Dataset):
    """Returns model inputs for frozen Qwen embedding extraction."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        flickr8k_root: str | Path,
        image_input_format: str = "dict_path",
    ):
        self.items = items
        self.flickr8k_root = Path(flickr8k_root)
        self.image_input_format = str(image_input_format).lower().strip()

        allowed = {"dict_path", "dict_file_uri", "path", "file_uri", "pil"}
        if self.image_input_format not in allowed:
            raise ValueError(f"image_input_format must be one of: {sorted(allowed)}")

    def __len__(self) -> int:
        return len(self.items)

    def _image_path(self, item: Dict[str, Any]) -> Path:
        image_path = resolve_image_path(item=item, flickr8k_root=self.flickr8k_root)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        return image_path

    def _to_model_input(self, image_path: Path) -> Any:
        resolved = str(image_path.resolve())

        # The Qwen3-VL-Embedding model card examples commonly use dict inputs.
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
            "image_path": item.get("image_path", str(image_path)),
            "abs_image_path": str(image_path),
        }


def qwen3vl_extraction_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "model_inputs": [x["model_input"] for x in batch],
        "image_ids": [x["image_id"] for x in batch],
        "file_names": [x["file_name"] for x in batch],
        "image_paths": [x.get("image_path", "") for x in batch],
        "abs_image_paths": [x.get("abs_image_path", "") for x in batch],
    }


def _build_sentence_transformer(
    model_name: str,
    device: str | torch.device | None,
    model_kwargs: Optional[Dict[str, Any]],
) -> SentenceTransformer:
    """
    Build SentenceTransformer robustly across sentence-transformers versions.

    Newer versions support model_kwargs. Older versions may reject some kwargs, so
    we progressively fall back while keeping the module usable.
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
    """Encode one batch and return a CPU float tensor [B, D]."""
    encode_kwargs: Dict[str, Any] = {
        "batch_size": max(1, len(inputs)),
        "convert_to_tensor": True,
        "normalize_embeddings": bool(normalize_embeddings),
        "show_progress_bar": False,
    }

    if prompt is not None:
        encode_kwargs["prompt"] = str(prompt)

    try:
        embeddings = model.encode(inputs, **encode_kwargs)
    except TypeError:
        # Older sentence-transformers versions may not accept prompt.
        encode_kwargs.pop("prompt", None)
        embeddings = model.encode(inputs, **encode_kwargs)

    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected embeddings [B,D], got shape={tuple(embeddings.shape)}")

    return embeddings.detach().cpu().float()


def extract_qwen3vl_embedding_features_for_items(
    items: List[Dict[str, Any]],
    flickr8k_root: str | Path,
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
    Extract frozen Qwen image embeddings and save a .pt cache file.

    Notes:
        - Qwen3-VL-Embedding-2B normally returns 2048-d vectors.
        - For T4/L4, start with batch_size=1 or 2.
        - For A100/H100, try batch_size=4 or 8 after the debug pass.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    if model_kwargs is None:
        # Safe default. If your stack supports it, you can pass:
        # model_kwargs={"torch_dtype": "auto", "device_map": "auto"}
        model_kwargs = {"torch_dtype": "auto"}

    print(f"[INFO] Loading Qwen embedding model: {model_name}")
    print(
        f"[INFO] Device: {device}; image_input_format={image_input_format}; "
        f"cache_dtype={cache_dtype}; normalize={normalize_features}"
    )

    model = _build_sentence_transformer(
        model_name=model_name,
        device=device,
        model_kwargs=model_kwargs,
    )

    dataset = Flickr8kImageQwen3VLExtractionDataset(
        items=items,
        flickr8k_root=flickr8k_root,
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
    image_paths: List[str] = []
    abs_image_paths: List[str] = []

    print(f"[INFO] Extracting Qwen embeddings for {len(items)} Flickr8k images")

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
        image_paths.extend(batch["image_paths"])
        abs_image_paths.extend(batch["abs_image_paths"])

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
        "image_paths": image_paths,
        "abs_image_paths": abs_image_paths,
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

    print(f"[OK] Saved Qwen features: {tuple(features.shape)} -> {output_path}")
    return obj


# ============================================================
# 4. Caption dataset and collate
# ============================================================


class Flickr8kQwen3VLEmbeddingFeatureDataset(Dataset):
    """
    Flickr8k captioning dataset backed by precomputed Qwen image embeddings.

    For eval/test, set training=False. It will use the first caption as decoder
    input but still return all_captions for metric computation.
    """

    def __init__(
        self,
        items: List[Dict[str, Any]],
        features: torch.Tensor,
        tokenizer: GPT2Tokenizer,
        max_caption_len: int = 40,
        training: bool = False,
        caption_mode: str = "first",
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
        caption = clean_caption(caption)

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
            "clip_features": feature,  # compatibility alias for old ClipCap trainer/eval code
            "caption_ids": caption_ids,
            "caption_text": caption,
            "all_captions": item.get("captions", []),
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "image_path": item.get("image_path", ""),
            "abs_image_path": item.get("abs_image_path", ""),
        }


def flickr8k_qwen3vl_embedding_feature_collate_fn(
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
        "abs_image_paths": [x.get("abs_image_path", "") for x in batch],
    }


# ============================================================
# 5. DataModule
# ============================================================


class Flickr8kQwen3VLEmbeddingFeatureDataModule:
    """Lightweight DataModule-like class for cached Flickr8k Qwen embedding features."""

    def __init__(
        self,
        flickr8k_root: str | Path = "/content/flickr8k",
        processed_dir: str | Path = "/content/flickr8k/processed",
        features_dir: str | Path | None = None,
        model_name: str = "Qwen/Qwen3-VL-Embedding-2B",
        tokenizer_name: str = "gpt2",
        max_caption_len: int = 40,
        batch_size: int = 32,
        feature_batch_size: int = 2,
        num_workers: int = 0,
        shuffle_train: bool = True,
        check_image_files: bool = True,
        create_flat_csv: bool = True,
        train_sample_size: Optional[int] = 0,
        val_sample_size: Optional[int] = None,
        caption_mode: str = "all",
        add_eos_token: bool = True,
        normalize_features: bool = True,
        cache_dtype: str = "float16",
        pin_memory: bool = True,
        device: str | torch.device | None = None,
        eval_split: str = "test",
        image_input_format: str = "dict_path",
        prompt: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.flickr8k_root = Path(flickr8k_root)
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

        if self.caption_mode not in {"all", "random", "first"}:
            raise ValueError("caption_mode must be one of: 'all', 'random', 'first'.")

        self.eval_split = str(eval_split).lower().strip()
        if self.eval_split not in {"val", "test", "all"}:
            raise ValueError("eval_split must be one of: 'val', 'test', 'all'.")

        self.train_manifest_path = self.processed_dir / "train_images.jsonl"
        self.val_manifest_path = self.processed_dir / f"{self.eval_split}_images.jsonl"

        self.tokenizer: Optional[GPT2Tokenizer] = None
        self.train_items: Optional[List[Dict[str, Any]]] = None
        self.val_items: Optional[List[Dict[str, Any]]] = None
        self.train_features: Optional[torch.Tensor] = None
        self.val_features: Optional[torch.Tensor] = None
        self.feature_dim: Optional[int] = None
        self.train_dataset: Optional[Flickr8kQwen3VLEmbeddingFeatureDataset] = None
        self.val_dataset: Optional[Flickr8kQwen3VLEmbeddingFeatureDataset] = None

        # Explicit aliases for test/eval readability.
        self.test_items: Optional[List[Dict[str, Any]]] = None
        self.test_features: Optional[torch.Tensor] = None
        self.test_dataset: Optional[Flickr8kQwen3VLEmbeddingFeatureDataset] = None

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
                create_flat_csv=self.create_flat_csv,
            )
        else:
            print(f"[OK] Found Flickr8k processed manifests in: {self.processed_dir}")

        # Download/check tokenizer config early. The Qwen model is loaded in setup() only
        # when feature extraction is actually needed.
        _ = build_gpt2_tokenizer(self.tokenizer_name)
        print(f"[OK] Tokenizer ready: {self.tokenizer_name}")

    def _cache_path(self, split: str, num_items: int) -> Path:
        model_tag = safe_model_name(self.model_name)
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
            print(f"[OK] Loading cached {split} Qwen features: {feature_path}")
            obj = torch.load(feature_path, map_location="cpu")
        else:
            obj = extract_qwen3vl_embedding_features_for_items(
                items=items,
                flickr8k_root=self.flickr8k_root,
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
                f"Cached {split} Qwen features do not match current items. "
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

        self.tokenizer = build_gpt2_tokenizer(self.tokenizer_name)

        # In the default test-only mode train_sample_size=0, so this block is skipped.
        if len(self.train_items) > 0:
            train_obj = self._load_or_extract_features("train", self.train_items)
            self.train_features = train_obj["features"].float()
            self.feature_dim = int(train_obj["feature_dim"])

            self.train_dataset = Flickr8kQwen3VLEmbeddingFeatureDataset(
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
            print("[WARN] Flickr8k train split is empty/skipped. train_dataloader() unavailable.")

        val_obj = self._load_or_extract_features(self.eval_split, self.val_items)
        self.val_features = val_obj["features"].float()
        val_feature_dim = int(val_obj["feature_dim"])

        if self.feature_dim is None:
            self.feature_dim = val_feature_dim
        elif int(self.feature_dim) != val_feature_dim:
            raise RuntimeError("Train and eval Qwen feature dimensions do not match.")

        self.val_dataset = Flickr8kQwen3VLEmbeddingFeatureDataset(
            items=self.val_items,
            features=self.val_features,
            tokenizer=self.tokenizer,
            max_caption_len=self.max_caption_len,
            training=False,
            caption_mode="first",
            add_eos_token=self.add_eos_token,
        )

        self.test_items = self.val_items
        self.test_features = self.val_features
        self.test_dataset = self.val_dataset

        print(f"[OK] Flickr8k train images: {len(self.train_items)}")
        print(f"[OK] Flickr8k train samples: {0 if self.train_dataset is None else len(self.train_dataset)}")
        print(f"[OK] Flickr8k {self.eval_split} images/samples: {len(self.val_dataset)}")
        print(f"[OK] Qwen feature dim: {self.feature_dim}")
        print(f"[OK] Tokenizer: {self.tokenizer_name}")
        print(f"[OK] Qwen model: {self.model_name}")
        print(f"[OK] Caption mode: train={self.caption_mode}, eval=first")
        print(f"[OK] normalize_features: {self.normalize_features}")

    def _loader_kwargs(self, train: bool) -> Dict[str, Any]:
        if self.tokenizer is None:
            raise RuntimeError("Call setup() before dataloaders.")

        kwargs: Dict[str, Any] = {
            "batch_size": self.batch_size,
            "shuffle": self.shuffle_train if train else False,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": lambda batch: flickr8k_qwen3vl_embedding_feature_collate_fn(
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
                "Flickr8k train_dataset is empty/unavailable. "
                "For test-only evaluation, use val_dataloader() or test_dataloader()."
            )
        return DataLoader(self.train_dataset, **self._loader_kwargs(train=True))

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Call setup() before val_dataloader().")
        return DataLoader(self.val_dataset, **self._loader_kwargs(train=False))

    def test_dataloader(self) -> DataLoader:
        """Alias for eval/test split. Useful when eval_split='test'."""
        return self.val_dataloader()


__all__ = [
    "safe_model_name",
    "load_image_pil",
    "cast_cache_dtype",
    "resolve_image_path",
    "build_gpt2_tokenizer",
    "extract_qwen3vl_embedding_features_for_items",
    "Flickr8kImageQwen3VLExtractionDataset",
    "qwen3vl_extraction_collate_fn",
    "Flickr8kQwen3VLEmbeddingFeatureDataset",
    "flickr8k_qwen3vl_embedding_feature_collate_fn",
    "Flickr8kQwen3VLEmbeddingFeatureDataModule",
]
