# xai_backend/models/base.py


"""

Base wrapper interface for Image Captioning + XAI demo.



Goal

----

Provide one shared API for all captioning models so the React frontend can stay

unchanged when we add new models.



Frontend requirement

--------------------

1. User uploads one image.

2. User selects one model.

3. Frontend optionally sends:

   - top_k: number of predicted candidate words to show per timestep

   - beam_width: decoding beam size. beam_width=1 means greedy decoding.

   - max_new_tokens: maximum number of generated words/tokens



Backend returns:

   - generated caption

   - generated tokens

   - for each generated token:

       + attention heatmap if available

       + auxiliary scalar signal if available

       + top-k predicted words at that timestep



Important design decisions

--------------------------

- This interface is for XAI visualization, not a general training/evaluation API.

- Attention maps are visualization signals, not guaranteed causal explanations.

- Auxiliary scalar signals are not spatial image regions. They should be shown

  as scalar bars, not painted as fake heatmap areas.

- For beam search, token-level XAI trace corresponds to the final selected

  caption path, not all beam candidates.

"""

from __future__ import annotations


from abc import ABC, abstractmethod

from dataclasses import asdict, dataclass, field

from pathlib import Path

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union


import numpy as np

import torch

from PIL import Image

AttentionType = Literal[
    "spatial_grid",  # ResNet conv grid attention, e.g. 7x7 or 14x14
    "image_heatmap",  # already upsampled heatmap
    "patch_grid",  # ViT/CLIP patch attention
    "region",  # detector/object-region attention
    "none",
]


Capability = Literal[
    "captioning",
    "token_topk",
    "spatial_attention",
    "gradcam",
    "transformer_attention",
    "aux_signal",
]


@dataclass
class DecodeOptions:

    top_k: int = 10

    beam_width: int = 1

    max_new_tokens: int = 30

    # Optional selected crop box in original image coordinates:

    # (x1, y1, x2, y2)

    crop_box_xyxy: Optional[Tuple[float, float, float, float]] = None

    def sanitized(self) -> "DecodeOptions":

        return DecodeOptions(
            top_k=max(1, min(int(self.top_k), 50)),
            beam_width=max(1, min(int(self.beam_width), 10)),
            max_new_tokens=max(1, min(int(self.max_new_tokens), 80)),
            crop_box_xyxy=self.crop_box_xyxy,
        )


@dataclass
class ModelInfo:

    model_id: str

    display_name: str

    family: str

    device: str

    loaded: bool

    checkpoint_path: Optional[str] = None

    capabilities: List[Capability] = field(default_factory=list)


@dataclass
class ImageMeta:
    """

    Metadata about uploaded image and preprocessing.



    original_size:

        (width, height) of uploaded image.



    model_input_size:

        Usually (224, 224) for ResNet-based models.



    preprocess:

        Short label, e.g. "resize_256_center_crop_224_imagenet_norm".



    crop_box_xyxy:

        Optional crop box in original image coordinates.

        Useful when frontend needs to align heatmap with the original image.

    """

    original_size: Tuple[int, int]

    model_input_size: Optional[Tuple[int, int]] = None

    preprocess: Optional[str] = None

    crop_box_xyxy: Optional[Tuple[float, float, float, float]] = None


@dataclass
class TopKPrediction:

    token: str

    prob: float

    token_id: Optional[int] = None


@dataclass
class AttentionMap:
    """

    Attention/heatmap for one generated token.



    For resnet_lstm_adaptive_attention:

        type = "spatial_grid"

        values = 2D list, usually [7][7]

        grid_size = (7, 7)



    values should be normalized to [0, 1] before returning.

    """

    type: AttentionType

    values: Union[List[List[float]], List[float]]

    grid_size: Optional[Tuple[int, int]] = None

    note: Optional[str] = None


@dataclass
class AuxSignalBar:
    """

    One scalar bar in an auxiliary explanation box.



    Examples:

        - Visual attention

        - Sentinel / language

        - CLS / global image token

        - Patch / local evidence

    """

    label: str

    value: float

    role: Optional[str] = None


@dataclass
class AuxSignalInfo:
    """

    Generic non-spatial scalar explanation for one generated token.



    This is used for signals such as:

        - adaptive attention visual sentinel gate

        - ClipCap CLS-token contribution



    The frontend should render this as scalar bars, not as a heatmap.

    """

    kind: str

    title: str

    bars: List[AuxSignalBar] = field(default_factory=list)

    note: Optional[str] = None


@dataclass
class TokenStep:
    """

    XAI information for one generated token.

    """

    index: int

    token: str

    token_id: Optional[int]

    prob: Optional[float]

    topk: List[TopKPrediction] = field(default_factory=list)

    attention: Optional[AttentionMap] = None

    aux_signal: Optional[AuxSignalInfo] = None


@dataclass
class CaptionXAIOutput:
    """

    Final JSON-serializable output returned by every model wrapper.

    """

    model: ModelInfo

    image: ImageMeta

    options: DecodeOptions

    caption: str

    tokens: List[TokenStep]

    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:

        return to_jsonable(asdict(self))


class CaptionXAIModel(ABC):
    """

    Minimal abstract interface for all captioning + XAI wrappers.



    Concrete wrappers should implement:

        - load()

        - predict(image, options)



    Example wrappers:

        - AdaptiveAttentionWrapper

        - ResNetLSTMGradCAMWrapper

        - ClipCapWrapper

        - BLIPWrapper

    """

    model_id: str = "base"

    display_name: str = "Base Caption XAI Model"

    family: str = "abstract"

    capabilities: Sequence[Capability] = ("captioning",)

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ) -> None:

        self.checkpoint_path = (
            str(checkpoint_path) if checkpoint_path is not None else None
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._loaded = False

    @property
    def loaded(self) -> bool:

        return self._loaded

    def info(self) -> ModelInfo:

        return ModelInfo(
            model_id=self.model_id,
            display_name=self.display_name,
            family=self.family,
            device=self.device,
            loaded=self.loaded,
            checkpoint_path=self.checkpoint_path,
            capabilities=list(self.capabilities),
        )

    def ensure_loaded(self) -> None:

        if not self.loaded:

            self.load()

    @abstractmethod
    def load(self) -> None:
        """

        Load model architecture, checkpoint, vocabulary/tokenizer, transforms, etc.



        Concrete wrapper must set:

            self._loaded = True

        """

        raise NotImplementedError

    @abstractmethod
    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        options: Optional[DecodeOptions] = None,
    ) -> CaptionXAIOutput:
        """

        Main method used by backend API.



        Input:

            image:

                Uploaded PIL image.



            options:

                DecodeOptions(top_k, beam_width, max_new_tokens).

                If None, wrapper should use DecodeOptions().



        Output:

            CaptionXAIOutput:

                caption + token-level top-k + attention + sentinel.

        """

        raise NotImplementedError

    def unload(self) -> None:
        """

        Optional cleanup hook.

        """

        self._loaded = False

        if str(self.device).startswith("cuda"):

            torch.cuda.empty_cache()


# ============================================================

# Shared helper functions

# ============================================================


def ensure_rgb(image: Image.Image) -> Image.Image:

    if not isinstance(image, Image.Image):

        raise TypeError(f"Expected PIL.Image.Image, got {type(image)}")

    return image.convert("RGB")


def normalize_heatmap_2d(
    values: Union[torch.Tensor, np.ndarray, List[List[float]]],
    eps: float = 1e-8,
) -> List[List[float]]:
    """

    Normalize a 2D heatmap/attention map to [0, 1].

    """

    if torch.is_tensor(values):

        arr = values.detach().float().cpu().numpy()

    else:

        arr = np.asarray(values, dtype=np.float32)

    if arr.ndim != 2:

        raise ValueError(f"Expected 2D heatmap, got shape {arr.shape}")

    min_v = float(arr.min())

    max_v = float(arr.max())

    arr = (arr - min_v) / max(max_v - min_v, eps)

    return arr.astype(float).tolist()


def build_topk_from_logits(
    logits: torch.Tensor,
    idx_to_token: Dict[int, str],
    k: int = 10,
) -> List[TopKPrediction]:
    """

    Convert logits [vocab_size] into top-k token predictions.



    This helper works for word-level vocab models such as ResNet-LSTM.

    GPT-2/BLIP wrappers can implement tokenizer-specific versions.

    """

    if logits.ndim != 1:

        raise ValueError(f"Expected logits [vocab_size], got {tuple(logits.shape)}")

    probs = torch.softmax(logits.float(), dim=-1)

    top_probs, top_ids = torch.topk(probs, k=min(int(k), probs.numel()))

    result: List[TopKPrediction] = []

    for prob, token_id in zip(top_probs, top_ids):

        tid = int(token_id.item())

        result.append(
            TopKPrediction(
                token=idx_to_token.get(tid, "<unk>"),
                token_id=tid,
                prob=float(prob.item()),
            )
        )

    return result


def to_jsonable(obj: Any) -> Any:
    """

    Convert tensors, numpy values, tuples, and Paths into JSON-safe values.

    """

    if torch.is_tensor(obj):

        if obj.ndim == 0:

            return obj.detach().cpu().item()

        return obj.detach().cpu().tolist()

    if isinstance(obj, np.ndarray):

        return obj.tolist()

    if isinstance(obj, np.generic):

        return obj.item()

    if isinstance(obj, Path):

        return str(obj)

    if isinstance(obj, tuple):

        return [to_jsonable(x) for x in obj]

    if isinstance(obj, list):

        return [to_jsonable(x) for x in obj]

    if isinstance(obj, dict):

        return {str(k): to_jsonable(v) for k, v in obj.items()}

    return obj
