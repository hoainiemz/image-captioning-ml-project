from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from backend import path_setup
from backend.backend_models.base import CaptionXAIModel, ModelInfo
from backend.backend_models.adaptive_attention_wrapper import AdaptiveAttentionWrapper
from backend.backend_models.resnet_lstm_gradcam_wrapper import ResNetLSTMGradCAMWrapper
from backend.backend_models.clipcap_vit_xai_wrapper import ClipCapViTXAIWrapper

PROJECT_ROOT = path_setup.PROJECT_ROOT


class ModelRegistry:
    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device

        self._models: Dict[str, CaptionXAIModel] = {
            "adaptive_attention_coco": AdaptiveAttentionWrapper(
                checkpoint_path=PROJECT_ROOT / "checkpoints" / "resnet_lstm_adaptive_attention.pt",
                vocab_path=PROJECT_ROOT / "datasets" / "coco2017" / "processed" / "vocab.json",
                device=device,
            ),
            "resnet_lstm_coco": ResNetLSTMGradCAMWrapper(
                checkpoint_path=PROJECT_ROOT / "checkpoints" / "resnet-lstm.pt",
                vocab_path=PROJECT_ROOT / "datasets" / "coco2017" / "processed" / "vocab.json",
                device=device,
            ),
            "clipcap_vit_coco": ClipCapViTXAIWrapper(
                checkpoint_path=PROJECT_ROOT / "checkpoints" / "clipcap.pt",
                clip_model_name="openai/clip-vit-base-patch32",
                gpt2_name="gpt2",
                device=device,
            ),
        }

    def list_models(self) -> List[ModelInfo]:
        return [model.info() for model in self._models.values()]

    def get(self, model_id: str) -> CaptionXAIModel:
        if model_id not in self._models:
            available = ", ".join(sorted(self._models.keys()))
            raise KeyError(f"Unknown model_id={model_id!r}. Available models: {available}")

        model = self._models[model_id]
        model.ensure_loaded()
        return model