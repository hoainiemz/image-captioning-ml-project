# backend/backend_models/resnet_lstm_gradcam_wrapper.py


from __future__ import annotations


from pathlib import Path

from typing import Any, Dict, List, Optional, Tuple


import torch

import torch.nn.functional as F

from PIL import Image

from torchvision import transforms

import torch.nn as nn

from backend import path_setup

from backend.backend_models.base import (
    AttentionMap,
    CaptionXAIModel,
    CaptionXAIOutput,
    DecodeOptions,
    ImageMeta,
    TokenStep,
    build_topk_from_logits,
    ensure_rgb,
    normalize_heatmap_2d,
)


from datamodules.coco_resnet_datamodule import Vocabulary

from models.resnet_lstm_caption_model import ResNet50LSTMCaptioner

PROJECT_ROOT = path_setup.PROJECT_ROOT


IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]


class ResNetLSTMGradCAMWrapper(CaptionXAIModel):

    model_id = "resnet_lstm_coco"

    display_name = "ResNet50-LSTM"

    family = "resnet_lstm"

    capabilities = (
        "captioning",
        "token_topk",
        "gradcam",
    )

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        vocab_path: Optional[str | Path] = None,
        device: Optional[str] = None,
    ) -> None:

        checkpoint_path = checkpoint_path or (
            PROJECT_ROOT / "checkpoints" / "resnet-lstm.pt"
        )

        super().__init__(checkpoint_path=checkpoint_path, device=device)

        self.vocab_path = Path(
            vocab_path
            or PROJECT_ROOT / "datasets" / "coco2017" / "processed" / "vocab.json"
        )

        self.vocab: Optional[Vocabulary] = None

        self.model: Optional[ResNet50LSTMCaptioner] = None

        self.image_size = 224

        self.resize_size = 256

        self.transform = transforms.Compose(
            [
                transforms.Resize(self.resize_size),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        self.manual_crop_transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        self._cam_activations: Optional[torch.Tensor] = None

        self._cam_grads: Optional[torch.Tensor] = None

    # ============================================================

    # Loading

    # ============================================================

    def load(self) -> None:

        if self._loaded:

            return

        if not self.vocab_path.exists():

            raise FileNotFoundError(f"Vocab file not found: {self.vocab_path}")

        checkpoint_path = Path(str(self.checkpoint_path))

        if not checkpoint_path.exists():

            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        self.vocab = Vocabulary.load(self.vocab_path)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if isinstance(checkpoint, dict):

            state_dict = checkpoint.get("model_state_dict", checkpoint)

            embed_dim = int(checkpoint.get("embed_dim", 512))

            hidden_dim = int(checkpoint.get("hidden_dim", 512))

            num_layers = int(checkpoint.get("num_layers", 1))

            dropout = float(checkpoint.get("dropout", 0.0))

        else:

            state_dict = checkpoint

            embed_dim = 512

            hidden_dim = 512

            num_layers = 1

            dropout = 0.0

        # Important:

        # For Grad-CAM, ResNet must NOT be wrapped in torch.no_grad().

        # So we instantiate trainable_resnet=True even during eval/XAI.

        model = ResNet50LSTMCaptioner(
            vocab_size=self.vocab.vocab_size,
            pad_id=self.vocab.pad_id,
            trainable_resnet=True,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        model.load_state_dict(state_dict, strict=True)

        model.to(self.device)

        model.eval()

        self.model = model

        self._loaded = True

    # ============================================================

    # Preprocess

    # ============================================================

    def _preprocess(
        self,
        image: Image.Image,
        crop_box_xyxy: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[torch.Tensor, ImageMeta]:

        image = ensure_rgb(image)

        original_size = image.size

        if crop_box_xyxy is not None:

            crop_box = self._sanitize_crop_box(crop_box_xyxy, original_size)

            cropped = image.crop(crop_box)

            image_tensor = (
                self.manual_crop_transform(cropped).unsqueeze(0).to(self.device)
            )

            return image_tensor, ImageMeta(
                original_size=original_size,
                model_input_size=(self.image_size, self.image_size),
                preprocess="manual_square_crop_resize_224_imagenet_norm",
                crop_box_xyxy=tuple(float(x) for x in crop_box),
            )

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        return image_tensor, ImageMeta(
            original_size=original_size,
            model_input_size=(self.image_size, self.image_size),
            preprocess="resize_256_center_crop_224_imagenet_norm",
            crop_box_xyxy=self._estimate_center_crop_box_original(
                original_size=original_size,
                resize_size=self.resize_size,
                crop_size=self.image_size,
            ),
        )

    @staticmethod
    def _sanitize_crop_box(
        crop_box_xyxy: Tuple[float, float, float, float],
        original_size: Tuple[int, int],
    ) -> Tuple[float, float, float, float]:

        width, height = original_size

        x1, y1, x2, y2 = [float(v) for v in crop_box_xyxy]

        x1 = max(0.0, min(x1, float(width)))

        x2 = max(0.0, min(x2, float(width)))

        y1 = max(0.0, min(y1, float(height)))

        y2 = max(0.0, min(y2, float(height)))

        if x2 <= x1 or y2 <= y1:

            raise ValueError(f"Invalid crop box: {(x1, y1, x2, y2)}")

        return (x1, y1, x2, y2)

    @staticmethod
    def _estimate_center_crop_box_original(
        original_size: Tuple[int, int],
        resize_size: int = 256,
        crop_size: int = 224,
    ) -> Tuple[float, float, float, float]:

        width, height = original_size

        if width <= 0 or height <= 0:

            return (0.0, 0.0, float(width), float(height))

        if width < height:

            resized_w = float(resize_size)

            resized_h = float(height) * float(resize_size) / float(width)

        else:

            resized_h = float(resize_size)

            resized_w = float(width) * float(resize_size) / float(height)

        left = max((resized_w - crop_size) / 2.0, 0.0)

        top = max((resized_h - crop_size) / 2.0, 0.0)

        right = left + crop_size

        bottom = top + crop_size

        scale_x = float(width) / resized_w

        scale_y = float(height) / resized_h

        return (
            left * scale_x,
            top * scale_y,
            right * scale_x,
            bottom * scale_y,
        )

    # ============================================================

    # Public API

    # ============================================================

    def predict(
        self,
        image: Image.Image,
        options: Optional[DecodeOptions] = None,
    ) -> CaptionXAIOutput:

        self.ensure_loaded()

        assert self.model is not None

        assert self.vocab is not None

        options = (options or DecodeOptions()).sanitized()

        image_tensor, image_meta = self._preprocess(
            image=image,
            crop_box_xyxy=options.crop_box_xyxy,
        )

        generated_ids = self._decode_ids(
            image_tensor=image_tensor,
            options=options,
        )

        token_steps = self._trace_generated_ids_with_gradcam(
            image_tensor=image_tensor,
            generated_ids=generated_ids,
            options=options,
        )

        caption = " ".join(step.token for step in token_steps).strip()

        warnings: List[str] = []

        if options.beam_width > 1:

            warnings.append(
                "For beam search, token-level Grad-CAM is computed only on the final selected caption path."
            )

        return CaptionXAIOutput(
            model=self.info(),
            image=image_meta,
            options=options,
            caption=caption,
            tokens=token_steps,
            warnings=warnings,
        )

    # ============================================================

    # Decode

    # ============================================================

    @torch.no_grad()
    def _decode_ids(
        self,
        image_tensor: torch.Tensor,
        options: DecodeOptions,
    ) -> torch.Tensor:

        assert self.model is not None

        assert self.vocab is not None

        if options.beam_width <= 1:

            ids = self.model.generate_greedy(
                images=image_tensor,
                start_id=self.vocab.start_id,
                end_id=self.vocab.end_id,
                max_len=options.max_new_tokens,
            )

        else:

            ids = self.model.generate_beam_search(
                images=image_tensor,
                start_id=self.vocab.start_id,
                end_id=self.vocab.end_id,
                max_len=options.max_new_tokens,
                beam_width=options.beam_width,
            )

        # generate_greedy: [B, T]

        # generate_beam_search may be [B, beam, T], depending decoder implementation.

        if ids.ndim == 3:

            ids = ids[0, 0]

        elif ids.ndim == 2:

            ids = ids[0]

        return ids.detach().cpu()

    # ============================================================

    # Grad-CAM

    # ============================================================

    def _trace_generated_ids_with_gradcam(
        self,
        image_tensor: torch.Tensor,
        generated_ids: torch.Tensor,
        options: DecodeOptions,
    ) -> List[TokenStep]:

        assert self.model is not None

        assert self.vocab is not None

        model = self.model

        vocab = self.vocab

        token_ids: List[int] = []

        for tid in generated_ids.tolist():

            tid = int(tid)

            if tid == vocab.end_id:

                break

            if tid in {vocab.pad_id, vocab.start_id}:

                continue

            token_ids.append(tid)

        if not token_ids:

            return []

        # Model training convention:

        # caption_ids = [<start>, w1, ..., wT]

        # logits shape = [B, T, V], predicting [w1, ..., wT]

        caption_ids = torch.tensor(
            [[vocab.start_id] + token_ids],
            dtype=torch.long,
            device=image_tensor.device,
        )

        target_layer = self._get_target_layer(model)

        self._cam_activations = None

        self._cam_grads = None

        def forward_hook(_module, _inp, out):

            self._cam_activations = out

            def save_grad(grad):

                self._cam_grads = grad

            out.register_hook(save_grad)

        hook_handle = target_layer.register_forward_hook(forward_hook)

        # cuDNN LSTM backward on GPU requires the RNN forward pass

        # to be executed while the LSTM module is in training mode.

        # Keep the whole model in eval mode, but temporarily switch only LSTM modules.

        lstm_modules = [m for m in model.modules() if isinstance(m, nn.LSTM)]

        lstm_prev_modes = [m.training for m in lstm_modules]

        for m in lstm_modules:

            m.train()

        try:

            with torch.enable_grad():

                image_tensor = image_tensor.detach().clone().requires_grad_(True)

                logits = model(
                    images=image_tensor,
                    caption_ids=caption_ids,
                )

                if logits.ndim != 3:

                    raise ValueError(
                        f"Expected logits [B,T,V], got {tuple(logits.shape)}"
                    )

                token_steps: List[TokenStep] = []

                for step_idx, token_id in enumerate(token_ids):

                    model.zero_grad(set_to_none=True)

                    step_logits = logits[0, step_idx]

                    probs = torch.softmax(step_logits.float(), dim=-1)

                    selected_logit = step_logits[token_id]

                    retain_graph = step_idx < len(token_ids) - 1

                    selected_logit.backward(retain_graph=retain_graph)

                    if self._cam_activations is None or self._cam_grads is None:

                        raise RuntimeError(
                            "Grad-CAM hook did not capture activations/gradients."
                        )

                    cam_values = self._compute_gradcam_2d(
                        activations=self._cam_activations,
                        grads=self._cam_grads,
                    )

                    token = vocab.idx2word.get(token_id, "<unk>")

                    token_steps.append(
                        TokenStep(
                            index=step_idx,
                            token=token,
                            token_id=token_id,
                            prob=float(probs[token_id].detach().cpu().item()),
                            topk=build_topk_from_logits(
                                logits=step_logits,
                                idx_to_token=vocab.idx2word,
                                k=options.top_k,
                            ),
                            attention=AttentionMap(
                                type="spatial_grid",
                                values=cam_values,
                                grid_size=(7, 7),
                                note=(
                                    "Token-level Grad-CAM over ResNet50 layer4 "
                                    "from encoder.backbone[7]. Values are normalized to [0, 1]."
                                ),
                            ),
                            aux_signal=None,
                        )
                    )

                    # Clear saved gradient so next backward stores the next token's grad.

                    self._cam_grads = None

                return token_steps

        finally:

            for m, was_training in zip(lstm_modules, lstm_prev_modes):

                m.train(was_training)

            hook_handle.remove()

            self._cam_activations = None

            self._cam_grads = None

    @staticmethod
    def _get_target_layer(model: ResNet50LSTMCaptioner):

        # encoder.backbone = [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool]

        return model.encoder.backbone[7]

    @staticmethod
    def _compute_gradcam_2d(
        activations: torch.Tensor,
        grads: torch.Tensor,
    ) -> List[List[float]]:

        if activations.ndim != 4 or grads.ndim != 4:

            raise ValueError(
                f"Expected 4D activations/grads, got "
                f"activations={tuple(activations.shape)}, grads={tuple(grads.shape)}"
            )

        weights = grads.mean(dim=(2, 3), keepdim=True)

        cam = (weights * activations).sum(dim=1)

        cam = F.relu(cam)[0]

        return normalize_heatmap_2d(cam)
