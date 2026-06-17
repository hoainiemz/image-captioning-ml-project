from __future__ import annotations


from pathlib import Path

from typing import Any, Dict, List, Optional, Tuple


import torch

from PIL import Image

from torchvision import transforms


from backend import path_setup

from backend.backend_models.base import (
    AttentionMap,
    AuxSignalBar,
    AuxSignalInfo,
    CaptionXAIModel,
    CaptionXAIOutput,
    DecodeOptions,
    ImageMeta,
    TokenStep,
    build_topk_from_logits,
    ensure_rgb,
    normalize_heatmap_2d,
)

# Import từ project root.

# path_setup đảm bảo root project đứng đầu sys.path.

from datamodules.coco_resnet_datamodule import Vocabulary

from models.resnet_lstm_adaptive_attention_model import AdaptiveAttentionCaptioner

PROJECT_ROOT = path_setup.PROJECT_ROOT


IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]


class AdaptiveAttentionWrapper(CaptionXAIModel):
    """

    Wrapper for ResNet50 + LSTM + Adaptive Attention + Visual Sentinel.



    Input:

        PIL.Image.Image



    Output:

        CaptionXAIOutput:

            caption

            tokens[i].topk

            tokens[i].attention

            tokens[i].aux_signal



    Notes:

        - attention is spatial grid attention over ResNet conv features.

        - sentinel_weight is not a spatial location.

        - for beam_width > 1, XAI trace is computed on the final selected caption.

    """

    model_id = "adaptive_attention_coco"

    display_name = "ResNet-LSTM Adaptive Attention"

    family = "resnet_lstm_adaptive_attention"

    capabilities = (
        "captioning",
        "token_topk",
        "spatial_attention",
        "aux_signal",
    )

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        vocab_path: Optional[str | Path] = None,
        device: Optional[str] = None,
    ) -> None:

        checkpoint_path = checkpoint_path or (
            PROJECT_ROOT / "checkpoints" / "resnet_lstm_adaptive_attention.pt"
        )

        super().__init__(checkpoint_path=checkpoint_path, device=device)

        self.vocab_path = Path(
            vocab_path
            or (PROJECT_ROOT / "datasets" / "coco2017" / "processed" / "vocab.json")
        )

        self.vocab: Optional[Vocabulary] = None

        self.model: Optional[AdaptiveAttentionCaptioner] = None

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

        model = AdaptiveAttentionCaptioner(
            vocab_size=self.vocab.vocab_size,
            embed_dim=512,
            hidden_dim=512,
            attention_dim=512,
            dropout=0.0,
            pretrained_encoder=False,
        )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        state_dict = self._unwrap_checkpoint(checkpoint)

        model.load_state_dict(state_dict, strict=True)

        model.to(self.device)

        model.eval()

        self.model = model

        self._loaded = True

    @staticmethod
    def _unwrap_checkpoint(checkpoint: Any) -> Dict[str, torch.Tensor]:

        if isinstance(checkpoint, dict):

            for key in ["model_state_dict", "state_dict", "model", "net"]:

                if key in checkpoint and isinstance(checkpoint[key], dict):

                    return checkpoint[key]

            tensor_items = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}

            if len(tensor_items) > 0:

                return tensor_items

        raise TypeError(f"Cannot unwrap checkpoint object of type: {type(checkpoint)}")

    # ============================================================

    # Preprocess

    # ============================================================

    def _preprocess(
        self,
        image: Image.Image,
        crop_box_xyxy: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[torch.Tensor, ImageMeta]:

        image = ensure_rgb(image)

        original_size = image.size  # (width, height)

        if crop_box_xyxy is not None:

            crop_box = self._sanitize_crop_box(
                crop_box_xyxy=crop_box_xyxy,
                original_size=original_size,
            )

            cropped = image.crop(crop_box)

            image_tensor = (
                self.manual_crop_transform(cropped).unsqueeze(0).to(self.device)
            )

            image_meta = ImageMeta(
                original_size=original_size,
                model_input_size=(self.image_size, self.image_size),
                preprocess="manual_square_crop_resize_224_imagenet_norm",
                crop_box_xyxy=tuple(float(x) for x in crop_box),
            )

            return image_tensor, image_meta

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        image_meta = ImageMeta(
            original_size=original_size,
            model_input_size=(self.image_size, self.image_size),
            preprocess="resize_256_center_crop_224_imagenet_norm",
            crop_box_xyxy=self._estimate_center_crop_box_original(
                original_size=original_size,
                resize_size=self.resize_size,
                crop_size=self.image_size,
            ),
        )

        return image_tensor, image_meta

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
        """

        Estimate crop box in original image coordinates.



        torchvision.transforms.Resize(256) keeps aspect ratio and resizes

        the shorter side to 256, then CenterCrop(224) is applied.

        """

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

    # Public predict API

    # ============================================================

    @torch.no_grad()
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

        token_steps = self._trace_generated_ids(
            image_tensor=image_tensor,
            generated_ids=generated_ids,
            options=options,
        )

        caption = " ".join([step.token for step in token_steps]).strip()

        warnings: List[str] = []

        if options.beam_width > 1:

            warnings.append(
                "For beam search, token-level XAI trace is computed on the final selected caption path only."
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
        """

        Return generated ids for one image.



        Shape:

            [T]

        """

        assert self.model is not None

        assert self.vocab is not None

        if options.beam_width <= 1:

            ids = self.model.greedy_decode(
                images=image_tensor,
                start_id=self.vocab.start_id,
                end_id=self.vocab.end_id,
                max_len=options.max_new_tokens,
            )

        else:

            ids = self.model.beam_search_decode(
                images=image_tensor,
                start_id=self.vocab.start_id,
                end_id=self.vocab.end_id,
                max_len=options.max_new_tokens,
                beam_width=options.beam_width,
            )

        if ids.ndim == 2:

            ids = ids[0]

        return ids.detach().cpu()

    # ============================================================

    # Trace final generated sequence

    # ============================================================

    @torch.no_grad()
    def _trace_generated_ids(
        self,
        image_tensor: torch.Tensor,
        generated_ids: torch.Tensor,
        options: DecodeOptions,
    ) -> List[TokenStep]:
        """

        Re-run decode_step along the final generated sequence to collect:

            - top-k predictions

            - selected token probability

            - spatial attention map

            - visual sentinel probability

        """

        assert self.model is not None

        assert self.vocab is not None

        model = self.model

        vocab = self.vocab

        spatial_features, global_feature, grid_hw = model.encode_images(image_tensor)

        grid_h, grid_w = grid_hw

        batch_size = image_tensor.size(0)

        if batch_size != 1:

            raise ValueError(
                "AdaptiveAttentionWrapper currently supports batch_size=1 only."
            )

        h_t = image_tensor.new_zeros(batch_size, model.hidden_dim)

        m_t = image_tensor.new_zeros(batch_size, model.hidden_dim)

        prev_token = torch.tensor(
            [vocab.start_id],
            dtype=torch.long,
            device=image_tensor.device,
        )

        token_steps: List[TokenStep] = []

        for step_idx, next_token_cpu in enumerate(generated_ids.tolist()):

            next_token_id = int(next_token_cpu)

            logits, h_t, m_t, image_alpha, beta_t = model.decode_step(
                prev_token,
                spatial_features,
                global_feature,
                h_t,
                m_t,
            )

            logits_1d = logits[0]

            probs_1d = torch.softmax(logits_1d.float(), dim=-1)

            if next_token_id == vocab.end_id:

                break

            token = vocab.idx2word.get(next_token_id, "<unk>")

            if token in {"<pad>", "<start>"}:

                prev_token = torch.tensor(
                    [next_token_id],
                    dtype=torch.long,
                    device=image_tensor.device,
                )

                continue

            selected_prob = float(probs_1d[next_token_id].detach().cpu().item())

            topk = build_topk_from_logits(
                logits=logits_1d,
                idx_to_token=vocab.idx2word,
                k=options.top_k,
            )

            attention_2d = image_alpha[0].reshape(grid_h, grid_w)

            attention_values = normalize_heatmap_2d(attention_2d)

            beta = float(beta_t[0].detach().cpu().item())

            beta = min(max(beta, 0.0), 1.0)

            visual_weight = 1.0 - beta

            sentinel_weight = beta

            token_steps.append(
                TokenStep(
                    index=len(token_steps),
                    token=token,
                    token_id=next_token_id,
                    prob=selected_prob,
                    topk=topk,
                    attention=AttentionMap(
                        type="spatial_grid",
                        values=attention_values,
                        grid_size=(int(grid_h), int(grid_w)),
                        note=(
                            "Spatial attention over ResNet convolutional grid. "
                            "Values are normalized to [0, 1] for visualization."
                        ),
                    ),
                    aux_signal=AuxSignalInfo(
                        kind="visual_sentinel",
                        title="Visual Sentinel",
                        bars=[
                            AuxSignalBar(
                                label="Visual attention",
                                value=visual_weight,
                                role="visual",
                            ),
                            AuxSignalBar(
                                label="Sentinel / language",
                                value=sentinel_weight,
                                role="sentinel",
                            ),
                        ],
                        note=(
                            "Adaptive attention visual sentinel gate. "
                            "Higher sentinel/language weight means the decoder relies more on internal language state."
                        ),
                    ),
                )
            )

            prev_token = torch.tensor(
                [next_token_id],
                dtype=torch.long,
                device=image_tensor.device,
            )

        return token_steps
