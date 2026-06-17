# backend/backend_models/clipcap_vit_xai_wrapper.py

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, GPT2Tokenizer

from backend import path_setup
from backend.backend_models.base import (
    AttentionMap,
    CaptionXAIModel,
    CaptionXAIOutput,
    DecodeOptions,
    ImageMeta,
    TokenStep,
    TopKPrediction,
    ensure_rgb,
    normalize_heatmap_2d,
)
from models.clipcap_model import ClipCapModel, build_clipcap_transformer_frozen_gpt2


PROJECT_ROOT = path_setup.PROJECT_ROOT


class ClipCapViTXAIWrapper(CaptionXAIModel):
    """
    ClipCap self-finetuned wrapper with token-level CLIP ViT patch attribution.

    Model path:
        image -> CLIP ViT-B/32 -> global CLIP image embedding
              -> ClipCap mapper -> GPT-2 prefix embeddings -> GPT-2 caption generation

    XAI path:
        For each generated GPT-2 token, rerun a forward pass, backprop from the
        selected token logit, and compute Grad*Activation attribution over CLIP
        ViT patch tokens.

    Returned explanation:
        tokens[i].attention:
            type="patch_grid"
            values: normally 7x7 for ViT-B/32 with 224x224 input.

        tokens[i].aux_signal:
            None. ClipCap does not expose a useful visual-sentinel/CLS-vs-patch
            scalar for the frontend box. The explanation is the image heatmap only.
    """

    model_id = "clipcap_vit_coco"
    display_name = "ClipCap ViT-B/32"
    family = "clipcap_vit"
    capabilities = (
        "captioning",
        "token_topk",
        "gradcam",
    )

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        gpt2_name: str = "gpt2",
        device: Optional[str] = None,
        xai_layer_index: int = -2,
    ) -> None:
        checkpoint_path = checkpoint_path or (PROJECT_ROOT / "checkpoints" / "clipcap.pt")
        super().__init__(checkpoint_path=checkpoint_path, device=device)

        self.clip_model_name = str(clip_model_name)
        self.gpt2_name = str(gpt2_name)

        # -2 = penultimate ViT hidden state.
        # This is more useful than the final hidden state for this setup because
        # CLIP's projected image embedding is derived from the final CLS state;
        # patch-token gradients at the final layer can be weak/uninformative.
        self.xai_layer_index = int(xai_layer_index)

        self.clip_model: Optional[CLIPModel] = None
        self.processor: Optional[CLIPProcessor] = None
        self.tokenizer: Optional[GPT2Tokenizer] = None
        self.caption_model: Optional[ClipCapModel] = None

        self.image_size = 224
        self.patch_size = 32

    # ============================================================
    # Loading
    # ============================================================

    def load(self) -> None:
        if self._loaded:
            return

        checkpoint_path = Path(str(self.checkpoint_path))
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        self.processor = CLIPProcessor.from_pretrained(self.clip_model_name, use_fast=False)
        self.clip_model = CLIPModel.from_pretrained(self.clip_model_name)
        self.clip_model.to(self.device)
        self.clip_model.eval()

        self.tokenizer = GPT2Tokenizer.from_pretrained(self.gpt2_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        clip_dim = int(getattr(self.clip_model.config, "projection_dim", 512))

        self.caption_model = build_clipcap_transformer_frozen_gpt2(
            clip_dim=clip_dim,
            gpt2_name=self.gpt2_name,
            pad_token_id=int(self.tokenizer.pad_token_id),
        )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self._load_clipcap_checkpoint(self.caption_model, checkpoint)

        self.caption_model.to(self.device)
        self.caption_model.eval()

        # Avoid KV cache during tracing; it is not needed and can increase memory use.
        self.caption_model.gpt2.config.use_cache = False

        vision_config = getattr(self.clip_model.config, "vision_config", None)
        if vision_config is not None:
            self.patch_size = int(getattr(vision_config, "patch_size", self.patch_size))
            self.image_size = int(getattr(vision_config, "image_size", self.image_size))

        self._loaded = True

    @staticmethod
    def _load_clipcap_checkpoint(model: ClipCapModel, checkpoint: Any) -> None:
        if isinstance(checkpoint, dict):
            if "mapper_state_dict" in checkpoint:
                model.mapper.load_state_dict(checkpoint["mapper_state_dict"], strict=True)
                return

            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                return

            tensor_items = {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
            if tensor_items:
                model.load_state_dict(tensor_items, strict=True)
                return

        raise KeyError(
            "ClipCap checkpoint must contain mapper_state_dict, model_state_dict, "
            "or be a raw state_dict."
        )

    # ============================================================
    # Preprocess
    # ============================================================

    def _preprocess(
        self,
        image: Image.Image,
        crop_box_xyxy: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[torch.Tensor, ImageMeta]:
        assert self.processor is not None

        image = ensure_rgb(image)
        original_size = image.size

        if crop_box_xyxy is not None:
            crop_box = self._sanitize_crop_box(crop_box_xyxy, original_size)
            image_for_clip = image.crop(crop_box)
            preprocess = "manual_crop_clip_processor_vit_b32"
            meta_crop = tuple(float(x) for x in crop_box)
        else:
            image_for_clip = image
            preprocess = "clip_processor_resize_center_crop_224_norm"
            meta_crop = self._estimate_clip_center_crop_box_original(original_size)

        encoded = self.processor(images=image_for_clip, return_tensors="pt")
        pixel_values = encoded["pixel_values"].to(self.device)

        _, _, h, w = pixel_values.shape
        image_meta = ImageMeta(
            original_size=original_size,
            model_input_size=(int(w), int(h)),
            preprocess=preprocess,
            crop_box_xyxy=meta_crop,
        )

        return pixel_values, image_meta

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
    def _estimate_clip_center_crop_box_original(
        original_size: Tuple[int, int],
    ) -> Tuple[float, float, float, float]:
        """
        HF CLIPProcessor for ViT-B/32 effectively returns a 224x224 center crop.
        In original coordinates, this is approximately the largest centered square.
        """
        width, height = original_size
        if width <= 0 or height <= 0:
            return (0.0, 0.0, float(width), float(height))

        side = float(min(width, height))
        left = (float(width) - side) / 2.0
        top = (float(height) - side) / 2.0
        return (left, top, left + side, top + side)

    # ============================================================
    # Public API
    # ============================================================

    def predict(
        self,
        image: Image.Image,
        options: Optional[DecodeOptions] = None,
    ) -> CaptionXAIOutput:
        self.ensure_loaded()

        assert self.clip_model is not None
        assert self.caption_model is not None
        assert self.tokenizer is not None

        options = (options or DecodeOptions()).sanitized()
        pixel_values, image_meta = self._preprocess(
            image=image,
            crop_box_xyxy=options.crop_box_xyxy,
        )

        warnings: List[str] = []

        with torch.no_grad():
            clip_features, _ = self._extract_clip_features(
                pixel_values=pixel_values,
                retain_xai_layer=False,
            )

            if options.beam_width <= 1:
                generated_ids = self._generate_greedy(
                    clip_features=clip_features,
                    max_new_tokens=options.max_new_tokens,
                )
            else:
                generated_ids = self._generate_beam_search(
                    clip_features=clip_features,
                    max_new_tokens=options.max_new_tokens,
                    beam_width=options.beam_width,
                )
                warnings.append(
                    "For beam search, token-level XAI is computed only on the final selected caption path."
                )

        token_steps = self._trace_generated_ids_with_xai(
            pixel_values=pixel_values,
            generated_ids=generated_ids,
            options=options,
        )

        caption = self.tokenizer.decode(
            [step.token_id for step in token_steps if step.token_id is not None],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()

        return CaptionXAIOutput(
            model=self.info(),
            image=image_meta,
            options=options,
            caption=caption,
            tokens=token_steps,
            warnings=warnings,
        )

    # ============================================================
    # CLIP image features
    # ============================================================

    def _extract_clip_features(
        self,
        pixel_values: torch.Tensor,
        retain_xai_layer: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert self.clip_model is not None

        vision_outputs = self.clip_model.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=retain_xai_layer,
            return_dict=True,
        )

        pooled = vision_outputs.pooler_output
        clip_features = self.clip_model.visual_projection(pooled)

        xai_hidden: Optional[torch.Tensor] = None
        if retain_xai_layer:
            hidden_states = vision_outputs.hidden_states
            if hidden_states is None:
                raise RuntimeError("CLIP vision model did not return hidden_states.")

            xai_hidden = hidden_states[self.xai_layer_index]
            xai_hidden.retain_grad()

        return clip_features, xai_hidden

    # ============================================================
    # Generation
    # ============================================================

    def _generate_greedy(
        self,
        clip_features: torch.Tensor,
        max_new_tokens: int,
    ) -> List[int]:
        assert self.tokenizer is not None

        generated: List[int] = []
        eos_id = int(self.tokenizer.eos_token_id)

        for _ in range(int(max_new_tokens)):
            logits = self._next_token_logits(
                clip_features=clip_features,
                previous_token_ids=generated,
            )
            next_id = int(torch.argmax(logits, dim=-1).item())

            if next_id == eos_id:
                break

            generated.append(next_id)

        return generated

    def _generate_beam_search(
        self,
        clip_features: torch.Tensor,
        max_new_tokens: int,
        beam_width: int,
    ) -> List[int]:
        assert self.tokenizer is not None

        beam_width = max(1, int(beam_width))
        eos_id = int(self.tokenizer.eos_token_id)
        beams: List[Tuple[List[int], float, bool]] = [([], 0.0, False)]

        for _ in range(int(max_new_tokens)):
            candidates: List[Tuple[List[int], float, bool]] = []

            for ids, score, ended in beams:
                if ended:
                    candidates.append((ids, score, ended))
                    continue

                logits = self._next_token_logits(
                    clip_features=clip_features,
                    previous_token_ids=ids,
                )
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                top_log_probs, top_ids = torch.topk(log_probs, k=beam_width)

                for log_prob, token_id in zip(top_log_probs, top_ids):
                    tid = int(token_id.item())
                    new_ended = tid == eos_id
                    new_ids = ids if new_ended else ids + [tid]
                    candidates.append((new_ids, score + float(log_prob.item()), new_ended))

            def rank_key(item: Tuple[List[int], float, bool]) -> float:
                ids, score, _ended = item
                # Mild length normalization to avoid overly short captions.
                return score / max(1.0, float(len(ids)) ** 0.7)

            beams = sorted(candidates, key=rank_key, reverse=True)[:beam_width]

            if all(ended for _ids, _score, ended in beams):
                break

        return beams[0][0]

    def _next_token_logits(
        self,
        clip_features: torch.Tensor,
        previous_token_ids: List[int],
    ) -> torch.Tensor:
        assert self.caption_model is not None

        inputs_embeds = self._build_gpt2_inputs_embeds(
            clip_features=clip_features,
            previous_token_ids=previous_token_ids,
        )

        outputs = self.caption_model.gpt2(
            inputs_embeds=inputs_embeds,
            return_dict=True,
            use_cache=False,
        )

        return outputs.logits[0, -1, :]

    def _build_gpt2_inputs_embeds(
        self,
        clip_features: torch.Tensor,
        previous_token_ids: List[int],
    ) -> torch.Tensor:
        assert self.caption_model is not None

        prefix_embeddings = self.caption_model.mapper(clip_features)

        if not previous_token_ids:
            return prefix_embeddings

        token_tensor = torch.tensor(
            [previous_token_ids],
            dtype=torch.long,
            device=clip_features.device,
        )
        token_embeddings = self.caption_model.gpt2.transformer.wte(token_tensor)

        return torch.cat([prefix_embeddings, token_embeddings], dim=1)

    # ============================================================
    # XAI tracing
    # ============================================================

    def _trace_generated_ids_with_xai(
        self,
        pixel_values: torch.Tensor,
        generated_ids: List[int],
        options: DecodeOptions,
    ) -> List[TokenStep]:
        assert self.tokenizer is not None

        token_steps: List[TokenStep] = []

        for step_idx, token_id in enumerate(generated_ids):
            previous_ids = generated_ids[:step_idx]

            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()

            self._zero_all_grads()

            with torch.enable_grad():
                pixel_values_step = pixel_values.detach().clone().requires_grad_(True)

                clip_features, xai_hidden = self._extract_clip_features(
                    pixel_values=pixel_values_step,
                    retain_xai_layer=True,
                )

                logits = self._next_token_logits(
                    clip_features=clip_features,
                    previous_token_ids=previous_ids,
                )

                probs = torch.softmax(logits.float(), dim=-1)
                selected_logit = logits[int(token_id)]
                selected_logit.backward()

                if xai_hidden is None or xai_hidden.grad is None:
                    raise RuntimeError("Could not capture CLIP ViT hidden-state gradients.")

                patch_values, grid_size = self._compute_patch_attribution(
                    hidden=xai_hidden,
                    grad=xai_hidden.grad,
                )

                topk = self._build_gpt2_topk(logits=logits, k=options.top_k)
                token_text = self._decode_single_token(int(token_id))

                token_steps.append(
                    TokenStep(
                        index=step_idx,
                        token=token_text,
                        token_id=int(token_id),
                        prob=float(probs[int(token_id)].detach().cpu().item()),
                        topk=topk,
                        attention=AttentionMap(
                            type="patch_grid",
                            values=patch_values,
                            grid_size=grid_size,
                            note=(
                                "Token-level Grad*Activation attribution over CLIP ViT-B/32 patch tokens. "
                                "This is gradient-based attribution, not learned word-to-region attention."
                            ),
                        ),
                        aux_signal=None,
                    )
                )

        return token_steps

    def _zero_all_grads(self) -> None:
        if self.clip_model is not None:
            self.clip_model.zero_grad(set_to_none=True)
        if self.caption_model is not None:
            self.caption_model.zero_grad(set_to_none=True)

    def _compute_patch_attribution(
        self,
        hidden: torch.Tensor,
        grad: torch.Tensor,
    ) -> Tuple[List[List[float]], Tuple[int, int]]:
        """
        hidden/grad shape: [1, 1 + num_patches, hidden_dim]

        Attribution score per token uses Grad*Activation. We use the selected
        intermediate ViT layer, usually hidden_states[-2], so patch tokens can
        influence the later CLS representation.
        """
        if hidden.ndim != 3 or grad.ndim != 3:
            raise ValueError(
                f"Expected hidden/grad [B,N,D], got hidden={tuple(hidden.shape)}, grad={tuple(grad.shape)}"
            )

        token_attr_signed = (hidden * grad).sum(dim=-1)[0]
        token_attr_abs = token_attr_signed.abs()

        # Remove CLS token, keep image patch tokens only.
        patch_scores = F.relu(token_attr_signed[1:])

        # If all signed attribution is non-positive, fall back to absolute attribution.
        if float(patch_scores.max().detach().cpu().item()) <= 1e-8:
            patch_scores = token_attr_abs[1:]

        num_patches = int(patch_scores.numel())
        grid_h = int(round(math.sqrt(num_patches)))
        grid_w = grid_h

        if grid_h * grid_w != num_patches:
            # Robust fallback for non-square patch grids.
            grid_h = max(1, int(self.image_size // self.patch_size))
            grid_w = max(1, num_patches // grid_h)

        if grid_h * grid_w != num_patches:
            raise ValueError(f"Cannot reshape {num_patches} ViT patches into a 2D grid.")

        patch_2d = patch_scores.reshape(grid_h, grid_w)
        patch_values = normalize_heatmap_2d(patch_2d)

        return patch_values, (int(grid_h), int(grid_w))

    # ============================================================
    # GPT-2 top-k helpers
    # ============================================================

    def _build_gpt2_topk(self, logits: torch.Tensor, k: int) -> List[TopKPrediction]:
        probs = torch.softmax(logits.float(), dim=-1)
        top_probs, top_ids = torch.topk(probs, k=min(int(k), probs.numel()))

        result: List[TopKPrediction] = []
        for prob, token_id in zip(top_probs, top_ids):
            tid = int(token_id.item())
            result.append(
                TopKPrediction(
                    token=self._decode_single_token(tid),
                    token_id=tid,
                    prob=float(prob.detach().cpu().item()),
                )
            )

        return result

    def _decode_single_token(self, token_id: int) -> str:
        assert self.tokenizer is not None

        text = self.tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        text = text.replace("\n", "\\n")

        if text.strip():
            return text.strip()

        token = self.tokenizer.convert_ids_to_tokens(int(token_id))
        return str(token)
