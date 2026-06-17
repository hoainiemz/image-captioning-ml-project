# clipcap_model.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel


@dataclass
class ClipCapOutput:
    loss: Optional[torch.Tensor]
    logits: torch.Tensor
    prefix_embeddings: torch.Tensor


class MLPMapper(nn.Module):
    """
    MLP mapping network:
        CLIP feature [B, clip_dim]
        -> GPT-2 prefix embeddings [B, prefix_length, gpt_embedding_dim]

    This is mainly for the MLP + GPT-2 tuning variant.
    """

    def __init__(
        self,
        clip_dim: int,
        gpt_embedding_dim: int,
        prefix_length: int,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()

        self.clip_dim = int(clip_dim)
        self.gpt_embedding_dim = int(gpt_embedding_dim)
        self.prefix_length = int(prefix_length)

        output_dim = self.prefix_length * self.gpt_embedding_dim
        if hidden_dim is None:
            hidden_dim = output_dim // 2

        self.net = nn.Sequential(
            nn.Linear(self.clip_dim, int(hidden_dim)),
            nn.Tanh(),
            nn.Linear(int(hidden_dim), output_dim),
        )

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        batch_size = clip_features.size(0)
        out = self.net(clip_features)
        out = out.view(batch_size, self.prefix_length, self.gpt_embedding_dim)
        return out


class TransformerMapper(nn.Module):
    """
    Transformer mapping network, following the ClipCap-style frozen GPT-2 setting.

    Idea:
        1. Project CLIP feature into prefix_length_clip tokens.
        2. Concatenate learned constant tokens.
        3. Run Transformer encoder.
        4. Return the learned-prefix part as GPT-2 prefix embeddings.

    Shape:
        clip_features:     [B, clip_dim]
        clip_tokens:       [B, prefix_length_clip, gpt_embedding_dim]
        constant_tokens:   [B, prefix_length, gpt_embedding_dim]
        output prefix:     [B, prefix_length, gpt_embedding_dim]
    """

    def __init__(
        self,
        clip_dim: int,
        gpt_embedding_dim: int,
        prefix_length: int = 40,
        prefix_length_clip: int = 40,
        num_layers: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.clip_dim = int(clip_dim)
        self.gpt_embedding_dim = int(gpt_embedding_dim)
        self.prefix_length = int(prefix_length)
        self.prefix_length_clip = int(prefix_length_clip)

        self.clip_project = nn.Linear(
            self.clip_dim,
            self.prefix_length_clip * self.gpt_embedding_dim,
        )

        self.constant_prefix = nn.Parameter(
            torch.randn(self.prefix_length, self.gpt_embedding_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.gpt_embedding_dim,
            nhead=int(num_heads),
            dim_feedforward=4 * self.gpt_embedding_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=int(num_layers),
        )

        self.final_norm = nn.LayerNorm(self.gpt_embedding_dim)

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        batch_size = clip_features.size(0)

        clip_tokens = self.clip_project(clip_features)
        clip_tokens = clip_tokens.view(
            batch_size,
            self.prefix_length_clip,
            self.gpt_embedding_dim,
        )

        constant_tokens = self.constant_prefix.unsqueeze(0).expand(
            batch_size,
            -1,
            -1,
        )

        x = torch.cat([clip_tokens, constant_tokens], dim=1)
        x = self.transformer(x)
        x = self.final_norm(x)

        prefix_embeddings = x[:, self.prefix_length_clip :, :]
        return prefix_embeddings


class ClipCapModel(nn.Module):
    """
    ClipCap-style model.

    This module assumes CLIP image features have already been extracted.

    Training input:
        clip_features:             [B, clip_dim]
        caption_ids:               [B, T]
        caption_attention_mask:    [B, T]

    Forward process:
        CLIP feature -> mapper -> GPT-2 prefix embeddings
        caption_ids -> GPT-2 token embeddings
        concat(prefix, caption_embeddings)
        GPT-2 language modeling loss on caption positions only

    Main recommended setting:
        mapping_type="transformer"
        freeze_gpt2=True
        prefix_length=40
        prefix_length_clip=40
    """

    def __init__(
        self,
        clip_dim: int = 512,
        gpt2_name: str = "gpt2",
        prefix_length: int = 40,
        prefix_length_clip: int = 40,
        mapping_type: str = "transformer",
        num_layers: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
        freeze_gpt2: bool = True,
        pad_token_id: Optional[int] = None,
    ):
        super().__init__()

        self.clip_dim = int(clip_dim)
        self.gpt2_name = str(gpt2_name)
        self.prefix_length = int(prefix_length)
        self.prefix_length_clip = int(prefix_length_clip)
        self.mapping_type = str(mapping_type).lower().strip()
        self.freeze_gpt2 = bool(freeze_gpt2)

        self.gpt2 = GPT2LMHeadModel.from_pretrained(self.gpt2_name)

        if pad_token_id is None:
            pad_token_id = self.gpt2.config.eos_token_id

        self.pad_token_id = int(pad_token_id)
        self.gpt2.config.pad_token_id = self.pad_token_id

        self.gpt_embedding_dim = int(self.gpt2.transformer.wte.weight.shape[1])

        if self.mapping_type == "mlp":
            self.mapper = MLPMapper(
                clip_dim=self.clip_dim,
                gpt_embedding_dim=self.gpt_embedding_dim,
                prefix_length=self.prefix_length,
            )
        elif self.mapping_type == "transformer":
            self.mapper = TransformerMapper(
                clip_dim=self.clip_dim,
                gpt_embedding_dim=self.gpt_embedding_dim,
                prefix_length=self.prefix_length,
                prefix_length_clip=self.prefix_length_clip,
                num_layers=num_layers,
                num_heads=num_heads,
                dropout=dropout,
            )
        else:
            raise ValueError("mapping_type must be either 'mlp' or 'transformer'.")

        if self.freeze_gpt2:
            for param in self.gpt2.parameters():
                param.requires_grad = False

    def get_token_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.gpt2.transformer.wte(token_ids)

    def forward(
        self,
        clip_features: torch.Tensor,
        caption_ids: torch.Tensor,
        caption_attention_mask: Optional[torch.Tensor] = None,
    ) -> ClipCapOutput:
        """
        Compute training loss.

        Important:
            Labels include prefix positions as -100, so loss is only computed
            on caption tokens.

        Because GPT-2 shifts labels internally, the first caption token is
        predicted from the visual prefix.
        """
        clip_features = clip_features.float()
        caption_ids = caption_ids.long()

        batch_size = clip_features.size(0)
        device = clip_features.device

        if caption_attention_mask is None:
            caption_attention_mask = (caption_ids != self.pad_token_id).long()
        else:
            caption_attention_mask = caption_attention_mask.long()

        prefix_embeddings = self.mapper(clip_features)
        caption_embeddings = self.get_token_embeddings(caption_ids)

        inputs_embeds = torch.cat(
            [prefix_embeddings, caption_embeddings],
            dim=1,
        )

        prefix_attention_mask = torch.ones(
            batch_size,
            self.prefix_length,
            dtype=caption_attention_mask.dtype,
            device=device,
        )

        attention_mask = torch.cat(
            [prefix_attention_mask, caption_attention_mask],
            dim=1,
        )

        prefix_labels = torch.full(
            (batch_size, self.prefix_length),
            fill_value=-100,
            dtype=torch.long,
            device=device,
        )

        caption_labels = caption_ids.clone()
        caption_labels = caption_labels.masked_fill(
            caption_attention_mask == 0,
            -100,
        )

        labels = torch.cat(
            [prefix_labels, caption_labels],
            dim=1,
        )

        outputs = self.gpt2(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )

        return ClipCapOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            prefix_embeddings=prefix_embeddings,
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        clip_features: torch.Tensor,
        max_new_tokens: int = 30,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Simple greedy generation.

        Returns:
            generated token ids: [B, <= max_new_tokens]

        This intentionally avoids beam search for now, because greedy decoding
        is easier to debug. Beam search can be added in the trainer/eval file.
        """
        self.eval()

        clip_features = clip_features.float()
        device = clip_features.device
        batch_size = clip_features.size(0)

        if eos_token_id is None:
            eos_token_id = self.gpt2.config.eos_token_id

        eos_token_id = int(eos_token_id)

        prefix_embeddings = self.mapper(clip_features)

        generated_ids = []
        input_embeddings = prefix_embeddings

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(int(max_new_tokens)):
            outputs = self.gpt2(
                inputs_embeds=input_embeddings,
                return_dict=True,
            )

            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1)

            next_token = next_token.masked_fill(finished, eos_token_id)
            generated_ids.append(next_token)

            finished = finished | (next_token == eos_token_id)

            next_token_embedding = self.get_token_embeddings(
                next_token.unsqueeze(1)
            )

            input_embeddings = torch.cat(
                [input_embeddings, next_token_embedding],
                dim=1,
            )

            if bool(finished.all()):
                break

        if not generated_ids:
            return torch.empty(batch_size, 0, dtype=torch.long, device=device)

        return torch.stack(generated_ids, dim=1)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable

        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(frozen),
        }

    def print_trainable_parameters(self) -> None:
        counts = self.count_parameters()
        total = counts["total"]
        trainable = counts["trainable"]
        frozen = counts["frozen"]

        ratio = 100.0 * trainable / max(total, 1)

        print(f"[OK] Total parameters:     {total:,}")
        print(f"[OK] Trainable parameters: {trainable:,} ({ratio:.2f}%)")
        print(f"[OK] Frozen parameters:    {frozen:,}")


def build_clipcap_transformer_frozen_gpt2(
    clip_dim: int = 512,
    gpt2_name: str = "gpt2",
    pad_token_id: Optional[int] = None,
) -> ClipCapModel:
    """
    Recommended main reproduction setting:
        CLIP frozen outside this module
        GPT-2 frozen
        train Transformer mapper only
    """
    return ClipCapModel(
        clip_dim=clip_dim,
        gpt2_name=gpt2_name,
        prefix_length=40,
        prefix_length_clip=40,
        mapping_type="transformer",
        num_layers=8,
        num_heads=8,
        dropout=0.1,
        freeze_gpt2=True,
        pad_token_id=pad_token_id,
    )


def build_clipcap_mlp_gpt2_tuning(
    clip_dim: int = 512,
    gpt2_name: str = "gpt2",
    pad_token_id: Optional[int] = None,
) -> ClipCapModel:
    """
    Optional second variant:
        CLIP frozen outside this module
        GPT-2 fine-tuned
        train MLP mapper + GPT-2
    """
    return ClipCapModel(
        clip_dim=clip_dim,
        gpt2_name=gpt2_name,
        prefix_length=10,
        prefix_length_clip=10,
        mapping_type="mlp",
        freeze_gpt2=False,
        pad_token_id=pad_token_id,
    )


__all__ = [
    "ClipCapOutput",
    "MLPMapper",
    "TransformerMapper",
    "ClipCapModel",
    "build_clipcap_transformer_frozen_gpt2",
    "build_clipcap_mlp_gpt2_tuning",
]