"""
resnet_lstm_caption_model.py

ResNet50 + LSTM captioning baseline inspired by Show and Tell.

Two supported modes:
    1) Raw image input:
        ResNet50LSTMCaptioner(images, caption_ids)

    2) Precomputed feature input:
        FeatureLSTMCaptioner(image_features, caption_ids)

Expected datamodule batch:
    batch["images"]:      FloatTensor [B, 3, 224, 224]
    batch["caption_ids"]: LongTensor  [B, T]

Caption format expected:
    <start> w1 w2 ... wN <end>

Training behavior:
    input  = [image_embedding, <start>, w1, ..., wN]
    target = [w1, w2, ..., wN, <end>]

So the model returns logits with shape:
    [B, T - 1, vocab_size]

Use targets:
    caption_ids[:, 1:]
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50Encoder(nn.Module):
    """
    ImageNet-pretrained ResNet50 encoder.

    Output:
        image_features: FloatTensor [B, 2048]

    By default, the ResNet backbone is frozen and used in eval mode.
    This is the recommended setting for the first Show-and-Tell-style baseline.
    """

    def __init__(
        self,
        trainable: bool = False,
    ):
        super().__init__()

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)

        # Remove final classification head.
        # Original ResNet children:
        # conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
        self.backbone = nn.Sequential(*list(model.children())[:-1])
        self.output_dim = 2048
        self.trainable = bool(trainable)

        if not self.trainable:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True):  # type: ignore[override]
        """
        Keep frozen ResNet in eval mode even when the full captioning model is set to train().
        This prevents BatchNorm statistics from changing during decoder training.
        """
        super().train(mode)
        if not self.trainable:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(
                f"images must have shape [B, 3, H, W], got {tuple(images.shape)}"
            )

        if self.trainable:
            features = self.backbone(images)
        else:
            with torch.no_grad():
                features = self.backbone(images)

        # [B, 2048, 1, 1] -> [B, 2048]
        features = features.flatten(1)
        return features


class ShowAndTellLSTMDecoder(nn.Module):
    """
    LSTM decoder for image captioning.

    The image feature vector is first projected to the same size as word embeddings.
    Then it is fed as the first LSTM input, before the caption tokens.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        image_feature_dim: int = 2048,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.image_feature_dim = int(image_feature_dim)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)

        self.image_proj = nn.Linear(self.image_feature_dim, self.embed_dim)
        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embed_dim,
            padding_idx=self.pad_id,
        )

        lstm_dropout = float(dropout) if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.classifier = nn.Linear(self.hidden_dim, self.vocab_size)

    def forward(
        self,
        image_features: torch.Tensor,
        caption_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            image_features: FloatTensor [B, image_feature_dim], usually [B, 2048].
            caption_ids: LongTensor [B, T], including <start> and <end>.

        Returns:
            logits: FloatTensor [B, T - 1, vocab_size].
                These logits should be compared with caption_ids[:, 1:].
        """
        if image_features.ndim != 2:
            raise ValueError(
                "image_features must have shape [B, image_feature_dim], "
                f"got {tuple(image_features.shape)}"
            )
        if caption_ids.ndim != 2:
            raise ValueError(
                f"caption_ids must have shape [B, T], got {tuple(caption_ids.shape)}"
            )
        if caption_ids.size(1) < 2:
            raise ValueError("caption_ids must contain at least <start> and <end>.")

        # [B, 2048] -> [B, 512] -> [B, 1, 512]
        image_embed = self.image_proj(image_features).unsqueeze(1)

        # Teacher forcing input tokens:
        # [<start>, w1, ..., wN], excluding the final <end>.
        token_inputs = caption_ids[:, :-1]
        token_embeds = self.embedding(token_inputs)  # [B, T - 1, 512]

        # [image, <start>, w1, ..., wN]
        lstm_inputs = torch.cat([image_embed, token_embeds], dim=1)  # [B, T, 512]
        lstm_outputs, _ = self.lstm(lstm_inputs)  # [B, T, hidden_dim]

        # Skip the image timestep output.
        # Outputs after token inputs predict the next caption token.
        # target = caption_ids[:, 1:]
        logits = self.classifier(lstm_outputs[:, 1:, :])  # [B, T - 1, vocab_size]
        return logits

    @torch.no_grad()
    def greedy_decode(
        self,
        image_features: torch.Tensor,
        start_id: int,
        end_id: int,
        max_len: int = 20,
    ) -> torch.Tensor:
        """
        Greedy caption generation.

        Args:
            image_features: FloatTensor [B, image_feature_dim].
            start_id: vocabulary id of <start>.
            end_id: vocabulary id of <end>.
            max_len: maximum number of generated tokens, excluding <start>.

        Returns:
            generated_ids: LongTensor [B, <= max_len].
                The returned sequence does not include <start>.
                It may include <end>.
        """
        if image_features.ndim != 2:
            raise ValueError(
                "image_features must have shape [B, image_feature_dim], "
                f"got {tuple(image_features.shape)}"
            )
        if max_len <= 0:
            raise ValueError("max_len must be positive.")

        device = image_features.device
        batch_size = image_features.size(0)

        # First feed image embedding to initialize/update the LSTM hidden state.
        image_embed = self.image_proj(image_features).unsqueeze(1)  # [B, 1, 512]
        _, hidden = self.lstm(image_embed)

        current_ids = torch.full(
            (batch_size,),
            fill_value=int(start_id),
            dtype=torch.long,
            device=device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated = []

        for _ in range(int(max_len)):
            token_embed = self.embedding(current_ids).unsqueeze(1)  # [B, 1, 512]
            output, hidden = self.lstm(token_embed, hidden)  # [B, 1, hidden_dim]
            logits = self.classifier(output.squeeze(1))  # [B, vocab_size]
            next_ids = torch.argmax(logits, dim=-1)  # [B]

            # Once a sequence has ended, keep emitting <end> for stable tensor shape.
            end_tensor = torch.full_like(next_ids, fill_value=int(end_id))
            next_ids = torch.where(finished, end_tensor, next_ids)

            generated.append(next_ids)
            finished = finished | next_ids.eq(int(end_id))
            current_ids = next_ids

            if bool(finished.all()):
                break

        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def beam_search_decode(
        self,
        image_features: torch.Tensor,
        start_id: int,
        end_id: int,
        max_len: int = 20,
        beam_width: int = 3,
    ) -> torch.Tensor:
        """
        Beam search caption generation.

        Args:
            image_features: FloatTensor [B, image_feature_dim].
            start_id: vocabulary id of <start>.
            end_id: vocabulary id of <end>.
            max_len: maximum number of generated tokens, excluding <start>.
            beam_width: number of beams to keep.

        Returns:
            generated_ids: LongTensor [B, beam_width, <= max_len].
                Shape: (batch_size, beam_width, sequence_length)
                For each batch, contains the top-beam_width sequences.
        """
        if image_features.ndim != 2:
            raise ValueError(
                "image_features must have shape [B, image_feature_dim], "
                f"got {tuple(image_features.shape)}"
            )
        if max_len <= 0:
            raise ValueError("max_len must be positive.")
        if beam_width <= 0:
            raise ValueError("beam_width must be positive.")

        device = image_features.device
        batch_size = image_features.size(0)

        # First feed image embedding to initialize LSTM hidden state
        image_embed = self.image_proj(image_features).unsqueeze(1)  # [B, 1, 512]
        _, hidden = self.lstm(image_embed)  # (h, c) each [num_layers, B, hidden_dim]

        # Expand for beam search: [B, hidden_dim] -> [B*beam_width, hidden_dim]
        # Replicate each batch element beam_width times
        hidden_h = hidden[0].repeat_interleave(beam_width, dim=1)  # [num_layers, B*beam, hidden_dim]
        hidden_c = hidden[1].repeat_interleave(beam_width, dim=1)  # [num_layers, B*beam, hidden_dim]
        hidden = (hidden_h, hidden_c)

        # Initialize sequences and scores
        # [B, beam_width] - store token IDs
        current_ids = torch.full(
            (batch_size * beam_width,),
            fill_value=int(start_id),
            dtype=torch.long,
            device=device,
        )

        # [B, beam_width] - log probabilities (cumulative scores)
        scores = torch.zeros(batch_size, beam_width, device=device)
        scores[:, 1:] = float("-inf")  # Only first beam starts, others are -inf

        # [B, beam_width, max_len] - generated sequences
        sequences = torch.full(
            (batch_size, beam_width, max_len),
            fill_value=int(end_id),
            dtype=torch.long,
            device=device,
        )

        # Track which sequences have finished
        finished = torch.zeros(batch_size, beam_width, dtype=torch.bool, device=device)

        for step in range(int(max_len)):
            # [B*beam_width, 512]
            token_embed = self.embedding(current_ids).unsqueeze(1)
            output, hidden = self.lstm(token_embed, hidden)  # [B*beam_width, 1, hidden_dim]
            logits = self.classifier(output.squeeze(1))  # [B*beam_width, vocab_size]

            # Convert logits to log probabilities
            log_probs = torch.log_softmax(logits, dim=-1)  # [B*beam_width, vocab_size]

            # Reshape for batch processing: [B, beam_width, vocab_size]
            log_probs = log_probs.view(batch_size, beam_width, -1)

            # Add to cumulative scores: [B, beam_width, vocab_size]
            new_scores = scores.unsqueeze(-1) + log_probs  # Broadcasting

            # Flatten to get top-beam_width candidates: [B, beam_width * vocab_size]
            flat_scores = new_scores.view(batch_size, -1)
            top_scores, top_ids = torch.topk(flat_scores, beam_width, dim=-1)

            # Determine which beam and which token ID
            beam_ids = top_ids // logits.size(-1)  # Which previous beam
            token_ids = top_ids % logits.size(-1)  # Which token

            # Update scores
            scores = top_scores

            # Reorder hidden states and sequences based on beam_ids
            # For each batch, gather the corresponding beams
            new_sequences = torch.full_like(sequences, fill_value=int(end_id))
            new_finished = torch.zeros_like(finished)

            for b in range(batch_size):
                for k in range(beam_width):
                    prev_beam = beam_ids[b, k].item()
                    # Copy previous sequence
                    if step > 0:
                        new_sequences[b, k, :step] = sequences[b, prev_beam, :step]
                    new_sequences[b, k, step] = token_ids[b, k].item()
                    new_finished[b, k] = finished[b, prev_beam]

            sequences = new_sequences
            finished = new_finished

            # Mark sequences that hit <end> token
            finished = finished | (token_ids == int(end_id))

            # Prepare next input: flatten beam dimension
            # [B, beam_width] -> [B*beam_width]
            current_ids = token_ids.view(-1)

            # Reorder hidden states: from [num_layers, B*beam_width, hidden_dim]
            # We need to gather according to beam_ids
            for b in range(batch_size):
                for k in range(beam_width):
                    prev_beam = beam_ids[b, k].item()
                    prev_idx = b * beam_width + prev_beam
                    curr_idx = b * beam_width + k
                    hidden[0][:, curr_idx] = hidden[0][:, prev_idx].clone()
                    hidden[1][:, curr_idx] = hidden[1][:, prev_idx].clone()

            # Stop if all beams are finished
            if bool(finished.all()):
                break

        return sequences


class FeatureLSTMCaptioner(nn.Module):
    """
    Captioning model that receives precomputed image feature vectors.

    Use this when you have already extracted ResNet features:
        image_features: [B, 2048]
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        image_feature_dim: int = 2048,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.decoder = ShowAndTellLSTMDecoder(
            vocab_size=vocab_size,
            pad_id=pad_id,
            image_feature_dim=image_feature_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(
        self,
        image_features: torch.Tensor,
        caption_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.decoder(image_features=image_features, caption_ids=caption_ids)

    @torch.no_grad()
    def generate_greedy(
        self,
        image_features: torch.Tensor,
        start_id: int,
        end_id: int,
        max_len: int = 20,
    ) -> torch.Tensor:
        return self.decoder.greedy_decode(
            image_features=image_features,
            start_id=start_id,
            end_id=end_id,
            max_len=max_len,
        )

    @torch.no_grad()
    def generate_beam_search(
        self,
        image_features: torch.Tensor,
        start_id: int,
        end_id: int,
        max_len: int = 20,
        beam_width: int = 3,
    ) -> torch.Tensor:
        """
        Beam search caption generation.
        
        Returns:
            generated_ids: LongTensor [B, beam_width, <= max_len]
        """
        return self.decoder.beam_search_decode(
            image_features=image_features,
            start_id=start_id,
            end_id=end_id,
            max_len=max_len,
            beam_width=beam_width,
        )


class ResNet50LSTMCaptioner(nn.Module):
    """
    Captioning model that receives raw images.

    Pipeline:
        images -> frozen/pretrained ResNet50 -> 2048-d feature -> LSTM decoder
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        trainable_resnet: bool = False,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = ResNet50Encoder(
            trainable=trainable_resnet,
        )
        self.decoder = ShowAndTellLSTMDecoder(
            vocab_size=vocab_size,
            pad_id=pad_id,
            image_feature_dim=self.encoder.output_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return ResNet50 features [B, 2048]."""
        return self.encoder(images)

    def forward(
        self,
        images: torch.Tensor,
        caption_ids: torch.Tensor,
    ) -> torch.Tensor:
        image_features = self.encoder(images)
        logits = self.decoder(
            image_features=image_features,
            caption_ids=caption_ids,
        )
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        images: torch.Tensor,
        start_id: int,
        end_id: int,
        max_len: int = 20,
    ) -> torch.Tensor:
        image_features = self.encoder(images)
        return self.decoder.greedy_decode(
            image_features=image_features,
            start_id=start_id,
            end_id=end_id,
            max_len=max_len,
        )

    @torch.no_grad()
    def generate_beam_search(
        self,
        images: torch.Tensor,
        start_id: int,
        end_id: int,
        max_len: int = 20,
        beam_width: int = 3,
    ) -> torch.Tensor:
        """
        Beam search caption generation on raw images.
        
        Returns:
            generated_ids: LongTensor [B, beam_width, <= max_len]
        """
        image_features = self.encoder(images)
        return self.decoder.beam_search_decode(
            image_features=image_features,
            start_id=start_id,
            end_id=end_id,
            max_len=max_len,
            beam_width=beam_width,
        )


def caption_cross_entropy_loss(
    logits: torch.Tensor,
    caption_ids: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """
    Compute captioning cross entropy loss.

    Args:
        logits: FloatTensor [B, T - 1, vocab_size]
        caption_ids: LongTensor [B, T]
        pad_id: padding token id

    Target:
        caption_ids[:, 1:]
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape [B, T-1, V], got {tuple(logits.shape)}")
    if caption_ids.ndim != 2:
        raise ValueError(f"caption_ids must have shape [B, T], got {tuple(caption_ids.shape)}")

    targets = caption_ids[:, 1:]
    if logits.size(0) != targets.size(0) or logits.size(1) != targets.size(1):
        raise ValueError(
            "logits and targets have incompatible shapes: "
            f"logits={tuple(logits.shape)}, targets={tuple(targets.shape)}"
        )

    vocab_size = logits.size(-1)
    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=int(pad_id),
    )
    return loss


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "ResNet50Encoder",
    "ShowAndTellLSTMDecoder",
    "FeatureLSTMCaptioner",
    "ResNet50LSTMCaptioner",
    "caption_cross_entropy_loss",
    "count_trainable_parameters",
    "count_total_parameters",
]
