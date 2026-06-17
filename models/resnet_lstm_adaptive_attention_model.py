from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50
from tqdm.auto import tqdm


@dataclass
class TrainConfig:
    vocab_size: int
    pad_id: int
    start_id: int
    end_id: int

    # Paper-aligned defaults from Lu et al. CVPR 2017, adjusted to ResNet50 full finetune.
    embed_dim: int = 512
    hidden_dim: int = 512
    attention_dim: int = 512
    dropout: float = 0.5

    epochs: int = 50
    batch_size: int = 80
    language_lr: float = 5e-4
    cnn_lr: float = 1e-5
    adam_beta1: float = 0.8
    adam_beta2: float = 0.999
    weight_decay: float = 0.0
    grad_clip: float = 5.0
    early_stop_patience: int = 6
    use_amp: bool = True

    checkpoint_path: str = "/content/coco2017/runs/resnet50_adaptive_attention/best.pt"
    resume: bool = True
    device: str = "cuda"


class ResNet50GridEncoder(nn.Module):
    """ResNet50 encoder that returns 7x7-ish grid features and global average features."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])
        self.out_channels = 2048

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        features = self.cnn(images)  # [B, 2048, H, W]
        bsz, channels, height, width = features.shape
        grid = features.flatten(2).transpose(1, 2).contiguous()  # [B, K, 2048]
        global_feature = grid.mean(dim=1)  # [B, 2048]
        return grid, global_feature, (height, width)


class AdaptiveAttentionCaptioner(nn.Module):
    """
    ResNet50 full-finetune + LSTM + adaptive attention with visual sentinel.

    Training input:
        input_ids: caption ids excluding the final target token, usually captions[:, :-1]
    Output:
        logits: [B, T, vocab_size], predicting captions[:, 1:]
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        attention_dim: int = 512,
        dropout: float = 0.5,
        pretrained_encoder: bool = True,
    ):
        super().__init__()
        if hidden_dim != attention_dim:
            raise ValueError("This implementation expects hidden_dim == attention_dim for c_hat + h_t.")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim

        self.encoder = ResNet50GridEncoder(pretrained=pretrained_encoder)

        self.spatial_proj = nn.Linear(2048, attention_dim)
        self.global_proj = nn.Linear(2048, attention_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTMCell(embed_dim + attention_dim, hidden_dim)

        # Spatial attention: z_t = w_h^T tanh(W_v V + W_g h_t)
        self.att_v = nn.Linear(attention_dim, attention_dim, bias=False)
        self.att_h = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.att_score = nn.Linear(attention_dim, 1, bias=False)

        # Visual sentinel: s_t = g_t * tanh(m_t), g_t = sigmoid(W_x x_t + W_h h_{t-1})
        self.sentinel_x = nn.Linear(embed_dim + attention_dim, hidden_dim)
        self.sentinel_h = nn.Linear(hidden_dim, hidden_dim)
        self.sentinel_proj = nn.Linear(hidden_dim, attention_dim, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

        self._init_new_layers()

    def _init_new_layers(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.uniform_(module.weight, -0.1, 0.1)

    def encode_images(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        grid_raw, global_raw, grid_hw = self.encoder(images)
        spatial_features = F.relu(self.spatial_proj(grid_raw))  # [B, K, D]
        global_feature = F.relu(self.global_proj(global_raw))  # [B, D]
        return spatial_features, global_feature, grid_hw

    def decode_step(
        self,
        token_ids: torch.Tensor,
        spatial_features: torch.Tensor,
        global_feature: torch.Tensor,
        h_prev: torch.Tensor,
        m_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        word_embed = self.embedding(token_ids)
        x_t = torch.cat([word_embed, global_feature], dim=-1)

        h_t, m_t = self.lstm(x_t, (h_prev, m_prev))

        sentinel_gate = torch.sigmoid(self.sentinel_x(x_t) + self.sentinel_h(h_prev))
        sentinel = sentinel_gate * torch.tanh(m_t)  # [B, H]

        h_att = self.att_h(h_t).unsqueeze(1)  # [B, 1, D]
        image_energy = torch.tanh(self.att_v(spatial_features) + h_att)
        image_scores = self.att_score(image_energy).squeeze(-1)  # [B, K]

        sentinel_energy = torch.tanh(self.sentinel_proj(sentinel) + self.att_h(h_t))
        sentinel_score = self.att_score(sentinel_energy).squeeze(-1).unsqueeze(1)  # [B, 1]

        alpha_hat = torch.softmax(torch.cat([image_scores, sentinel_score], dim=1), dim=1)
        image_alpha = alpha_hat[:, :-1]  # sum = 1 - beta_t
        beta_t = alpha_hat[:, -1]  # sentinel probability

        context_hat = torch.sum(image_alpha.unsqueeze(-1) * spatial_features, dim=1)
        context_hat = context_hat + beta_t.unsqueeze(-1) * sentinel

        logits = self.output(self.dropout(context_hat + h_t))
        return logits, h_t, m_t, image_alpha, beta_t

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        return_attention: bool = False,
    ):
        spatial_features, global_feature, grid_hw = self.encode_images(images)
        batch_size, seq_len = input_ids.shape

        h_t = images.new_zeros(batch_size, self.hidden_dim)
        m_t = images.new_zeros(batch_size, self.hidden_dim)

        logits_steps: List[torch.Tensor] = []
        attention_steps: List[torch.Tensor] = []
        beta_steps: List[torch.Tensor] = []

        for t in range(seq_len):
            logits, h_t, m_t, image_alpha, beta_t = self.decode_step(
                input_ids[:, t], spatial_features, global_feature, h_t, m_t
            )
            logits_steps.append(logits)
            if return_attention:
                attention_steps.append(image_alpha)
                beta_steps.append(beta_t)

        logits = torch.stack(logits_steps, dim=1)

        if not return_attention:
            return logits

        height, width = grid_hw
        attentions = torch.stack(attention_steps, dim=1).reshape(batch_size, seq_len, height, width)
        betas = torch.stack(beta_steps, dim=1)
        return {
            "logits": logits,
            "attentions": attentions,
            "sentinel_probs": betas,
            "visual_grounding_probs": 1.0 - betas,
        }

    @torch.no_grad()
    def greedy_decode(self, images: torch.Tensor, start_id: int, end_id: int, max_len: int = 20) -> torch.Tensor:
        self.eval()
        spatial_features, global_feature, _ = self.encode_images(images)
        batch_size = images.size(0)
        h_t = images.new_zeros(batch_size, self.hidden_dim)
        m_t = images.new_zeros(batch_size, self.hidden_dim)

        token_ids = torch.full((batch_size,), start_id, dtype=torch.long, device=images.device)
        generated = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=images.device)

        for _ in range(max_len):
            logits, h_t, m_t, _, _ = self.decode_step(token_ids, spatial_features, global_feature, h_t, m_t)
            token_ids = logits.argmax(dim=-1)
            generated.append(token_ids)
            finished |= token_ids.eq(end_id)
            if finished.all():
                break

        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def beam_search_decode(
        self,
        images: torch.Tensor,
        start_id: int,
        end_id: int,
        max_len: int = 20,
        beam_width: int = 3,
    ) -> torch.Tensor:
        self.eval()

        if beam_width <= 0:
            raise ValueError("beam_width must be positive.")

        spatial_features, global_feature, _ = self.encode_images(images)
        batch_size = images.size(0)

        if batch_size != 1:
            raise ValueError(
                "beam_search_decode currently supports batch_size=1. "
                "Call it once per image or extend the batching logic."
            )

        device = images.device
        beams = [
            {
                "tokens": [int(start_id)],
                "score": 0.0,
                "h": images.new_zeros(1, self.hidden_dim),
                "m": images.new_zeros(1, self.hidden_dim),
                "finished": False,
            }
        ]

        for _ in range(int(max_len)):
            candidates = []
            all_finished = True

            for beam in beams:
                if beam["finished"]:
                    candidates.append(beam)
                    continue

                all_finished = False
                token_input = torch.tensor([beam["tokens"][-1]], device=device, dtype=torch.long)
                logits, next_h, next_m, _, _ = self.decode_step(
                    token_input,
                    spatial_features,
                    global_feature,
                    beam["h"],
                    beam["m"],
                )
                log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
                top_log_probs, top_ids = torch.topk(log_probs, beam_width)

                for log_prob, token_id in zip(top_log_probs.tolist(), top_ids.tolist()):
                    candidates.append(
                        {
                            "tokens": beam["tokens"] + [int(token_id)],
                            "score": beam["score"] + float(log_prob),
                            "h": next_h.clone(),
                            "m": next_m.clone(),
                            "finished": int(token_id) == int(end_id),
                        }
                    )

            if all_finished:
                break

            candidates.sort(key=lambda item: item["score"], reverse=True)
            beams = candidates[:beam_width]

            if all(beam["finished"] for beam in beams):
                break

        best_beam = max(beams, key=lambda item: item["score"])
        return torch.tensor(best_beam["tokens"][1:], device=device, dtype=torch.long)


def make_optimizer(model: AdaptiveAttentionCaptioner, cfg: TrainConfig) -> torch.optim.Optimizer:
    encoder_params = list(model.encoder.parameters())
    decoder_params = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    return torch.optim.Adam(
        [
            {"params": encoder_params, "lr": cfg.cnn_lr},
            {"params": decoder_params, "lr": cfg.language_lr},
        ],
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        weight_decay=cfg.weight_decay,
    )


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    images = batch["images"].to(device, non_blocking=True)
    captions = batch["caption_ids"].to(device, non_blocking=True).long()
    return images, captions


def caption_loss(logits: torch.Tensor, target_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_ids.reshape(-1),
        ignore_index=pad_id,
    )


def train_one_epoch(
    model: AdaptiveAttentionCaptioner,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    cfg: TrainConfig,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    total_batches = 0

    progress = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    for batch in progress:
        images, captions = move_batch_to_device(batch, device)
        input_ids = captions[:, :-1]
        target_ids = captions[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=cfg.use_amp and device.type == "cuda"):
            logits = model(images, input_ids)
            loss = caption_loss(logits, target_ids, cfg.pad_id)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        total_batches += 1
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def validate(
    model: AdaptiveAttentionCaptioner,
    loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    epoch: int,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    progress = tqdm(loader, desc=f"val epoch {epoch}", leave=False)
    for batch in progress:
        images, captions = move_batch_to_device(batch, device)
        input_ids = captions[:, :-1]
        target_ids = captions[:, 1:]

        with autocast(enabled=cfg.use_amp and device.type == "cuda"):
            logits = model(images, input_ids)
            loss = caption_loss(logits, target_ids, cfg.pad_id)

        total_loss += float(loss.item())
        total_batches += 1
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_batches, 1)


def save_checkpoint(
    path: str,
    model: AdaptiveAttentionCaptioner,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    epoch: int,
    best_val_loss: float,
    history: List[Dict[str, float]],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "config": asdict(cfg),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
        },
        path,
    )


def maybe_load_checkpoint(
    path: str,
    model: AdaptiveAttentionCaptioner,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[int, float, List[Dict[str, float]]]:
    if not path or not os.path.exists(path):
        return 1, float("inf"), []

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
    history = list(checkpoint.get("history", []))
    print(f"Loaded checkpoint: {path} | resume from epoch {start_epoch} | best_val_loss={best_val_loss:.4f}")
    return start_epoch, best_val_loss, history


def train_model(datamodule, cfg: TrainConfig) -> Tuple[AdaptiveAttentionCaptioner, List[Dict[str, float]]]:
    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")

    model = AdaptiveAttentionCaptioner(
        vocab_size=cfg.vocab_size,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        attention_dim=cfg.attention_dim,
        dropout=cfg.dropout,
        pretrained_encoder=True,
    ).to(device)

    optimizer = make_optimizer(model, cfg)
    scaler = GradScaler(enabled=cfg.use_amp and device.type == "cuda")

    start_epoch, best_val_loss, history = (1, float("inf"), [])
    if cfg.resume:
        start_epoch, best_val_loss, history = maybe_load_checkpoint(cfg.checkpoint_path, model, optimizer, device)

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()

    bad_epochs = 0
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, cfg, device, epoch)
        val_loss = validate(model, val_loader, cfg, device, epoch)

        row = {"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        print(f"epoch={epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            bad_epochs = 0
            save_checkpoint(cfg.checkpoint_path, model, optimizer, cfg, epoch, best_val_loss, history)
            print(f"saved best checkpoint -> {cfg.checkpoint_path}")
        else:
            bad_epochs += 1
            print(f"no improvement: {bad_epochs}/{cfg.early_stop_patience}")
            if bad_epochs >= cfg.early_stop_patience:
                print("early stopping")
                break

    return model, history
