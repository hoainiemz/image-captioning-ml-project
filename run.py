# eval/inspect_clipcap_checkpoint.py

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


# ============================================================
# Project root
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[0]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from models.clipcap_model import build_clipcap_transformer_frozen_gpt2


# ============================================================
# Config
# ============================================================

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "transformer_weights.pt"
OUTPUT_PATH = PROJECT_ROOT / "runs" / "debug" / "clipcap_transformer_checkpoint_inspection.txt"

CLIP_DIM = 512
GPT2_NAME = "gpt2"
PAD_TOKEN_ID = 50256

DEVICE = "cpu"


# ============================================================
# Helpers
# ============================================================

def unwrap_checkpoint(obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ["model_state_dict", "state_dict", "model", "net"]:
            if key in obj and isinstance(obj[key], dict):
                return obj[key]

    if isinstance(obj, dict):
        tensor_items = {k: v for k, v in obj.items() if torch.is_tensor(v)}
        if len(tensor_items) > 0:
            return tensor_items

    raise TypeError(f"Cannot unwrap checkpoint type: {type(obj)}")


def shape_str(x: torch.Tensor) -> str:
    return str(tuple(x.shape))


def top_prefix(key: str, n: int = 1) -> str:
    parts = str(key).split(".")
    return ".".join(parts[:n])


def normalize_key_for_current_model(key: str) -> str:
    key = str(key)

    if key.startswith("module."):
        key = key[len("module.") :]

    # Original ClipCap-style naming often uses gpt / clip_project.
    if key.startswith("gpt."):
        key = "gpt2." + key[len("gpt.") :]

    if key.startswith("clip_project."):
        key = "mapper." + key[len("clip_project.") :]

    return key


def count_layers(keys: List[str]) -> Dict[str, List[int]]:
    patterns = {
        "raw_clip_project_model_layers": r"clip_project\.model\.layers\.(\d+)",
        "raw_clip_project_transformer_layers": r"clip_project\.transformer\.layers\.(\d+)",
        "raw_mapper_transformer_layers": r"mapper\.transformer\.layers\.(\d+)",
        "norm_mapper_transformer_layers": r"mapper\.transformer\.layers\.(\d+)",
        "raw_gpt_layers": r"gpt\.transformer\.h\.(\d+)",
        "raw_gpt2_layers": r"gpt2\.transformer\.h\.(\d+)",
    }

    out: Dict[str, List[int]] = {}

    for name, pattern in patterns.items():
        found = set()
        for key in keys:
            m = re.search(pattern, key)
            if m:
                found.add(int(m.group(1)))
        if found:
            out[name] = sorted(found)

    return out


def write_lines(lines: List[str]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"[OK] Wrote inspection report -> {OUTPUT_PATH}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    lines: List[str] = []

    lines.append("=" * 100)
    lines.append("CLIPCAP CHECKPOINT INSPECTION")
    lines.append("=" * 100)
    lines.append(f"checkpoint: {CHECKPOINT_PATH}")
    lines.append("")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    lines.append(f"checkpoint object type: {type(ckpt)}")
    if isinstance(ckpt, dict):
        lines.append(f"top-level keys ({len(ckpt)}):")
        for k in list(ckpt.keys())[:100]:
            v = ckpt[k]
            if torch.is_tensor(v):
                lines.append(f"  {k}: tensor {shape_str(v)}")
            else:
                lines.append(f"  {k}: {type(v)}")
    lines.append("")

    raw_state = unwrap_checkpoint(ckpt)
    raw_keys = list(raw_state.keys())

    lines.append("=" * 100)
    lines.append("RAW CHECKPOINT STATE_DICT SUMMARY")
    lines.append("=" * 100)
    lines.append(f"raw tensor keys: {len(raw_keys)}")
    lines.append("")

    lines.append("Top-level prefix count:")
    for k, v in Counter(top_prefix(k, 1) for k in raw_keys).most_common(50):
        lines.append(f"  {k}: {v}")
    lines.append("")

    lines.append("Two-level prefix count:")
    for k, v in Counter(top_prefix(k, 2) for k in raw_keys).most_common(80):
        lines.append(f"  {k}: {v}")
    lines.append("")

    lines.append("Detected layer indices:")
    detected = count_layers(raw_keys)
    if not detected:
        lines.append("  none")
    else:
        for name, idxs in detected.items():
            lines.append(f"  {name}: {idxs}")
    lines.append("")

    lines.append("First 120 raw keys:")
    for k in raw_keys[:120]:
        lines.append(f"  {k}: {shape_str(raw_state[k])}")
    lines.append("")

    # Build current model.
    model = build_clipcap_transformer_frozen_gpt2(
        clip_dim=CLIP_DIM,
        gpt2_name=GPT2_NAME,
        pad_token_id=PAD_TOKEN_ID,
    )

    model_state = model.state_dict()
    model_keys = list(model_state.keys())

    lines.append("=" * 100)
    lines.append("CURRENT LOCAL CLIPCAP MODEL SUMMARY")
    lines.append("=" * 100)
    lines.append(f"model tensor keys: {len(model_keys)}")
    lines.append("")

    lines.append("Current model prefix count:")
    for k, v in Counter(top_prefix(k, 2) for k in model_keys).most_common(80):
        lines.append(f"  {k}: {v}")
    lines.append("")

    mapper_model_keys = [k for k in model_keys if k.startswith("mapper.")]
    gpt2_model_keys = [k for k in model_keys if k.startswith("gpt2.")]

    lines.append(f"current mapper keys: {len(mapper_model_keys)}")
    lines.append(f"current gpt2 keys: {len(gpt2_model_keys)}")
    lines.append("")

    # Compare after naive normalization.
    normalized_state: Dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        normalized_state[normalize_key_for_current_model(k)] = v

    compatible = {}
    shape_mismatch = []
    unexpected = []

    for k, v in normalized_state.items():
        if k not in model_state:
            unexpected.append(k)
        elif tuple(v.shape) != tuple(model_state[k].shape):
            shape_mismatch.append((k, shape_str(v), shape_str(model_state[k])))
        else:
            compatible[k] = v

    missing = [k for k in model_keys if k not in compatible]

    mapper_loaded = [k for k in compatible if k.startswith("mapper.")]
    mapper_missing = [k for k in mapper_model_keys if k not in compatible]
    mapper_unexpected = [k for k in unexpected if k.startswith("mapper.")]

    gpt2_loaded = [k for k in compatible if k.startswith("gpt2.")]
    gpt2_missing = [k for k in gpt2_model_keys if k not in compatible]

    lines.append("=" * 100)
    lines.append("COMPARISON AFTER SIMPLE KEY NORMALIZATION")
    lines.append("=" * 100)
    lines.append(f"compatible total: {len(compatible)}")
    lines.append(f"missing total: {len(missing)}")
    lines.append(f"unexpected total: {len(unexpected)}")
    lines.append(f"shape mismatch total: {len(shape_mismatch)}")
    lines.append("")
    lines.append(f"mapper loaded: {len(mapper_loaded)} / {len(mapper_model_keys)}")
    lines.append(f"mapper missing: {len(mapper_missing)} / {len(mapper_model_keys)}")
    lines.append(f"mapper unexpected: {len(mapper_unexpected)}")
    lines.append("")
    lines.append(f"gpt2 loaded: {len(gpt2_loaded)} / {len(gpt2_model_keys)}")
    lines.append(f"gpt2 missing: {len(gpt2_missing)} / {len(gpt2_model_keys)}")
    lines.append("")

    lines.append("First 80 loaded mapper keys:")
    for k in mapper_loaded[:80]:
        lines.append(f"  {k}: {shape_str(model_state[k])}")
    lines.append("")

    lines.append("First 120 missing mapper keys:")
    for k in mapper_missing[:120]:
        lines.append(f"  {k}: expected {shape_str(model_state[k])}")
    lines.append("")

    lines.append("First 120 unexpected normalized keys:")
    for k in unexpected[:120]:
        v = normalized_state[k]
        lines.append(f"  {k}: checkpoint {shape_str(v)}")
    lines.append("")

    lines.append("First 80 shape mismatches:")
    for k, ckpt_shape, model_shape in shape_mismatch[:80]:
        lines.append(f"  {k}: checkpoint {ckpt_shape} vs model {model_shape}")
    lines.append("")

    lines.append("=" * 100)
    lines.append("INTERPRETATION HINTS")
    lines.append("=" * 100)
    lines.append(
        "If raw keys look like clip_project.model.layers.* but current model expects "
        "mapper.transformer.layers.*, the checkpoint probably uses the original ClipCap custom Transformer, "
        "not this local nn.TransformerEncoder implementation."
    )
    lines.append(
        "If mapper_loaded is far below mapper total, strict=False loading is not valid for evaluation."
    )
    lines.append(
        "If mapper_loaded is nearly all mapper keys but metrics are bad, then check CLIP feature normalization and decoding."
    )

    write_lines(lines)

    print("\n".join(lines[-20:]))


if __name__ == "__main__":
    main()