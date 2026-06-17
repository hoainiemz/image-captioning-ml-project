from __future__ import annotations

from typing import Annotated, Optional

import io
from dataclasses import asdict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from backend import path_setup  # noqa: F401
from backend.backend_models.base import DecodeOptions
from backend.registry import ModelRegistry

app = FastAPI(
    title="Image Captioning XAI Backend",
    version="0.1.0",
)

# React dev server thường chạy ở localhost:5173 nếu dùng Vite.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

registry = ModelRegistry(device=None)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def list_models():
    return {
        "models": [model.to_dict() if hasattr(model, "to_dict") else model.__dict__ for model in registry.list_models()]
    }

@app.post("/caption-xai")
async def caption_xai(
    image: UploadFile = File(...),
    selected_model_id: Annotated[str, Form(alias="model_id")] = "adaptive_attention_coco",
    top_k: int = Form(10),
    beam_width: int = Form(1),
    max_new_tokens: int = Form(30),
    crop_x1: Optional[float] = Form(None),
    crop_y1: Optional[float] = Form(None),
    crop_x2: Optional[float] = Form(None),
    crop_y2: Optional[float] = Form(None),
):
    try:
        raw = await image.read()
        pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {exc}")

    crop_box_xyxy = None
    if all(v is not None for v in [crop_x1, crop_y1, crop_x2, crop_y2]):
        crop_box_xyxy = (
            float(crop_x1),
            float(crop_y1),
            float(crop_x2),
            float(crop_y2),
        )

    options = DecodeOptions(
        top_k=top_k,
        beam_width=beam_width,
        max_new_tokens=max_new_tokens,
        crop_box_xyxy=crop_box_xyxy,
    ).sanitized()

    try:
        model = registry.get(selected_model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    try:
        result = model.predict(
            image=pil_image,
            options=options,
        )
        return result.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")