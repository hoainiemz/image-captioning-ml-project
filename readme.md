# Image Captioning with Attention and Visual Explainability

This repository contains the source code for an image captioning project for **IT3190 - Introduction to Machine Learning and Data Mining**.

The project implements and compares several image captioning approaches:

- **ResNet50 + LSTM**
- **ResNet50 + Adaptive Attention LSTM**
- **Feature-based ResNet50 + LSTM**
- **ClipCap-style CLIP + GPT-2**
- **BLIP image captioning**
- **Qwen3-VL-Embedding based captioning**
- **Visual explainability** for selected captioning models through attention maps, Grad-CAM, and token-level visual attribution

The project also includes a small **FastAPI backend** and **React/Vite frontend** for interactive caption generation and visual explanation.

---

## 1. Repository Structure

```text
image-captioning-coco/
├── backend/                 # FastAPI backend for demo and XAI inference
│   ├── app.py
│   ├── registry.py
│   └── backend_models/
├── frontend/                # React + Vite frontend
│   ├── src/
│   └── package.json
├── datamodules/             # COCO, Flickr8k, Flickr30k dataloaders and feature caches
├── models/                  # Captioning model definitions
├── trainer/                 # Training scripts
├── eval/                    # Evaluation and metric scripts
├── checkpoints/             # Model checkpoints, not committed to Git
├── datasets/                # Dataset / processed files, not committed to Git
├── runs/                    # Training logs, predictions, metrics, not committed to Git
├── checkpoint_utils.py
├── inference_utils.py
└── run.py
```

Large files such as datasets, processed features, checkpoints, and run outputs are intentionally ignored by Git. They should be downloaded or copied separately.

---

## 2. Environment Setup

### 2.1. Python environment

From the project root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install core dependencies:

```bash
pip install torch torchvision
pip install transformers sentence-transformers qwen-vl-utils accelerate
pip install pillow numpy pandas tqdm matplotlib scikit-learn
pip install fastapi "uvicorn[standard]" python-multipart
pip install pycocoevalcap
```

For CUDA-specific PyTorch installation, use the command recommended on the official PyTorch installation page for your CUDA version.

### 2.2. Extra notes for metrics

The metric scripts use `pycocoevalcap` for BLEU, METEOR, ROUGE-L, and CIDEr. If METEOR fails because of Java or environment issues, open the corresponding metric script and set:

```python
USE_METEOR = False
```

or:

```python
COMPUTE_METEOR = False
```

depending on the script.

### 2.3. Frontend environment

The frontend uses React + Vite. Install Node.js first, then run:

```bash
cd frontend
npm install
```

---

## 3. Dataset and Checkpoint Layout

The training and evaluation scripts use hard-coded paths near the top of each file. Before running a script, check and edit these constants if needed.

Common expected paths:

```text
/content/coco2017/
├── train2017/
├── val2017/
├── annotations/
│   ├── captions_train2017.json
│   └── captions_val2017.json
└── processed/

/content/flickr8k/
├── Images/
├── captions.txt
└── processed/

# or original Flickr8k layout
/content/flickr8k/
├── Flickr8k_Dataset/
├── Flickr8k.token.txt
├── Flickr_8k.trainImages.txt
├── Flickr_8k.devImages.txt
├── Flickr_8k.testImages.txt
└── processed/

/content/flickr30k/
└── processed/
    ├── train_images.jsonl
    ├── val_images.jsonl
    └── test_images.jsonl
```

For the web demo, the backend expects these checkpoint files by default:

```text
checkpoints/
├── resnet-lstm.pt
├── resnet_lstm_adaptive_attention.pt
└── clipcap.pt
```

The backend also expects the COCO vocabulary file:

```text
datasets/coco2017/processed/vocab.json
```

---

## 4. Run the Backend

From the project root:

```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

Useful backend endpoints:

```text
GET  /health
GET  /models
POST /caption-xai
```

Quick health check:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

The backend loads models lazily. The first inference may take longer because the selected checkpoint, tokenizer, and vision/language models must be loaded into memory.

---

## 5. Run the Frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite will usually start at:

```text
http://localhost:5173
```

The frontend currently calls the backend at:

```javascript
const API_BASE = "http://127.0.0.1:8000";
```

If the backend runs on another host or port, edit this value in:

```text
frontend/src/App.jsx
```

---

## 6. Interactive Demo Workflow

1. Start the backend.
2. Start the frontend.
3. Open the frontend in the browser.
4. Upload an image.
5. Select a model.
6. Adjust decoding options:
   - `Top-k`: number of candidate words shown per timestep
   - `Beam`: beam width for beam search
   - `Max len`: maximum generated caption length
7. Select or confirm the crop region.
8. Click **Generate**.
9. Hover or click generated tokens to inspect token-level visual explanation.

Available backend model IDs are defined in `backend/registry.py`:

```text
adaptive_attention_coco
resnet_lstm_coco
clipcap_vit_coco
```

---

## 7. Training Models

Most training scripts are self-contained. They do not use command-line arguments by default. Open the script first, check the constants near the top, then run it.

### 7.1. Train ResNet50 feature-based LSTM on COCO

This is the lightweight feature-based baseline. It uses precomputed ResNet features.

```bash
python trainer/resnet_feature_trainer_coco.py
```

Default important constants:

```python
COCO_ROOT = "/content/coco2017"
PROCESSED_DIR = "/content/coco2017/processed"
OUTPUT_DIR = "/content/coco2017/runs/resnet50_lstm"
```

Output:

```text
/content/coco2017/runs/resnet50_lstm/best.pt
```

### 7.2. Train full ResNet50 + LSTM on COCO

```bash
python trainer/resnet_lstm_trainer_coco.py
```

Default output:

```text
/content/coco2017/runs/resnet50_lstm_full/best.pt
```

This script can initialize from a feature-based checkpoint through:

```python
INIT_CHECKPOINT = "/content/coco2017/runs/resnet50_lstm/best.pt"
```

Set it to `None` if you want to train from scratch.

### 7.3. Train ResNet50 + Adaptive Attention on COCO

```bash
python trainer/resnet_lstm_adaptive_attention_trainer_coco.py
```

Default output:

```text
/content/coco2017/runs/resnet50_adaptive_attention_full/best.pt
```

Important note: this script may resume from an existing checkpoint by default:

```python
RESUME_CHECKPOINT = "/content/coco2017/runs/resnet50_adaptive_attention_full/best.pt"
```

Set it to `None` for a fresh run.

### 7.4. Train ClipCap on COCO

```bash
python trainer/clipcap_trainer_coco.py
```

Default output:

```text
/content/coco2017/runs/clipcap_transformer/best.pt
/content/coco2017/runs/clipcap_transformer/latest.pt
```

The script uses:

```python
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
GPT2_NAME = "gpt2"
CAPTION_MODE = "all"
```

### 7.5. Train Qwen3-VL-Embedding captioner on COCO

```bash
python trainer/qwen3vl_embedding_cap_trainer_coco.py
```

Default model:

```python
QWEN3VL_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
```

This model is heavier than the ResNet and CLIP-based baselines. Use a GPU with enough VRAM and keep `feature_batch_size` small when extracting Qwen features.

### 7.6. Fine-tune on Flickr30k

Available Flickr30k training scripts:

```bash
python trainer/resnet_feature_trainer_flickr30k.py
python trainer/resnet_lstm_trainer_flickr30k.py
python trainer/resnet_lstm_adaptive_attention_trainer_flickr30k.py
python trainer/clipcap_trainer_flickr30k.py
python trainer/qwen3vl_clipcap_trainer_flickr30k.py
```

These scripts are configured around:

```python
FLICKR30K_ROOT = Path("/content/flickr30k")
FLICKR30K_PROCESSED_DIR = Path("/content/flickr30k/processed")
```

They write checkpoints, histories, configs, and sometimes prediction JSONL files under:

```text
runs/
```

---

## 8. Evaluation

Evaluation is usually a two-step process:

1. Generate prediction `.jsonl` files.
2. Compute caption metrics from those `.jsonl` files.

### 8.1. Generate COCO validation predictions

```bash
python eval/eval_resnet_lstm_coco.py
python eval/eval_adaptive_attention_coco.py
python eval/eval_clipcap_coco.py
python eval/eval_clipcap_official_transformer_coco.py
python eval/eval_blip_coco.py
```

Outputs are written to:

```text
runs/eval_outputs/coco_val/
```

### 8.2. Generate Flickr8k test predictions

```bash
python eval/eval_resnet_lstm_flickr8k.py
python eval/eval_adaptive_attention_flickr8k.py
python eval/eval_featured_resnet_lstm_flickr8k.py
python eval/eval_clipcap_flickr8k.py
python eval/eval_clipcap_official_transformer_flickr8k.py
python eval/eval_blip_flickr8k.py
python eval/eval_qwen3vl_cap_flickr8k.py
```

Outputs are written to:

```text
runs/eval_outputs/flickr8k_test/
```

### 8.3. Generate Flickr30k test predictions

Some Flickr30k trainer scripts already produce final test predictions. BLIP also has a separate evaluation script:

```bash
python eval/eval_blip_flickr30k.py
```

Outputs are written to:

```text
runs/eval_outputs/flickr30k_test/
```

### 8.4. Compute caption metrics

COCO:

```bash
python eval/compute_caption_metrics_coco.py
```

Flickr8k:

```bash
python eval/compute_caption_metrics_flickr8k.py
```

Flickr30k:

```bash
python eval/compute_caption_metrics_flickr30k.py
```

Metric summaries are saved under:

```text
runs/metrics/
├── coco_val/
├── flickr8k_test/
└── flickr30k_test/
```

Each folder contains:

```text
metrics_summary.json
metrics_summary.csv
per_run/
```

### 8.5. Compute Qwen3-VL cosine similarity

The repository also includes cosine-similarity evaluation scripts using Qwen3-VL embedding space:

```bash
python eval/compute_qwen3vl_cosine_coco.py
python eval/compute_qwen3vl_cosine_flickr8k.py
python eval/compute_qwen3vl_cosine_flickr30k.py
```

These scripts also contain hard-coded paths near the top. Edit dataset roots, prediction directories, and output directories before running.

---

## 9. Common Output Files

Predictions:

```text
runs/eval_outputs/
├── coco_val/*.jsonl
├── flickr8k_test/*.jsonl
└── flickr30k_test/*.jsonl
```

Metrics:

```text
runs/metrics/
├── coco_val/metrics_summary.json
├── coco_val/metrics_summary.csv
├── flickr8k_test/metrics_summary.json
├── flickr8k_test/metrics_summary.csv
├── flickr30k_test/metrics_summary.json
└── flickr30k_test/metrics_summary.csv
```

Checkpoints:

```text
checkpoints/
runs/*/checkpoints/
```

---

## 10. Practical Run Order

A recommended full workflow is:

```bash
# 1. Prepare environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `requirements.txt` is not available, install the dependencies listed in Section 2.

```bash
# 2. Prepare datasets / processed files
# Copy or extract COCO, Flickr8k, Flickr30k into the expected folders.

# 3. Train models
python trainer/resnet_feature_trainer_coco.py
python trainer/resnet_lstm_trainer_coco.py
python trainer/resnet_lstm_adaptive_attention_trainer_coco.py
python trainer/clipcap_trainer_coco.py

# 4. Evaluate
python eval/eval_resnet_lstm_coco.py
python eval/eval_adaptive_attention_coco.py
python eval/eval_clipcap_coco.py
python eval/eval_blip_coco.py

# 5. Compute metrics
python eval/compute_caption_metrics_coco.py

# 6. Run web demo
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
cd frontend && npm run dev
```

---

## 11. Troubleshooting

### Backend cannot find checkpoint

Check that the required `.pt` files exist in:

```text
checkpoints/
```

Also check `backend/registry.py` because checkpoint paths are defined there.

### Backend cannot find vocabulary

Check:

```text
datasets/coco2017/processed/vocab.json
```

If missing, run the appropriate COCO datamodule or training script to rebuild processed files.

### Frontend cannot connect to backend

Make sure the backend is running at:

```text
http://127.0.0.1:8000
```

If using another address, edit:

```text
frontend/src/App.jsx
```

### CUDA out of memory

Reduce batch size in the script constants:

```python
BATCH_SIZE = ...
FEATURE_BATCH_SIZE = ...
```

For Qwen3-VL-Embedding, start with a very small `FEATURE_BATCH_SIZE`, for example `1` or `2`.

### METEOR or pycocoevalcap error

Install `pycocoevalcap`:

```bash
pip install pycocoevalcap
```

If METEOR still fails, disable METEOR in the metric script.

### Windows path issues

Some scripts contain Colab, Kaggle, or local Windows paths. Edit constants such as:

```python
PROJECT_ROOT
COCO_ROOT
FLICKR8K_ROOT
FLICKR30K_ROOT
CHECKPOINT_PATH
OUTPUT_PATH
```

before running.

---

## 12. Notes for GitHub

The repository `.gitignore` excludes large and generated artifacts:

```text
datasets/
checkpoints/
runs/
*.pt
*.pth
*.ckpt
*.safetensors
*.zip
```

This is intentional. Do not commit datasets or model weights directly to GitHub. Store them separately, for example in Google Drive, Kaggle Dataset, Hugging Face Hub, or GitHub Releases if the file size is acceptable.

