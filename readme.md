# Image Captioning with Attention and Visual Explainability

This repository contains the source code for an image captioning project developed for **IT3190 - Introduction to Machine Learning and Data Mining**.

The project focuses on building, training, evaluating, and visualizing several image captioning models. Besides generating captions, the system also provides visual explanation signals such as attention maps, Grad-CAM heatmaps, and token-level attribution.

## Description

Image captioning is a task that combines computer vision and natural language processing. Given an input image, the model generates a natural-language sentence describing the visual content of that image.

In this project, we experiment with both classical encoder-decoder models and modern vision-language models, checkpoints for demographics are available on [google drive](https://drive.google.com/drive/folders/1GfeQlr_vMGplBDHvX4Dw9AAHk4lCUxks?usp=sharing):

- **ResNet50 + LSTM**
- **ResNet50 + Adaptive Attention LSTM**
- **Feature-based ResNet50 + LSTM**
- **ClipCap-style CLIP + GPT-2**
- **BLIP**
- **Qwen3-VL-Embedding + caption decoder**

The project also includes a demo application with:

- a **FastAPI backend** for model inference and explanation;
- a **React/Vite frontend** for uploading images, selecting models, generating captions, and viewing visual explanations.

## Datasets

Experiments are conducted on:

- **MS COCO 2017**
- **Flickr8k**
- **Flickr30k**

Datasets and large processed files are not included in the repository. They should be downloaded or prepared separately and placed in the expected dataset folders.

Typical structure:

```text
datasets/
├── coco2017/
│   └── processed/
├── flickr8k/
└── flickr30k/
```

Model checkpoints should be placed under:

```text
checkpoints/
```

## Project Structure

```text
backend/        FastAPI backend and model wrappers
frontend/       React/Vite frontend
datamodules/    Dataset loaders and feature-based datamodules
models/         Model architectures
trainer/        Training scripts
eval/           Evaluation and metric scripts
checkpoints/    Model checkpoints
datasets/       Dataset and processed files
runs/           Prediction outputs, logs, and metrics
```

## Installation

Create a Python environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Install the main dependencies:

```bash
pip install torch torchvision
pip install transformers sentence-transformers qwen-vl-utils accelerate
pip install fastapi "uvicorn[standard]" python-multipart
pip install pillow numpy pandas tqdm matplotlib scikit-learn
pip install pycocoevalcap
```

Install frontend dependencies:

```bash
cd frontend
npm install
```

## Running the Demo

Start the backend from the project root:

```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

Check that the backend is running:

```bash
http://127.0.0.1:8000/health
```

Start the frontend in another terminal:

```bash
cd frontend
npm run dev
```

Open the frontend at:

```bash
http://localhost:5173
```

The demo allows users to upload an image, select a model, generate a caption, and inspect visual explanation results for each generated token.

## Training

Training scripts are placed in the `trainer/` folder.

COCO training examples:

```bash
python trainer/resnet_feature_trainer_coco.py
python trainer/resnet_lstm_trainer_coco.py
python trainer/resnet_lstm_adaptive_attention_trainer_coco.py
python trainer/clipcap_trainer_coco.py
python trainer/qwen3vl_embedding_cap_trainer_coco.py
```

Flickr30k training examples:

```bash
python trainer/resnet_feature_trainer_flickr30k.py
python trainer/resnet_lstm_trainer_flickr30k.py
python trainer/resnet_lstm_adaptive_attention_trainer_flickr30k.py
python trainer/clipcap_trainer_flickr30k.py
python trainer/qwen3vl_clipcap_trainer_flickr30k.py
```

Before running a training script, check the dataset paths, checkpoint paths, batch size, and output directory at the top of the script.

## Evaluation

Evaluation scripts are placed in the `eval/` folder.

Generate predictions:

```bash
python eval/eval_resnet_lstm_coco.py
python eval/eval_adaptive_attention_coco.py
python eval/eval_clipcap_coco.py
python eval/eval_blip_coco.py
```

For Flickr8k:

```bash
python eval/eval_resnet_lstm_flickr8k.py
python eval/eval_adaptive_attention_flickr8k.py
python eval/eval_clipcap_flickr8k.py
python eval/eval_blip_flickr8k.py
python eval/eval_qwen3vl_cap_flickr8k.py
```

Compute captioning metrics:

```bash
python eval/compute_caption_metrics_coco.py
python eval/compute_caption_metrics_flickr8k.py
python eval/compute_caption_metrics_flickr30k.py
```

Compute Qwen3-VL embedding cosine similarity:

```bash
python eval/compute_qwen3vl_cosine_coco.py
python eval/compute_qwen3vl_cosine_flickr8k.py
python eval/compute_qwen3vl_cosine_flickr30k.py
```

Metric outputs are saved in:

```text
runs/metrics/
```

Prediction files are saved in:

```text
runs/eval_outputs/
```

## Notes

Some scripts use fixed paths for Colab, Kaggle, or local machines. If the project is moved to another environment, update the path constants inside the corresponding script before running.
