# Image Captioning with Attention and Visual Explainability

This repository contains the source code for an image captioning project developed for IT3190 - Introduction to Machine Learning and Data Mining.

## Overview

The project studies multiple image captioning approaches, including:

- ResNet + LSTM
- ResNet + Attention LSTM
- ClipCap-style captioning
- BLIP-based captioning
- Qwen3-VL-Embedding / VLM embedding based captioning
- Visual explainability for captioning models

## Datasets

Experiments are conducted on:

- MS COCO
- Flickr8k
- Flickr30k

Datasets are not included in this repository. Please download them manually and place them under the expected data directory.

## Repository Structure

```text
models/          Model definitions
data_modules/    Dataset and dataloader modules
scripts/         Training, evaluation, preprocessing scripts
xai/             Explainability utilities
app/             Demo UI/backend if available
results/         Lightweight evaluation summaries
configs/         Experiment configuration files