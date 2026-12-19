# ESRGAN Studio — Josjis

Aplikasi Image Super-Resolution ×4 berbasis PyTorch dan Streamlit.

## Features

- Bicubic interpolation
- RRDBNet-L1 inference
- ESRGAN-Best inference
- ESRGAN-Final inference
- Image comparison and zoom
- PNG download
- Optional ground truth evaluation

## Installation

```bash
pip install -r requirements.txt
```

## Run Application

```bash
python -m streamlit run demo/app.py
```

## Model Architecture

- Architecture: RRDBNet
- RRDB Blocks: 8
- Parameters: 5,906,627
- Upscale Factor: ×4
- Training Dataset: DIV2K
- Framework: PyTorch

## Deployment

This application is configured for CPU inference on
Streamlit Community Cloud, with a maximum input
resolution of 256 × 256 pixels.

All generator weights were trained by the Josjis team.