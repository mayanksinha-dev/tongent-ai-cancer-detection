# Tongent AI Cancer Detection

## Repository structure

- `app.py`, `requirements.txt`, `keras_model.h5`, `labels.txt`: Flask/TensorFlow backend (repository root).
- `frontend/`: static website for Vercel (`index.html`, `scan.html`, `results.html`).

## Deploy backend to Render

Create a Python web service from this repository with **Root Directory** blank, **Build Command** `pip install -r requirements.txt`, **Start Command** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 1 --timeout 300 --graceful-timeout 30`, and **Health Check Path** `/health`. The included `render.yaml` documents these settings.

## Deploy frontend to Vercel

Import the same GitHub repository into Vercel and set **Root Directory** to `frontend`. Framework preset: Other. Build command: leave blank. Output directory: `.`. The scan page currently calls `https://tongent-ai-cancer-detection-2.onrender.com`; update `API_BASE_URL` near the top of `frontend/scan.html` if the Render service URL changes.

## Local backend

Install dependencies and run `python app.py`. The backend listens on port 5000 by default.

## Important medical limitation

This model provides experimental image classification only. It is not a validated medical diagnostic tool and must not be used to diagnose or rule out cancer.
