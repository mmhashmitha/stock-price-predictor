# Stock Price Predictor

Lightweight stock price predictor project. This repository contains a backend and a simple frontend used for experimenting with price prediction models.

## Contents

- `main.py` - backend entrypoint
- `frontend/` - static frontend files

## Requirements

- Python 3.8+
- Create and activate the included virtual environment or your own:

```powershell
env\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run backend

Activate the virtualenv and run:

```powershell
python main.py
```

## Run frontend

Simple static server (from repo root):

```powershell
python -m http.server 5500 -d frontend
```

Then open `http://localhost:5500` in your browser.

## GitHub

This repo will be pushed to GitHub as `stock-price-predictor`.

## Notes

- If `main.py` requires additional configuration (API keys, credentials), set them up before running the backend.
