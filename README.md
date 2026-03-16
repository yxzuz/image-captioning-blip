# Web-Based Personal Gallery with BLIP Captioning

This project is a Flask-based personal gallery where users can:

- create albums
- upload multiple images into an album
- browse saved images later
- generate captions for each image
- clear one album or wipe the whole gallery

The current app is configured to use **local BLIP captioning by default** with `Salesforce/blip-image-captioning-base` through `transformers`. Hugging Face API mode is still supported, but it is optional and disabled by default.

## Features

- Album-based gallery UI
- Multi-image upload per album
- Persistent local storage in `uploads/albums/`
- Captions generated locally with BLIP by default
- Optional Hugging Face inference mode
- Clear current album button
- Clear all albums button
- Health check endpoint
- Configurable port via `.env`

## Project Structure

```text
image_captioning/
├── app.py
├── requirements.txt
├── prediction_samples.md
├── templates/
│   └── index.html
├── uploads/
│   ├── albums/
│   └── albums.json
├── .env
└── README.md
```

## Tech Stack

- Python
- Flask
- Transformers
- PyTorch
- Pillow
- HTML/CSS/JavaScript

## Environment Configuration

The app reads simple key/value entries from `.env`.

Current example:

```dotenv
HF_MODEL_ID=Salesforce/blip-image-captioning-base
CAPTION_BACKEND=local
PORT=8001
```

### Supported settings

- `CAPTION_BACKEND=local`
  - Default and recommended for your current setup
  - Uses local BLIP model with no token required
- `CAPTION_BACKEND=hf`
  - Uses Hugging Face inference API
  - Requires `HF_TOKEN`
- `HF_MODEL_ID`
  - Model identifier for Hugging Face API mode
- `PORT`
  - Flask server port

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Start the app:

```bash
python app.py
```

With the current `.env`, the app runs on:

```text
http://127.0.0.1:8001
```

## Captioning Modes

### Local mode

Used by default.

- No Hugging Face token required
- First run may take longer because model files download locally
- After download, the model is reused from cache

### Hugging Face API mode

If you want to switch back later:

```dotenv
CAPTION_BACKEND=hf
HF_MODEL_ID=Salesforce/blip-image-captioning-base
HF_TOKEN=your_token_here
```

## API Endpoints

- `GET /`
  - Main gallery page
- `POST /upload`
  - Upload one or more images into an album
- `GET /api/albums`
  - List albums and image counts
- `GET /api/albums/<album_name>`
  - Get images and captions for one album
- `DELETE /api/albums/<album_name>`
  - Delete one album and its images
- `DELETE /api/albums`
  - Delete all albums and all images
- `GET /uploads/<path>`
  - Serve uploaded image files
- `GET /health`
  - Show runtime configuration and caption backend status

## Example Upload Request

```bash
curl -X POST http://127.0.0.1:8001/upload \
  -F "album=travel" \
  -F "files=@/path/to/image1.jpg" \
  -F "files=@/path/to/image2.jpg"
```

## Notes

- Supported file types: `png`, `jpg`, `jpeg`, `gif`, `bmp`, `webp`
- Max upload size: `16 MB`
- Uploaded images are stored locally until deleted
- Album metadata is stored in `uploads/albums.json`

## Prediction Samples

Sample captions for submission are stored in `prediction_samples.md`.

## Submission Checklist

- Include source code
- Include `prediction_samples.md`
- Include screenshots or a short demo if needed by your assignment
