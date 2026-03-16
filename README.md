# Image Captioning with BLIP

A Flask web app that generates captions for uploaded images using the Hugging Face BLIP model (`Salesforce/blip-image-captioning-large`).

## Features

- Upload image files from the browser
- AI-generated caption output using BLIP
- Drag-and-drop upload UI
- Health check endpoint
- Automatic CPU/GPU device selection (CUDA if available)

## Project Structure

```text
image_captioning/
├── app.py
├── templates/
│   └── index.html
├── uploads/
└── README.md
```

## Requirements

- Python 3.9+
- `pip`
- Internet connection on first run (to download model weights)

Python packages used by this app:

- `flask`
- `torch`
- `transformers`
- `pillow`

## Setup

1. Clone the repository:

```bash
git clone https://github.com/yxzuz/image-captioning-blip.git
cd image-captioning-blip
```

2. (Recommended) Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install flask torch transformers pillow
```

## Run the App

Start the Flask app:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:8000
```

## How It Works

- `/` serves the upload page.
- `/upload` accepts an image file, runs caption generation, and returns JSON with:
  - `caption`
  - `image` (base64 data URL)
  - `success`
- `/health` returns service and model status.

## Supported Image Types

- `png`
- `jpg`
- `jpeg`
- `gif`
- `bmp`
- `webp`

Max file size: `16 MB`

## Example API Call

```bash
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@/path/to/your/image.jpg"
```

## Notes

- The first run may be slow because model files are downloaded.
- Large BLIP models require significant RAM/VRAM.
- Uploaded files are stored temporarily in `uploads/` and removed after processing.

## Troubleshooting

- If model download fails, check internet connectivity and try again.
- If you see out-of-memory errors, run on CPU or use a smaller model variant.
- If `torch` installation fails, install it using the command from the official PyTorch site for your OS/hardware.

## License

No license file is currently included in this repository.
