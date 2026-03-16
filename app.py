from flask import Flask, request, render_template, jsonify, send_from_directory
import os
import json
import uuid
import shutil
from datetime import datetime
from werkzeug.utils import secure_filename
import logging
import requests
import time

try:
    import torch
    from PIL import Image
    from transformers import BlipProcessor, BlipForConditionalGeneration
except Exception:
    torch = None
    Image = None
    BlipProcessor = None
    BlipForConditionalGeneration = None


def load_env_file(env_path='.env'):
    """Load simple KEY=VALUE pairs from .env into environment."""
    if not os.path.exists(env_path):
        return

    try:
        with open(env_path, 'r', encoding='utf-8') as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value
    except OSError as e:
        logger.warning('Could not read .env file: %s', str(e))


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_env_file()

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['CAPTION_BACKEND'] = os.getenv(
    'CAPTION_BACKEND', 'local').strip().lower()

DEFAULT_HF_MODEL_ID = 'Salesforce/blip-image-captioning-base'
configured_model_id = os.getenv('HF_MODEL_ID', '').strip()
if configured_model_id.startswith('hf_'):
    logger.warning(
        'HF_MODEL_ID looks like a token; using default model id instead.')
    configured_model_id = DEFAULT_HF_MODEL_ID

app.config['HF_MODEL_ID'] = configured_model_id or DEFAULT_HF_MODEL_ID
app.config['HF_ROUTER_API_URL'] = f"https://router.huggingface.co/hf-inference/models/{app.config['HF_MODEL_ID']}"

LOCAL_MODEL_ID = 'Salesforce/blip-image-captioning-base'
local_processor = None
local_model = None
local_device = 'cpu'

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

ALBUMS_ROOT = os.path.join(app.config['UPLOAD_FOLDER'], 'albums')
ALBUMS_META_FILE = os.path.join(app.config['UPLOAD_FOLDER'], 'albums.json')

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(ALBUMS_ROOT, exist_ok=True)

# Initialize metadata store
if not os.path.exists(ALBUMS_META_FILE):
    with open(ALBUMS_META_FILE, 'w', encoding='utf-8') as f:
        json.dump({'albums': {}}, f, indent=2)


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_albums_meta():
    """Load album metadata from disk."""
    with open(ALBUMS_META_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_albums_meta(meta):
    """Persist album metadata to disk."""
    with open(ALBUMS_META_FILE, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)


def delete_album_files(album_name):
    """Delete an album directory and all contained images."""
    album_folder = os.path.join(ALBUMS_ROOT, album_name)
    if os.path.isdir(album_folder):
        shutil.rmtree(album_folder)


def reset_albums_storage():
    """Clear all album directories and reset metadata."""
    if os.path.isdir(ALBUMS_ROOT):
        shutil.rmtree(ALBUMS_ROOT)
    os.makedirs(ALBUMS_ROOT, exist_ok=True)
    save_albums_meta({'albums': {}})


def normalize_album_name(raw_name):
    """Normalize user-provided album names into safe folder names."""
    value = (raw_name or 'default').strip()
    if not value:
        value = 'default'
    safe = secure_filename(value).replace('-', '_')
    return safe or 'default'


def get_hf_headers():
    """Build Hugging Face API headers, using token when configured."""
    token = get_hf_token()
    headers = {
        'Content-Type': 'application/octet-stream',
        'Accept': 'application/json',
    }
    if token:
        headers['Authorization'] = f'Bearer {token}'
    return headers


def get_hf_token():
    """Read Hugging Face token from environment."""
    token = os.getenv('HF_TOKEN', '').strip()
    if token:
        return token

    # Backward compatibility for accidental .env key usage: HF_MODEL_ID=<hf_token>
    model_id_as_token = os.getenv('HF_MODEL_ID', '').strip()
    if model_id_as_token.startswith('hf_'):
        return model_id_as_token

    return ''


def get_hf_api_candidates():
    """Return supported API URL(s) in priority order."""
    return [f"{app.config['HF_ROUTER_API_URL']}?wait_for_model=true"]


def should_use_hf_backend():
    """HF backend is opt-in; local is default."""
    return app.config.get('CAPTION_BACKEND') == 'hf'


def load_local_caption_model():
    """Lazily load BLIP model locally for no-token mode."""
    global local_processor, local_model, local_device

    if local_processor is not None and local_model is not None:
        return True, ''

    if BlipProcessor is None or BlipForConditionalGeneration is None or Image is None:
        return False, 'Local captioning dependencies are missing (torch, transformers, pillow).'

    try:
        local_processor = BlipProcessor.from_pretrained(LOCAL_MODEL_ID)
        local_model = BlipForConditionalGeneration.from_pretrained(
            LOCAL_MODEL_ID)
        local_device = 'cuda' if torch and torch.cuda.is_available() else 'cpu'
        local_model = local_model.to(local_device)
        return True, ''
    except Exception as e:
        logger.error('Local BLIP model loading failed: %s', str(e))
        return False, f'Could not load local BLIP model: {str(e)}'


def generate_caption_local(image_path):
    """Generate caption using local BLIP model (no token required)."""
    ready, reason = load_local_caption_model()
    if not ready:
        return f'Caption unavailable: {reason}'

    try:
        image = Image.open(image_path).convert('RGB')
        inputs = local_processor(images=image, return_tensors='pt')
        inputs = {k: v.to(local_device) for k, v in inputs.items()}
        with torch.no_grad():
            output = local_model.generate(**inputs, max_length=60)
        caption = local_processor.decode(
            output[0], skip_special_tokens=True).strip()
        return caption or 'Caption unavailable: API returned an empty caption.'
    except Exception as e:
        logger.error('Local caption generation failed: %s', str(e))
        return f'Caption unavailable: local captioning failed ({str(e)})'


def parse_hf_response(response):
    """Parse Hugging Face response body safely for both JSON and text bodies."""
    content_type = (response.headers.get('Content-Type') or '').lower()

    if 'application/json' in content_type:
        try:
            return response.json(), None
        except ValueError:
            return None, 'Invalid JSON body in API response.'

    body = (response.text or '').strip()
    if not body:
        return None, f'Empty API response (HTTP {response.status_code}).'

    # Some providers send JSON with an incorrect content-type.
    if body.startswith('{') or body.startswith('['):
        try:
            return json.loads(body), None
        except ValueError:
            return None, 'Malformed JSON body in API response.'

    snippet = body[:180].replace('\n', ' ')
    return None, f'Non-JSON API response (HTTP {response.status_code}): {snippet}'


def generate_caption(image_path):
    """Generate image caption using Hugging Face Inference API."""
    if not should_use_hf_backend():
        return generate_caption_local(image_path)

    token = get_hf_token()
    if not token:
        return 'Caption unavailable: CAPTION_BACKEND=hf requires HF_TOKEN. Use local mode or set HF_TOKEN.'

    try:
        with open(image_path, 'rb') as img_file:
            payload = img_file.read()
    except OSError as e:
        logger.error('Cannot read image for captioning: %s', str(e))
        return 'Caption unavailable: could not read image file.'

    last_error = 'unknown error'

    for url in get_hf_api_candidates():
        for attempt in range(2):
            try:
                response = requests.post(
                    url,
                    headers=get_hf_headers(),
                    data=payload,
                    timeout=120,
                )
            except requests.RequestException as e:
                last_error = f'Failed to reach Hugging Face API: {str(e)}'
                logger.error('%s', last_error)
                break

            parsed, parse_error = parse_hf_response(response)

            if response.status_code == 401:
                return 'Caption unavailable: invalid HF_TOKEN (401 Unauthorized). Update HF_TOKEN and restart the Flask app.'

            if parse_error:
                last_error = parse_error
                logger.warning(
                    'Could not parse Hugging Face response: %s', parse_error)
                break

            if isinstance(parsed, dict) and parsed.get('error'):
                api_error = str(parsed.get('error'))
                last_error = api_error
                logger.warning('Hugging Face returned error: %s', api_error)

                # Retry once if model is still loading.
                if response.status_code == 503 and 'loading' in api_error.lower() and attempt == 0:
                    time.sleep(2)
                    continue
                break

            if isinstance(parsed, list) and parsed:
                generated = str(parsed[0].get('generated_text', '')).strip()
                if generated:
                    return generated
                last_error = 'API returned an empty caption.'
                break

            last_error = f'Unexpected API payload (HTTP {response.status_code}).'
            break

    return f'Caption unavailable: {last_error}'


def save_uploaded_image(file_storage, album_name):
    """Save an uploaded image in an album folder and return image metadata."""
    ext = file_storage.filename.rsplit('.', 1)[1].lower()
    safe_name = secure_filename(file_storage.filename.rsplit('.', 1)[0])
    unique_name = f"{safe_name}_{uuid.uuid4().hex[:8]}.{ext}"

    album_folder = os.path.join(ALBUMS_ROOT, album_name)
    os.makedirs(album_folder, exist_ok=True)

    file_path = os.path.join(album_folder, unique_name)
    file_storage.save(file_path)

    caption = generate_caption(file_path)
    relative_path = f'albums/{album_name}/{unique_name}'

    return {
        'id': uuid.uuid4().hex,
        'filename': unique_name,
        'caption': caption,
        'url': f'/uploads/{relative_path}',
        'relative_path': relative_path,
        'uploaded_at': datetime.utcnow().isoformat() + 'Z',
    }


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    """Serve uploaded image files for gallery display."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/api/albums', methods=['GET'])
def list_albums():
    """Return a summary list of albums and image counts."""
    meta = load_albums_meta()
    albums = []
    for name, details in meta.get('albums', {}).items():
        albums.append({
            'name': name,
            'created_at': details.get('created_at'),
            'image_count': len(details.get('images', [])),
        })

    albums.sort(key=lambda item: item['name'])
    return jsonify({'albums': albums, 'success': True})


@app.route('/api/albums/<album_name>', methods=['GET'])
def get_album(album_name):
    """Return all images for a specific album."""
    safe_album = normalize_album_name(album_name)
    meta = load_albums_meta()
    album = meta.get('albums', {}).get(safe_album)

    if not album:
        return jsonify({'error': 'Album not found'}), 404

    images = sorted(
        album.get('images', []),
        key=lambda item: item.get('uploaded_at', ''),
        reverse=True,
    )
    return jsonify({'album': safe_album, 'images': images, 'success': True})


@app.route('/api/albums/<album_name>', methods=['DELETE'])
def delete_album(album_name):
    """Delete a single album and all stored images in it."""
    safe_album = normalize_album_name(album_name)
    meta = load_albums_meta()
    albums = meta.get('albums', {})

    if safe_album not in albums:
        return jsonify({'error': 'Album not found'}), 404

    delete_album_files(safe_album)
    del albums[safe_album]
    save_albums_meta(meta)

    return jsonify({'album': safe_album, 'success': True})


@app.route('/api/albums', methods=['DELETE'])
def delete_all_albums():
    """Delete all albums and all stored images."""
    reset_albums_storage()
    return jsonify({'success': True})


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle multi-file upload into an album and generate captions."""
    album_name = normalize_album_name(request.form.get('album', 'default'))
    files = request.files.getlist('files')

    # Backwards compatibility for single-file uploads from older frontend.
    if not files and 'file' in request.files:
        files = [request.files['file']]

    if not files:
        return jsonify({'error': 'No file selected'}), 400

    uploaded_items = []
    skipped_items = []
    meta = load_albums_meta()
    albums = meta.setdefault('albums', {})

    if album_name not in albums:
        albums[album_name] = {
            'created_at': datetime.utcnow().isoformat() + 'Z',
            'images': [],
        }

    for file in files:
        if not file or not file.filename:
            skipped_items.append({'filename': '', 'reason': 'Empty file name'})
            continue

        if not allowed_file(file.filename):
            skipped_items.append({
                'filename': file.filename,
                'reason': 'Invalid file type',
            })
            continue

        try:
            image_meta = save_uploaded_image(file, album_name)
            albums[album_name]['images'].append(image_meta)
            uploaded_items.append(image_meta)
        except Exception as e:
            logger.error('Error processing file %s: %s', file.filename, str(e))
            skipped_items.append({'filename': file.filename, 'reason': str(e)})

    save_albums_meta(meta)

    if not uploaded_items:
        return jsonify({
            'error': 'No valid images were uploaded.',
            'skipped': skipped_items,
            'success': False,
        }), 400

    return jsonify({
        'album': album_name,
        'uploaded': uploaded_items,
        'skipped': skipped_items,
        'success': True,
    })


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'caption_backend': app.config.get('CAPTION_BACKEND', 'local'),
        'hf_model': app.config['HF_MODEL_ID'],
        'hf_router_url': app.config['HF_ROUTER_API_URL'],
        'hf_api_configured': bool(get_hf_token()),
        'local_captioning_available': BlipProcessor is not None and BlipForConditionalGeneration is not None and Image is not None,
    })


if __name__ == '__main__':
    port = int(os.getenv('PORT', '8000'))
    app.run(debug=True, host='0.0.0.0', port=port)
