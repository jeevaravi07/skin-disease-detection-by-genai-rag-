import os
import re
import json
import sqlite3
import hashlib
from pathlib import Path
from urllib.parse import quote_plus
from functools import wraps

import requests
import chromadb
import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

try:
    import tensorflow as tf
except ImportError:
    tf = None

# CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
DB_PATH = BASE_DIR / "database.db"

OLD_MODEL_PATHS = [
    BASE_DIR / "outputs" / "skin_disnet_efficientnetb0.keras",
    BASE_DIR / "outputs" / "skin_disnet_final.keras",
    BASE_DIR / "skin_disnet_efficientnetb0.keras",
    BASE_DIR / "skin_disnet_final.keras",
]
CLASS_NAMES_PATHS = [BASE_DIR / "outputs" / "class_names.json", BASE_DIR / "class_names.json"]

NORMAL_MODEL_PATHS = [BASE_DIR / "normal_model" / "skin_disease.keras", BASE_DIR / "skin_disease.keras"]
NORMAL_THRESHOLD_PATHS = [BASE_DIR / "normal_model" / "normal_threshold.json", BASE_DIR / "normal_threshold.json"]
DATASET_DIR = BASE_DIR / "dataset"

OLD_IMG_SIZE = (224, 224)
OLD_NORMALIZE_TO_0_1 = False
NORMAL_IMG_SIZE = (128, 128)  

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "llama3.2:1b")
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150
TOP_K = 5
REQUEST_TIMEOUT = 180
GENERATION_TIMEOUT = 600

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
DISCLAIMER = (
    "AI-assisted screening and general information only. This is not a confirmed "
    "medical diagnosis or prescription. A skin image alone cannot establish the "
    "exact cause or appropriate treatment."
)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", os.urandom(24).hex())
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

OLD_MODEL = None
CLASS_NAMES = None
NORMAL_MODEL = None
NORMAL_THRESHOLD = None
CHROMA_COLLECTION = None

# DATABASE / AUTHENTICATION
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

init_db()

def login_required(func):
    @wraps(func)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to access this feature.", "warning")
            return redirect(url_for("login"))
        return func(*args, **kwargs)
    return decorated_function

def allowed_file(filename):
    return bool(filename) and "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def first_existing_path(paths):
    return next((p for p in paths if p.is_file()), None)

def read_class_names_file(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        names = [str(x) for x in raw]
    elif isinstance(raw, dict):
        try:
            names = [str(raw[k]) for k in sorted(raw, key=lambda x: int(x))]
        except (ValueError, TypeError):
            names = [str(x) for x in raw.values()]
    else:
        raise ValueError("class_names.json must contain a list or dictionary.")
    if not names:
        raise ValueError("class_names.json contains no class names.")
    return names

def get_class_names():
    """Read labels only; this function does not load the old CNN."""
    global CLASS_NAMES
    if CLASS_NAMES is not None:
        return CLASS_NAMES
    labels_path = first_existing_path(CLASS_NAMES_PATHS)
    if labels_path:
        CLASS_NAMES = read_class_names_file(labels_path)
        return CLASS_NAMES
    if DATASET_DIR.is_dir():
        folders = sorted([p.name for p in DATASET_DIR.iterdir() if p.is_dir()], key=str.casefold)
        if folders:
            print("[WARNING] Using alphabetically sorted dataset folders. Verify this matches training class order.")
            CLASS_NAMES = folders
            return CLASS_NAMES
    raise FileNotFoundError("class_names.json not found in outputs/ or project root.")

def load_old_model():
    """Load the existing six-class classifier only for the six old folders."""
    global OLD_MODEL
    if OLD_MODEL is not None:
        return OLD_MODEL, get_class_names()
    global NORMAL_MODEL, NORMAL_THRESHOLD
    if NORMAL_MODEL is not None:
        del NORMAL_MODEL
        NORMAL_MODEL = None
        NORMAL_THRESHOLD = None
        tf.keras.backend.clear_session()
    if tf is None:
        raise RuntimeError("TensorFlow is not installed in this Python environment.")
    model_path = first_existing_path(OLD_MODEL_PATHS)
    if model_path is None:
        raise FileNotFoundError("Old six-class model not found. Checked: " + ", ".join(map(str, OLD_MODEL_PATHS)))
    class_names = get_class_names()
    model = tf.keras.models.load_model(str(model_path), compile=False)
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        raise ValueError("Old classifier must have a single output.")
    if int(output_shape[-1]) != len(class_names):
        raise ValueError(f"Old model outputs {output_shape[-1]} classes but labels contain {len(class_names)}: {class_names}")
    OLD_MODEL = model
    print(f"[OK] Loaded old classifier: {model_path}")
    return OLD_MODEL, class_names

def load_normal_model():
    """Load the Normal autoencoder only for images selected from Normal/."""
    global NORMAL_MODEL, NORMAL_THRESHOLD
    if NORMAL_MODEL is not None and NORMAL_THRESHOLD is not None:
        return NORMAL_MODEL, NORMAL_THRESHOLD
    global OLD_MODEL
    if OLD_MODEL is not None:
        del OLD_MODEL
        OLD_MODEL = None
        tf.keras.backend.clear_session()
    if tf is None:
        raise RuntimeError("TensorFlow is not installed in this Python environment.")
    model_path = first_existing_path(NORMAL_MODEL_PATHS)
    threshold_path = first_existing_path(NORMAL_THRESHOLD_PATHS)
    if model_path is None:
        raise FileNotFoundError("Normal model not found. Expected normal_model/skin_disease.keras.")
    if threshold_path is None:
        raise FileNotFoundError("normal_threshold.json not found. Run train_normal.py first.")
    with open(threshold_path, "r", encoding="utf-8") as f:
        threshold_data = json.load(f)
    threshold = threshold_data.get("normal_reconstruction_threshold")
    if threshold is None:
        raise ValueError("normal_threshold.json is missing normal_reconstruction_threshold.")
    model = tf.keras.models.load_model(str(model_path), compile=False)
    expected_shape = (NORMAL_IMG_SIZE[0], NORMAL_IMG_SIZE[1], 3)
    if tuple(model.input_shape[1:]) != expected_shape:
        raise ValueError(f"Normal model input is {model.input_shape[1:]}; expected {expected_shape}. Match NORMAL_IMG_SIZE to train_normal.py.")
    NORMAL_MODEL = model
    NORMAL_THRESHOLD = float(threshold)
    print(f"[OK] Loaded Normal autoencoder: {model_path}")
    return NORMAL_MODEL, NORMAL_THRESHOLD

def preprocess_old_image(image_path):
    with Image.open(image_path) as src:
        image = src.convert("RGB").resize(OLD_IMG_SIZE, Image.Resampling.LANCZOS)
        arr = np.asarray(image, dtype=np.float32)
    if OLD_NORMALIZE_TO_0_1:
        arr /= 255.0
    return np.expand_dims(arr, axis=0)

def preprocess_normal_image(image_path):
    with Image.open(image_path) as src:
        image = src.convert("RGB").resize(NORMAL_IMG_SIZE, Image.Resampling.LANCZOS)
        arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def predict_disease(image_path):
    model, class_names = load_old_model()
    predictions = np.asarray(model.predict(preprocess_old_image(image_path), verbose=0))
    if predictions.ndim != 2 or predictions.shape[0] != 1:
        raise ValueError(f"Unexpected old-model prediction shape: {predictions.shape}")
    scores = predictions[0]
    if len(scores) != len(class_names):
        raise ValueError("Old model prediction count does not match class labels.")
    index = int(np.argmax(scores))
    return class_names[index], float(scores[index]), index

def predict_normal_pattern(image_path):
    model, threshold = load_normal_model()
    image = preprocess_normal_image(image_path)
    reconstructed = model.predict(image, verbose=0)
    if reconstructed.shape != image.shape:
        raise ValueError(f"Autoencoder output shape {reconstructed.shape} differs from input {image.shape}.")
    error = float(np.mean(np.abs(image - reconstructed)))
    is_normal_like = error <= threshold
    return {
        "is_normal_like": is_normal_like,
        "reconstruction_error": error,
        "threshold": threshold,
        "result": "Normal-pattern compatible" if is_normal_like else "Uncertain - differs from learned Normal patterns"
    }

# OLLAMA + RAG
def split_text(text, chunk_size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def ollama_embedding(text):
    response = requests.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": text}, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    embeddings = response.json().get("embeddings")
    if not embeddings or not embeddings[0]:
        raise RuntimeError(f"Ollama returned no embeddings. Check '{EMBED_MODEL}'.")
    return embeddings[0]

def ollama_generate(prompt):
    """Generate an explanation with Ollama and report actionable API errors."""
    generate_url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2}
    }

    try:
        response = requests.post(
            generate_url,
            json=payload,
            timeout=GENERATION_TIMEOUT
        )
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Cannot connect to Ollama at {OLLAMA_URL}. "
            "Start Ollama and verify that it is listening on port 11434. "
            f"Details: {exc}"
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"Ollama generation timed out after {GENERATION_TIMEOUT} seconds."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc

    if response.status_code != 200:
        error_text = response.text.strip()[:1500]
        diagnostic = ""
        if response.status_code == 404:
            try:
                tags_response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=15)
                if tags_response.status_code == 200:
                    model_items = tags_response.json().get("models", [])
                    installed_models = [item.get("name", "") for item in model_items if item.get("name")]
                    normalized_models = {name if ":" in name else f"{name}:latest" for name in installed_models}
                    requested_model = LLM_MODEL if ":" in LLM_MODEL else f"{LLM_MODEL}:latest"
                    if requested_model not in normalized_models:
                        diagnostic = (
                            f" Ollama is reachable, but '{LLM_MODEL}' does not "
                            f"appear in its installed model list: {installed_models or 'no models installed'}. "
                            f"Run: ollama pull {LLM_MODEL}"
                        )
            except (requests.exceptions.RequestException, ValueError) as exc:
                diagnostic = f" Could not verify installed models: {exc}"

        raise RuntimeError(
            f"Ollama API returned HTTP {response.status_code} from "
            f"{generate_url}. Response: {error_text or 'empty response'}."
            f"{diagnostic}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Ollama returned invalid JSON: {response.text[:1000]}") from exc

    answer = data.get("response", "").strip()
    if not answer:
        raise RuntimeError(f"Ollama model '{LLM_MODEL}' returned an empty response.")
    return answer

def get_rag_collection():
    global CHROMA_COLLECTION
    if CHROMA_COLLECTION is not None:
        return CHROMA_COLLECTION
    knowledge_dir = BASE_DIR / "medical_knowledge"
    db_dir = BASE_DIR / "rag" / "chroma_db"
    if not knowledge_dir.is_dir():
        print(f"[RAG] Knowledge folder not found: {knowledge_dir}")
        return None
    files = sorted(knowledge_dir.glob("*.txt"))
    if not files:
        print(f"[RAG] No .txt files found in {knowledge_dir}")
        return None
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(name="skin_disease_medical_knowledge", metadata={"hnsw:space": "cosine"})
    if collection.count() == 0:
        docs, ids, metas, vectors = [], [], [], []
        for file_path in files:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            for chunk_no, chunk in enumerate(split_text(content)):
                chunk_id = hashlib.sha1(f"{file_path.name}:{chunk_no}:{chunk}".encode("utf-8")).hexdigest()
                docs.append(chunk)
                ids.append(chunk_id)
                metas.append({"source": file_path.name, "chunk": chunk_no})
                vectors.append(ollama_embedding(chunk))
        for start in range(0, len(docs), 64):
            end = start + 64
            collection.add(ids=ids[start:end], documents=docs[start:end], metadatas=metas[start:end], embeddings=vectors[start:end])
    CHROMA_COLLECTION = collection
    return collection

def _find_matching_source_file(topic):
    """Find the exact .txt filename in medical_knowledge matching the target disease."""
    knowledge_dir = BASE_DIR / "medical_knowledge"
    if not knowledge_dir.is_dir():
        return None
    target = re.sub(r"[^a-z0-9]+", "", topic.lower())
    for file_path in knowledge_dir.glob("*.txt"):
        stem_norm = re.sub(r"[^a-z0-9]+", "", file_path.stem.lower())
        if target and (target == stem_norm or target in stem_norm or stem_norm in target):
            return file_path.name
    return None

def retrieve_medical_context(topic, top_k=TOP_K):
    collection = get_rag_collection()
    if collection is None or collection.count() == 0:
        return "No medical reference documents were retrieved.", []

    query = f"{topic}: overview, common symptoms, possible causes, triggers, general precautions, what to avoid, when medical evaluation is needed."
    query_vec = ollama_embedding(query)

    matched_source = _find_matching_source_file(topic)
    query_kwargs = {
        "query_embeddings": [query_vec],
        "n_results": min(top_k, collection.count()),
        "include": ["documents", "metadatas"]
    }
    if matched_source:
        query_kwargs["where"] = {"source": matched_source}

    result = collection.query(**query_kwargs)
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]

    # Fallback if metadata 
    if not docs and matched_source:
        query_kwargs.pop("where", None)
        result = collection.query(**query_kwargs)
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]

    parts, sources = [], set()
    for doc, meta in zip(docs, metas):
        if doc:
            parts.append(doc)
        if meta:
            sources.add(meta.get("source", "Reference"))
    return "\n\n".join(parts), sorted(sources)

def clean_genai_formatting(text):
    text = str(text or "")
    text = re.sub(r"<[^>]{1,100}>", "", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+[.)]\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def generate_genai_explanation(disease, score):
    try:
        context, sources = retrieve_medical_context(disease)
    except Exception as exc:
        context, sources = f"RAG retrieval unavailable: {exc}. Do not invent citations.", []

    prompt = f"""You are a cautious health-information assistant for an educational skin-disease screening application.
Explain ONLY the skin condition "{disease}". Do NOT discuss, compare, or mention any other skin diseases (such as Eczema, Tinea, or Dermatitis) unless directly explaining differential caution in one sentence.

Use the retrieved medical context below as your primary source. Format your response using ONLY the exact section headings listed below, each on its own separate line, followed by a clear paragraph on the next line:

{disease}

What the disease is
[Write 2-3 sentences explaining what {disease} is.]

Common symptoms
[Write 2-3 sentences describing common symptoms and affected body sites.]

Possible causes/triggers
[Write 2-3 sentences explaining causes, transmission, or triggers.]

General precautions
[Write 2-3 sentences on hygiene, home care, and precautions.]

What the person should avoid
[Write 2-3 sentences on harmful practices, irritants, or unprescribed remedies to avoid.]

When professional medical evaluation is needed
[Write 2-3 sentences on warning signs and why a dermatologist/doctor should evaluate it.]

Rules:
- Put each heading on its own line with NO colons and NO inline text on the heading line.
- Do NOT confirm a diagnosis or prescribe specific medication dosages.
- Use plain text without Markdown symbols (*, #, -).

RETRIEVED MEDICAL CONTEXT FOR {disease.upper()}:
{context}"""

    answer = ollama_generate(prompt)
    if sources:
        answer += "\n\nReference files used\n" + ", ".join(sources)
    return clean_genai_formatting(answer)

def generate_normal_explanation(result):
    if result["is_normal_like"]:
        status = "The image is similar to patterns learned from the Normal training images. This does not rule out a skin condition."
    else:
        status = "The image differs from patterns learned from the Normal training images. This does not identify a specific disease."
    try:
        context, sources = retrieve_medical_context("general skin health and normal skin")
    except Exception as exc:
        context, sources = f"Medical reference retrieval unavailable: {exc}", []
    prompt = f"""You are a cautious health-information assistant.
Screening result: {status}
Reconstruction error: {result['reconstruction_error']:.6f}
Normal validation threshold: {result['threshold']:.6f}
Explain that an autoencoder threshold is only an image-pattern screening signal, not a diagnosis or calibrated probability. Do not claim the person definitely has healthy skin or a disease. Recommend a dermatologist for persistent, changing, painful, itchy, bleeding, spreading, or concerning skin changes.
Retrieved context:
{context}
Write concise plain text. Do not prescribe medication or dosages."""
    try:
        answer = ollama_generate(prompt)
        if sources:
            answer += "\n\nReference files used\n" + ", ".join(sources)
        return clean_genai_formatting(answer)
    except Exception as exc:
        return (status + "\n\nThis is an automated image-pattern screening result, not a medical diagnosis. "
                "Consult a qualified dermatologist for persistent or concerning skin changes. "
                f"GenAI explanation unavailable: {exc}")

# PAGES / AUTHENTICATION
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for("register"))
        try:
            with get_db() as conn:
                conn.execute("INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                             (username, email, generate_password_hash(password)))
                conn.commit()
            flash("Account registered successfully. You can now log in.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username or email already exists.", "danger")
            return redirect(url_for("register"))
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for("prediction"))
        flash("Invalid username or password.", "danger")
        return redirect(url_for("login"))
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))

@app.route("/prediction")
@login_required
def prediction():
    try:
        class_names = get_class_names()
    except Exception as exc:
        app.logger.warning("Could not read old model labels: %s", exc)
        class_names = []
    return render_template("prediction.html", class_names=class_names)

@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded."}), 400
    uploaded_file = request.files["image"]
    if not uploaded_file or not uploaded_file.filename:
        return jsonify({"success": False, "error": "Please choose an image."}), 400
    if not allowed_file(uploaded_file.filename):
        return jsonify({"success": False, "error": "Unsupported image type. Upload PNG, JPG, JPEG, WEBP, or BMP."}), 400

    relative_path = (request.form.get("relative_path", "") or request.headers.get("X-Relative-Path", "")).replace("\\", "/").strip("/")
    path_parts = [part.strip() for part in relative_path.split("/") if part.strip()]
    if len(path_parts) < 2:
        return jsonify({"success": False, "error": "Select the dataset root folder containing Normal and the six disease folders, then choose an image inside one of those folders.", "received_relative_path": relative_path}), 400

    selected_folder = path_parts[-2]
    is_normal = selected_folder.casefold() == "normal"

    if not is_normal:
        try:
            class_names = get_class_names()
        except Exception as exc:
            return jsonify({"success": False, "error": f"Could not read old model class labels: {exc}"}), 500
        labels_by_lower = {name.casefold(): name for name in class_names}
        folder_disease = labels_by_lower.get(selected_folder.casefold())
        if folder_disease is None:
            return jsonify({"success": False, "error": f"Folder '{selected_folder}' is not Normal or a known old class.", "known_folders": ["Normal"] + class_names, "received_relative_path": relative_path}), 400
    else:
        folder_disease = "Normal"

    filename = f"{os.urandom(8).hex()}_{secure_filename(uploaded_file.filename)}"
    save_path = UPLOAD_FOLDER / filename
    try:
        uploaded_file.save(str(save_path))
        with Image.open(save_path) as check_image:
            check_image.verify()

        if is_normal:
            result = predict_normal_pattern(str(save_path))
            explanation = generate_normal_explanation(result)
            return jsonify({
                "success": True,
                "image_url": url_for("static", filename=f"uploads/{filename}"),
                "disease": "Normal",
                "folder_name": "Normal",
                "source_relative_path": relative_path,
                "model_used": "Normal-only autoencoder",
                "prediction": result["result"],
                "is_normal_like": result["is_normal_like"],
                "reconstruction_error": round(result["reconstruction_error"], 6),
                "normal_threshold": round(result["threshold"], 6),
                "score_label": "Reconstruction error (lower is more similar)",
                "cnn_predicted_class": result["result"],
                "cnn_class_index": None,
                "cnn_score": None,
                "indicator": "Normal-pattern compatible; not a medical diagnosis." if result["is_normal_like"] else "Uncertain image pattern; this is not a disease diagnosis.",
                "explanation": explanation,
                "disclaimer": DISCLAIMER
            })

        cnn_disease, cnn_score, cnn_index = predict_disease(str(save_path))
        if cnn_score >= 0.80:
            indicator = "Higher model output score (not diagnostic certainty)"
        elif cnn_score >= 0.55:
            indicator = "Moderate model output score (not diagnostic certainty)"
        else:
            indicator = "Low model output score - CNN prediction is uncertain"
        try:
            explanation = generate_genai_explanation(folder_disease, cnn_score)
        except Exception as exc:
            explanation = f"GenAI explanation for {folder_disease} is unavailable: {exc}. Check Ollama and configured models."
        return jsonify({
            "success": True,
            "image_url": url_for("static", filename=f"uploads/{filename}"),
            "disease": folder_disease,
            "folder_name": folder_disease,
            "source_relative_path": relative_path,
            "model_used": "Existing six-class EfficientNetB0 classifier",
            "cnn_predicted_class": cnn_disease,
            "cnn_class_index": cnn_index,
            "cnn_score": round(cnn_score, 4),
            "indicator": indicator,
            "explanation": explanation,
            "disclaimer": DISCLAIMER
        })
    except UnidentifiedImageError:
        save_path.unlink(missing_ok=True)
        return jsonify({"success": False, "error": "The uploaded file is not a valid readable image."}), 400
    except Exception as exc:
        save_path.unlink(missing_ok=True)
        app.logger.exception("Image prediction failed")
        return jsonify({"success": False, "error": str(exc)}), 500

# DERMATOLOGIST FINDER
@app.route("/api/nearby-dermatologists", methods=["GET"])
@login_required
def nearby_dermatologists():
    location = request.args.get("pincode", "").strip()
    if not location:
        return jsonify({"success": False, "error": "Enter a PIN code, area, or location."}), 400
    if location.isdigit() and len(location) != 6:
        return jsonify({"success": False, "error": "Enter a valid 6-digit Indian PIN code or a locality/city name."}), 400
    return jsonify({
        "success": True,
        "location": location,
        "map_page_url": url_for("map_page", pincode=location),
        "dermatologist_url": "https://www.google.com/maps/search/" + quote_plus("dermatologist near " + location),
        "hospital_url": "https://www.google.com/maps/search/" + quote_plus("skin hospital dermatology near " + location),
        "general_hospital_url": "https://www.google.com/maps/search/" + quote_plus("hospital near " + location)
    })

@app.route("/map")
@login_required
def map_page():
    location = request.args.get("pincode", "").strip()
    if not location:
        flash("Enter a PIN code or location to find nearby care.", "warning")
        return redirect(url_for("prediction"))
    embed_query = quote_plus(f"dermatologist hospital near {location}")
    dermatologist_url = "https://www.google.com/maps/search/" + quote_plus(f"dermatologist near {location}")
    skin_hospital_url = "https://www.google.com/maps/search/" + quote_plus(f"skin hospital dermatology near {location}")
    general_hospital_url = "https://www.google.com/maps/search/" + quote_plus(f"hospital near {location}")
    return render_template("map.html", location=location,
                           map_embed_url=f"https://www.google.com/maps?q={embed_query}&output=embed",
                           dermatologist_url=dermatologist_url,
                           skin_hospital_url=skin_hospital_url,
                           general_hospital_url=general_hospital_url)

@app.route("/api/model-status", methods=["GET"])
@login_required
def model_status():
    try:
        labels = get_class_names()
        labels_error = None
    except Exception as exc:
        labels = None
        labels_error = str(exc)
    return jsonify({
        "success": True,
        "old_classifier_loaded": OLD_MODEL is not None,
        "normal_autoencoder_loaded": NORMAL_MODEL is not None,
        "old_class_names": labels,
        "labels_error": labels_error,
        "models_loaded_on_demand": True
    })

if __name__ == "__main__":
    print("\nSkin Disease Detection Application")
    print("Normal folder: loads only the Normal autoencoder.")
    print("Six disease folders: loads only the existing six-class classifier.")
    print("No TensorFlow model is loaded at startup.\n")
    app.run(debug=True, host="127.0.0.1", port=5000)
