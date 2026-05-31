
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import io
import json
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

app = Flask(__name__)

# ── Config ────────────────────────────────────────────────
MODEL_PATH   = "model/trashsort_model.h5"
INDICES_PATH = "model/class_indices.json"
IMG_SIZE     = (224, 224)
MAX_FILE_MB  = 10

# ── Category metadata ─────────────────────────────────────
CATEGORY_META = {
    "cardboard": {
        "display": "Paper / Cardboard",
        "icon": "📄",
        "color": "#185FA5",
        "disposal": "Recyclable — Place in the blue/paper recycling bin. Flatten boxes before disposal.",
        "recyclable": True
    },
    "glass": {
        "display": "Glass",
        "icon": "🫙",
        "color": "#5DCAA5",
        "disposal": "Recyclable — Place in the glass recycling bin. Rinse clean before disposal.",
        "recyclable": True
    },
    "metal": {
        "display": "Metal",
        "icon": "🥫",
        "color": "#BA7517",
        "disposal": "Recyclable — Place in the metal/tin recycling bin. Rinse cans clean.",
        "recyclable": True
    },
    "paper": {
        "display": "Paper",
        "icon": "📰",
        "color": "#185FA5",
        "disposal": "Recyclable — Place in the blue/paper recycling bin.",
        "recyclable": True
    },
    "plastic": {
        "display": "Plastic",
        "icon": "🧴",
        "color": "#1D9E75",
        "disposal": "Recyclable — Check the recycling number. Most bottles/containers go in the blue bin.",
        "recyclable": True
    },
    "trash": {
        "display": "General Trash",
        "icon": "🗑️",
        "color": "#A32D2D",
        "disposal": "General Waste — Place in the general waste/black bin. Cannot be recycled.",
        "recyclable": False
    }
}

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    model.compile()
except Exception as e:
    print("    Make sure you have run train_model.py first.")
    model = None

try:
    with open(INDICES_PATH) as f:
        class_indices = json.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}
    print(f"✅  Classes: {list(class_indices.keys())}")
except Exception as e:
    print(f"⚠️   Could not load class indices: {e}")
    idx_to_class = {0:"cardboard",1:"glass",2:"metal",3:"paper",4:"plastic",5:"trash"}

def preprocess_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Please run train_model.py first."}), 503

    img_bytes = None

    if "file" in request.files:
        f = request.files["file"]
        if f.filename == "":
            return jsonify({"error": "No file selected."}), 400
        img_bytes = f.read()

    elif request.is_json:
        data = request.get_json()
        if "image" in data:
            try:
                header, encoded = data["image"].split(",", 1) if "," in data["image"] else ("", data["image"])
                img_bytes = base64.b64decode(encoded)
            except Exception:
                return jsonify({"error": "Invalid base64 image."}), 400

    if img_bytes is None:
        return jsonify({"error": "No image provided."}), 400

    if len(img_bytes) > MAX_FILE_MB * 1024 * 1024:
        return jsonify({"error": f"File too large. Max {MAX_FILE_MB}MB."}), 413

    try:
        img_array = preprocess_image(img_bytes)
    except Exception as e:
        return jsonify({"error": f"Could not process image: {str(e)}"}), 400

    predictions = model.predict(img_array, verbose=0)[0]
    top_idx     = int(np.argmax(predictions))
    confidence  = float(predictions[top_idx]) * 100

    class_name  = idx_to_class.get(top_idx, "trash")
    meta        = CATEGORY_META.get(class_name, CATEGORY_META["trash"])

    top3_indices = np.argsort(predictions)[::-1][:3]
    top3 = [
        {
            "category": CATEGORY_META.get(idx_to_class.get(int(i), "trash"), {}).get("display", idx_to_class.get(int(i), "trash")),
            "confidence": round(float(predictions[i]) * 100, 1)
        }
        for i in top3_indices
    ]

    return jsonify({
        "success":    True,
        "category":   class_name,
        "display":    meta["display"],
        "icon":       meta["icon"],
        "color":      meta["color"],
        "disposal":   meta["disposal"],
        "recyclable": meta["recyclable"],
        "confidence": round(confidence, 1),
        "top3":       top3
    })

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})

if __name__ == "__main__":
    print("Open http://localhost:5000 in your browser\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
