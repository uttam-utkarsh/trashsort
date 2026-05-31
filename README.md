# TrashSort AI 🗑️♻️
> Waste Classification using Computer Vision & Deep Learning
> Final Year Project — 2025-26

---

## Project Structure

```
trashsort/
├── train_model.py        ← Step 1: Train the AI model
├── app.py                ← Step 2: Run the Flask web server
├── requirements.txt      ← Python dependencies
├── templates/
│   └── index.html        ← Web frontend
├── model/                ← Auto-created after training
│   ├── trashsort_model.h5
│   └── class_indices.json
└── dataset/              ← You add this (see below)
    ├── cardboard/
    ├── glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    └── trash/
```

---

## Setup Guide (Step by Step)

### Step 1 — Install Python dependencies

Make sure you have Python 3.8+ installed, then run:

```bash
pip install -r requirements.txt
```

---

### Step 2 — Download the dataset

1. Go to: https://www.kaggle.com/datasets/fedesoriano/trashnet
2. Click **Download**
3. Extract the ZIP file
4. Rename/move the folder so it looks like this inside your project:

```
trashsort/
└── dataset/
    ├── cardboard/   (contains images)
    ├── glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    └── trash/
```

---

### Step 3 — Train the model

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Train a MobileNetV2-based CNN for ~50 epochs
- Save the model to `model/trashsort_model.h5`
- Save a training accuracy/loss plot to `model/training_history.png`

⏱️ Training time: ~10-20 min on Google Colab GPU, ~1-2 hours on CPU

💡 Tip: Use Google Colab (free GPU) for faster training:
   https://colab.research.google.com

---

### Step 4 — Run the web app

```bash
python app.py
```

Then open your browser and go to:
```
http://localhost:5000
```

---

## How to Use

1. Open `http://localhost:5000` in your browser
2. Upload or drag-and-drop a photo of any waste item
3. Click **Classify Waste**
4. See the predicted category, confidence score, and disposal guidance

---

## Tech Stack

| Component       | Technology              |
|----------------|-------------------------|
| Language        | Python 3.x              |
| Deep Learning   | TensorFlow 2.x / Keras  |
| Image Processing| OpenCV + PIL            |
| Web Framework   | Flask                   |
| Frontend        | HTML5 + CSS3 + JS       |
| Model Backbone  | MobileNetV2 (ImageNet)  |
| Dataset         | TrashNet (Kaggle)       |

---

## API Endpoint

**POST** `/predict`

- **Input**: multipart form with `file` (image)
- **Output**: JSON

```json
{
  "success": true,
  "category": "plastic",
  "display": "Plastic",
  "icon": "🧴",
  "confidence": 94.2,
  "disposal": "Recyclable — Check the recycling number...",
  "recyclable": true,
  "top3": [
    { "category": "Plastic", "confidence": 94.2 },
    { "category": "Metal",   "confidence": 3.1  },
    { "category": "Glass",   "confidence": 1.8  }
  ]
}
```

---

## Team

- **Uttam Utkarsh** — ML Engineer, Computer Vision, Web Integration

---

## License

This project is developed for academic purposes as a Final Year Project.
