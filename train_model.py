
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.applications import MobileNetV2

DATASET_DIR   = "dataset" 
MODEL_SAVE    = "model/trashsort_model.h5"
IMG_SIZE      = (224, 224)
BATCH_SIZE    = 32
EPOCHS        = 50
SEED          = 42

CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

DISPLAY_NAMES = {
    "cardboard": "Paper / Cardboard",
    "glass":     "Glass",
    "metal":     "Metal",
    "paper":     "Paper",
    "plastic":   "Plastic",
    "trash":     "General Trash"
}
DISPOSAL = {
    "cardboard": "♻️ Recyclable — Place in the blue/paper recycling bin.",
    "glass":     "♻️ Recyclable — Place in the glass recycling bin.",
    "metal":     "♻️ Recyclable — Place in the metal/tin recycling bin.",
    "paper":     "♻️ Recyclable — Place in the blue/paper recycling bin.",
    "plastic":   "♻️ Recyclable — Check the number — most plastics go in the blue bin.",
    "trash":     "🗑️ General Waste — Place in the general waste bin."
}

os.makedirs("model", exist_ok=True)

print("\n📂  Loading dataset...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    seed=SEED
)

val_gen = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=SEED
)

NUM_CLASSES = len(train_gen.class_indices)
print(f"Found {train_gen.samples} training images, {val_gen.samples} validation images")
print(f"Classes: {train_gen.class_indices}")

import json
with open("model/class_indices.json", "w") as f:
    json.dump(train_gen.class_indices, f)
print(" Saved class indices to model/class_indices.json")

print("\nBuilding model with MobileNetV2 backbone...")

base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
    ModelCheckpoint(MODEL_SAVE, monitor="val_accuracy", save_best_only=True, verbose=1)
]

print("\nPhase 1: Training top layers (base frozen)...")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    callbacks=callbacks
)

print("\nPhase 2: Fine-tuning top 30 layers of MobileNetV2...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    initial_epoch=len(history1.history["accuracy"]),
    callbacks=callbacks
)

print("\nEvaluating on validation set...")
loss, acc = model.evaluate(val_gen)
print(f"Validation Accuracy: {acc*100:.2f}%")
print(f"Validation Loss: {loss:.4f}")

all_acc  = history1.history["accuracy"]  + history2.history["accuracy"]
all_val  = history1.history["val_accuracy"] + history2.history["val_accuracy"]
all_loss = history1.history["loss"] + history2.history["loss"]
all_vloss= history1.history["val_loss"] + history2.history["val_loss"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(all_acc, label="Train Accuracy")
axes[0].plot(all_val, label="Val Accuracy")
axes[0].set_title("Model Accuracy")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
axes[0].legend(); axes[0].grid(True)

axes[1].plot(all_loss, label="Train Loss")
axes[1].plot(all_vloss, label="Val Loss")
axes[1].set_title("Model Loss")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
axes[1].legend(); axes[1].grid(True)

plt.tight_layout()
plt.savefig("model/training_history.png", dpi=150)
print("Saved training plot to model/training_history.png")

print(f"\nTraining complete! Model saved to: {MODEL_SAVE}")
