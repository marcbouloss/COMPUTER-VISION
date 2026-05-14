"""
Train the CNN character recognition model.

Usage:
    python train_model.py

Saves model to models/cnn_model.h5 and class label mapping to models/class_labels.json.
"""
import json
import os
from pathlib import Path

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

TRAIN_DIR = 'datasets/train'
VAL_DIR   = 'datasets/val'
IMG_SIZE  = 32
BATCH     = 32
EPOCHS    = 30
MODEL_OUT = 'models/cnn_model.h5'
LABELS_OUT = 'models/class_labels.json'


def build_model(num_classes: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ])
    return model


def train():
    os.makedirs('models', exist_ok=True)

    # On-the-fly augmentation for training only; val/test just normalise
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=0.1,
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = train_gen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        batch_size=BATCH,
        class_mode='categorical',
        shuffle=True,
    )

    val_data = val_gen.flow_from_directory(
        VAL_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        batch_size=BATCH,
        class_mode='categorical',
        shuffle=False,
    )

    num_classes = len(train_data.class_indices)
    print(f"Classes ({num_classes}): {train_data.class_indices}")

    # Save class index → label mapping (index is int, label is folder name)
    idx_to_label = {v: k for k, v in train_data.class_indices.items()}
    with open(LABELS_OUT, 'w') as f:
        json.dump(idx_to_label, f)
    print(f"Saved class labels to {LABELS_OUT}")

    # Class weights — counteract the 40x imbalance between '-' (27K) and 'div' (694)
    labels_array = train_data.classes
    unique_classes = np.unique(labels_array)
    weights = compute_class_weight('balanced', classes=unique_classes, y=labels_array)
    class_weight = dict(zip(unique_classes.tolist(), weights.tolist()))
    print(f"Class weights (min={min(weights):.2f}, max={max(weights):.2f})")

    model = build_model(num_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0003),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    model.summary()

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(MODEL_OUT, save_best_only=True, verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    ]

    history = model.fit(
        train_data,
        epochs=EPOCHS,
        validation_data=val_data,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    val_loss, val_acc = model.evaluate(val_data, verbose=0)
    print(f"\nFinal validation accuracy: {val_acc * 100:.2f}%")

    if val_acc < 0.90:
        print("WARNING: Validation accuracy below 90%. Consider more data or deeper model.")


if __name__ == '__main__':
    train()
