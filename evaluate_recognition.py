"""
Metric 1 — Recognition Performance.

Measures character-level accuracy, confusion matrix, and per-class accuracy
on the held-out test set. Also loads Tesseract baseline results for comparison.

Usage:
    python evaluate_recognition.py
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

from recognizer import load_model, predict_character, CLASS_LABELS

TEST_DIR = Path('datasets/test')

FOLDER_TO_IDX = {
    '(':    0,
    ')':    1,
    '+':    2,
    '-':    3,
    '0':    4,
    '1':    5,
    '2':    6,
    '3':    7,
    '4':    8,
    '5':    9,
    '6':    10,
    '7':    11,
    '8':    12,
    '9':    13,
    '=':    14,
    'X':    15,
    'div':  16,
    'times': 17,
}

LABEL_NAMES = [CLASS_LABELS[i] for i in sorted(CLASS_LABELS.keys())]


def evaluate():
    model = load_model()

    y_true = []
    all_imgs = []

    for folder, true_idx in FOLDER_TO_IDX.items():
        cls_dir = TEST_DIR / folder
        if not cls_dir.exists():
            print(f"  WARNING: {cls_dir} not found")
            continue

        files = list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.png'))
        for img_path in files:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (32, 32))
            all_imgs.append(img.astype('float32') / 255.0)
            y_true.append(true_idx)

    print(f"Loaded {len(all_imgs)} test images. Running batch prediction...")
    batch = np.array(all_imgs).reshape(-1, 32, 32, 1)
    preds = model.predict(batch, batch_size=256, verbose=1)
    y_pred = list(np.argmax(preds, axis=1))

    if not y_true:
        print("No test images found. Run prepare_dataset.py first.")
        return

    acc = accuracy_score(y_true, y_pred)
    print(f"\nCNN Character Recognition Accuracy: {acc * 100:.2f}%")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABEL_NAMES))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_NAMES)
    fig, ax = plt.subplots(figsize=(12, 10))
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    plt.title('CNN Confusion Matrix (Test Set)')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png', dpi=150)
    print("Saved confusion matrix to models/confusion_matrix.png")

    # Load Tesseract baseline for comparison
    tess_acc = None
    tess_path = Path('models/tesseract_baseline.json')
    if tess_path.exists():
        with open(tess_path) as f:
            tess_data = json.load(f)
        tess_acc = tess_data.get('tesseract_accuracy')

    print("\n" + "=" * 55)
    print("EVALUATION REPORT TABLE")
    print("=" * 55)
    print(f"{'Metric':<40} {'CNN':>8}  {'Tesseract':>10}")
    print("-" * 55)
    cnn_str = f"{acc * 100:.1f}%"
    tess_str = f"{tess_acc:.1f}%" if tess_acc is not None else "N/A (run baseline_tesseract.py)"
    print(f"{'Character recognition accuracy':<40} {cnn_str:>8}  {tess_str:>10}")
    print("=" * 55)

    # Save CNN accuracy for evaluate_solver.py
    results = {'cnn_recognition_accuracy': acc * 100}
    with open('models/cnn_recognition_results.json', 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    evaluate()
