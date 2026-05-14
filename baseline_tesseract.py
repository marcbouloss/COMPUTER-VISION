"""
Tesseract baseline — for comparison only.
Runs pytesseract on the test set and reports recognition accuracy.
NOT used in the main pipeline.

Usage:
    python baseline_tesseract.py
"""
import os
import json
from pathlib import Path

import cv2
import numpy as np
import pytesseract

# Path to Tesseract executable (Windows default)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

TEST_DIR = Path('datasets/test')

# Map folder names back to the display character
FOLDER_TO_CHAR = {
    '(':    '(',
    ')':    ')',
    '+':    '+',
    '-':    '-',
    '0': '0', '1': '1', '2': '2', '3': '3', '4': '4',
    '5': '5', '6': '6', '7': '7', '8': '8', '9': '9',
    'div':   '/',
    '=':    '=',
    'times': '*',
    'X':    'x',
}

# Tesseract config optimised for single characters
TESS_CONFIG = '--psm 10 -c tessedit_char_whitelist=0123456789+-*/=x()'


def ocr_single_char(img: np.ndarray) -> str:
    """Run Tesseract on a single 32x32 character image."""
    # Scale up for better Tesseract recognition
    big = cv2.resize(img, (128, 128), interpolation=cv2.INTER_CUBIC)
    # Invert so characters are black on white (Tesseract expectation)
    if big.mean() < 127:
        big = cv2.bitwise_not(big)
    result = pytesseract.image_to_string(big, config=TESS_CONFIG).strip()
    return result[:1] if result else ''


def run_baseline():
    correct = 0
    total = 0
    errors_by_class = {}

    for folder, true_char in FOLDER_TO_CHAR.items():
        cls_dir = TEST_DIR / folder
        if not cls_dir.exists():
            continue

        files = list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.png'))
        cls_correct = 0

        for img_path in files:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            predicted = ocr_single_char(img)
            total += 1
            if predicted == true_char:
                correct += 1
                cls_correct += 1
            else:
                errors_by_class.setdefault(true_char, []).append(predicted)

        if files:
            acc = cls_correct / len(files) * 100
            print(f"  {true_char:5s}: {acc:.1f}%  ({cls_correct}/{len(files)})")

    if total == 0:
        print("No test images found. Run prepare_dataset.py first.")
        return

    overall = correct / total * 100
    print(f"\nTesseract overall accuracy: {overall:.2f}%  ({correct}/{total})")
    print("\nMost common errors (true → predicted):")
    for char, preds in sorted(errors_by_class.items()):
        from collections import Counter
        top = Counter(preds).most_common(3)
        print(f"  '{char}' misread as: {top}")

    # Save results for the evaluation report
    results = {'tesseract_accuracy': overall, 'correct': correct, 'total': total}
    with open('models/tesseract_baseline.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nSaved to models/tesseract_baseline.json")


if __name__ == '__main__':
    run_baseline()
