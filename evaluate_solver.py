"""
Metric 2 — End-to-End Solving Correctness.

Tests the full pipeline (preprocessing → segmentation → CNN → solver) on a
set of labelled equation images and reports what percentage produce the correct answer.

Usage:
    python evaluate_solver.py

Place test equation images in datasets/equations/ with filenames encoding the
expected answer, e.g.:
    3x_plus_5_eq_11__x=2.jpg   (expected answer: x = 2)
    12_plus_7_mul_3__33.jpg    (expected answer: 33)

Filename format: anything__<expected_answer>.jpg
"""
import json
import os
from pathlib import Path

import cv2

from preprocessing import preprocess_array
from segmentation import segment_characters
from recognizer import load_model, predict_equation
from solver import solve_equation

EQ_DIR = Path('datasets/equations')


def run_evaluation():
    model = load_model()

    if not EQ_DIR.exists():
        print(f"No equation test images found at {EQ_DIR}.")
        print("Create datasets/equations/ and add images named: <description>__<expected>.jpg")
        return

    files = list(EQ_DIR.glob('*.jpg')) + list(EQ_DIR.glob('*.png'))
    if not files:
        print("No images in datasets/equations/")
        return

    total = 0
    correct = 0
    failed_recognition = 0
    failed_solving = 0

    print(f"\nRunning end-to-end evaluation on {len(files)} equation images...\n")
    print(f"{'Image':<40} {'Recognised':<15} {'Answer':<15} {'Expected':<15} {'OK?'}")
    print("-" * 95)

    for img_path in sorted(files):
        name = img_path.stem
        if '__' not in name:
            print(f"  Skipping {img_path.name} — filename must contain '__<expected>'")
            continue

        expected = name.split('__')[-1].replace('_', ' ')

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        binary = preprocess_array(img)
        chars = segment_characters(binary)

        if not chars:
            recognised = ''
            answer = 'Error: no characters found'
            failed_recognition += 1
        else:
            recognised = predict_equation(chars, model)
            answer = solve_equation(recognised)
            if answer.startswith('Error'):
                failed_solving += 1

        total += 1
        ok = (answer.strip() == expected.strip())
        if ok:
            correct += 1

        status = 'YES' if ok else 'NO'
        print(f"{img_path.name:<40} {recognised:<15} {answer:<15} {expected:<15} {status}")

    if total == 0:
        print("No valid test images processed.")
        return

    e2e_acc = correct / total * 100
    print("\n" + "=" * 55)
    print("END-TO-END SOLVING RESULTS")
    print("=" * 55)
    print(f"Total equations tested:      {total}")
    print(f"Correct answers:             {correct}")
    print(f"End-to-end accuracy:         {e2e_acc:.1f}%")
    print(f"Failed at recognition stage: {failed_recognition}")
    print(f"Failed at solving stage:     {failed_solving}")

    # Load CNN recognition accuracy for full report
    cnn_rec = None
    rec_path = Path('models/cnn_recognition_results.json')
    if rec_path.exists():
        with open(rec_path) as f:
            cnn_rec = json.load(f).get('cnn_recognition_accuracy')

    tess_acc = None
    tess_path = Path('models/tesseract_baseline.json')
    if tess_path.exists():
        with open(tess_path) as f:
            tess_acc = json.load(f).get('tesseract_accuracy')

    print("\n" + "=" * 55)
    print("FULL EVALUATION REPORT TABLE")
    print("=" * 55)
    print(f"{'Metric':<40} {'CNN':>8}  {'Tesseract':>10}")
    print("-" * 55)
    rec_str   = f"{cnn_rec:.1f}%"    if cnn_rec  is not None else "run evaluate_recognition.py"
    tess_str  = f"{tess_acc:.1f}%"   if tess_acc is not None else "run baseline_tesseract.py"
    e2e_str   = f"{e2e_acc:.1f}%"
    print(f"{'Character recognition accuracy':<40} {rec_str:>8}  {tess_str:>10}")
    print(f"{'End-to-end solving correctness':<40} {e2e_str:>8}  {'N/A':>10}")
    print("=" * 55)

    results = {'e2e_accuracy': e2e_acc, 'correct': correct, 'total': total}
    with open('models/solver_results.json', 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    run_evaluation()
