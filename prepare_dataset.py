"""
Prepare the dataset: copy images from raw/ into train/, val/, test/ splits.
Run this once before training.

Usage:
    python prepare_dataset.py
"""
import random
from pathlib import Path

import cv2

RAW_DIR = Path('datasets/raw/extracted_images')
IMG_SIZE = 32

FOLDER_TO_LABEL = {
    '(':    '(',
    ')':    ')',
    '+':    '+',
    '-':    '-',
    '0':    '0',
    '1':    '1',
    '2':    '2',
    '3':    '3',
    '4':    '4',
    '5':    '5',
    '6':    '6',
    '7':    '7',
    '8':    '8',
    '9':    '9',
    'div':  'div',
    '=':    '=',
    'times': 'times',
    'X':    'X',
}

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
# TEST = remaining 10% — no augmentation; ImageDataGenerator handles it at training time

random.seed(42)


def prepare():
    for folder, label in FOLDER_TO_LABEL.items():
        src_dir = RAW_DIR / folder
        if not src_dir.exists():
            print(f"  WARNING: {src_dir} not found — skipping")
            continue

        files = [f for f in src_dir.iterdir() if f.suffix.lower() in ('.jpg', '.png', '.jpeg')]
        random.shuffle(files)

        n = len(files)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * VAL_RATIO)

        splits = {
            'train': files[:n_train],
            'val':   files[n_train:n_train + n_val],
            'test':  files[n_train + n_val:],
        }

        for split_name, file_list in splits.items():
            out_dir = Path(f'datasets/{split_name}') / label
            out_dir.mkdir(parents=True, exist_ok=True)

            for src_path in file_list:
                img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                cv2.imwrite(str(out_dir / src_path.name), img)

        print(f"  {label}: {len(splits['train'])} train / {len(splits['val'])} val / {len(splits['test'])} test")

    print("\nDataset preparation complete.")


if __name__ == '__main__':
    prepare()
