import numpy as np
import os
from pathlib import Path
from typing import List, Tuple

from postprocess import resolve_equation

_HERE = Path(__file__).parent

# Mapping from class index to character string
# Order matches the sorted folder names used during training (prepare_dataset.py)
CLASS_LABELS = {
    0: '(',
    1: ')',
    2: '+',
    3: '-',
    4: '0',
    5: '1',
    6: '2',
    7: '3',
    8: '4',
    9: '5',
    10: '6',
    11: '7',
    12: '8',
    13: '9',
    14: '=',
    15: 'x',   # 'X' folder → variable
    16: '/',   # 'div' folder → division
    17: '*',   # 'times' folder → multiplication
}

NUM_CLASSES = len(CLASS_LABELS)
TOP_K = 4

_model = None


def load_model(model_path: str = None):
    global _model
    if _model is None:
        if model_path is None:
            model_path = str(_HERE / 'models' / 'cnn_model.h5')
        from tensorflow import keras
        _model = keras.models.load_model(model_path)
    return _model


def _prep_for_model(char_img: np.ndarray) -> np.ndarray:
    """Invert (segmentation gives white-on-black) and normalise to [0, 1]."""
    arr = (255 - char_img).astype('float32') / 255.0
    return arr.reshape(32, 32, 1)


def predict_topk(char_img: np.ndarray, model=None, k: int = TOP_K) -> List[Tuple[str, float]]:
    """Return the top-K (label, probability) candidates for one character image."""
    if model is None:
        model = load_model()
    batch = _prep_for_model(char_img).reshape(1, 32, 32, 1)
    preds = model.predict(batch, verbose=0)[0]
    idxs = np.argsort(preds)[::-1][:k]
    return [(CLASS_LABELS[int(i)], float(preds[int(i)])) for i in idxs]


def predict_character(char_img: np.ndarray, model=None) -> str:
    """Plain argmax classification — kept for backward compatibility."""
    return predict_topk(char_img, model, k=1)[0][0]


def predict_equation(char_images: List[np.ndarray],
                     model=None,
                     boxes: List[Tuple[int, int, int, int]] = None) -> str:
    """
    Classify a list of character images and assemble them into an equation string.

    When `boxes` is provided (bounding boxes from segment_with_boxes), we use
    top-K predictions plus aspect-ratio and grammar rules to override the CNN
    when its top-1 is implausible. Without boxes we fall back to plain argmax.
    """
    if not char_images:
        return ''
    if model is None:
        model = load_model()

    # Batched inference for speed
    batch = np.stack([_prep_for_model(c) for c in char_images], axis=0)
    preds = model.predict(batch, verbose=0)

    top_k_per_char: List[List[Tuple[str, float]]] = []
    for row in preds:
        idxs = np.argsort(row)[::-1][:TOP_K]
        top_k_per_char.append([(CLASS_LABELS[int(i)], float(row[int(i)])) for i in idxs])

    if boxes is None or len(boxes) != len(char_images):
        # No bbox info — just take argmax per char
        return ''.join(cands[0][0] for cands in top_k_per_char)

    return resolve_equation(top_k_per_char, boxes)
