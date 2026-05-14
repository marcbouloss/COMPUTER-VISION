import cv2
import numpy as np
from typing import List, Tuple


IMG_SIZE = 32
MIN_AREA = 40


def segment_characters(binary: np.ndarray) -> List[np.ndarray]:
    chars, _ = segment_with_boxes(binary)
    return chars


def segment_with_boxes(binary: np.ndarray, gray: np.ndarray = None):
    """
    Return (char_images, bounding_boxes) sorted left-to-right.

    `gray` is accepted for forward-compatibility but currently unused — we crop
    from the binary mask and let the recognizer handle inversion.
    """
    boxes = _detect_boxes(binary)
    if not boxes:
        return [], []

    print(f"[DEBUG seg] {len(boxes)} raw contour boxes", flush=True)
    boxes = _merge_strokes(boxes)
    print(f"[DEBUG seg] {len(boxes)} boxes after merge_strokes", flush=True)
    boxes = _split_wide_boxes(binary, boxes)
    print(f"[DEBUG seg] {len(boxes)} boxes after split_wide", flush=True)
    boxes.sort(key=lambda b: b[0])

    chars = []
    for box in boxes:
        x, y, w, h = box
        crop = binary[y:y + h, x:x + w]
        chars.append(_pad_and_resize(crop))
    return chars, boxes


def _detect_boxes(binary: np.ndarray) -> List[Tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA:
            continue
        boxes.append(cv2.boundingRect(cnt))
    return boxes


def _merge_strokes(boxes: List[Tuple]) -> List[Tuple]:
    """
    Merge contour boxes belonging to the same character (e.g. the two bars of
    '+' or '='). Two boxes are merged only if they overlap by >=50% of the
    smaller width — adjacent characters never get merged.
    """
    if len(boxes) <= 1:
        return [tuple(b) for b in boxes]

    boxes = [list(b) for b in sorted(boxes, key=lambda b: b[0])]
    changed = True
    while changed:
        changed = False
        out = []
        i = 0
        while i < len(boxes):
            if i == len(boxes) - 1:
                out.append(boxes[i])
                i += 1
                continue

            a, b = boxes[i], boxes[i + 1]
            ax, ay, aw, ah = a
            bx, by, bw, bh = b
            x_overlap = min(ax + aw, bx + bw) - max(ax, bx)
            smaller_w = min(aw, bw)
            overlap_ratio = x_overlap / smaller_w if smaller_w > 0 else 0

            if overlap_ratio >= 0.5:
                nx = min(ax, bx)
                ny = min(ay, by)
                nx2 = max(ax + aw, bx + bw)
                ny2 = max(ay + ah, by + bh)
                out.append([nx, ny, nx2 - nx, ny2 - ny])
                i += 2
                changed = True
            else:
                out.append(a)
                i += 1
        boxes = out

    return [tuple(b) for b in boxes]


def _split_wide_boxes(binary: np.ndarray, boxes: List[Tuple]) -> List[Tuple]:
    """Recursively split bounding boxes that contain two touching characters."""
    result = []
    for box in boxes:
        result.extend(_recursive_split(binary, box, depth=0))
    return result


def _recursive_split(binary, box, depth: int):
    if depth > 3:
        return [box]
    x, y, w, h = box
    if h == 0 or w == 0:
        return [box]

    aspect = w / h
    # Threshold 1.3: single characters like 'x' are ~1.0–1.2× wide,
    # while two merged characters (e.g. '8x') are typically ~1.4–1.6×.
    if aspect <= 1.3:
        return [box]

    crop = binary[y:y + h, x:x + w]
    col_sums = crop.sum(axis=0).astype(np.float32)
    if col_sums.size == 0:
        return [box]

    margin = max(int(w * 0.15), 3)
    region = col_sums[margin:w - margin]
    if len(region) == 0:
        return [box]

    min_idx = margin + int(np.argmin(region))
    avg_ink = col_sums.mean()
    if col_sums[min_idx] >= avg_ink * 0.55:
        return [box]

    left_cut = min_idx
    while left_cut > margin and col_sums[left_cut - 1] < avg_ink * 0.55:
        left_cut -= 1
    right_cut = min_idx
    while right_cut < w - margin - 1 and col_sums[right_cut + 1] < avg_ink * 0.55:
        right_cut += 1

    left = _tighten(binary, x, y, x + left_cut, y + h)
    right = _tighten(binary, x + right_cut, y, x + w, y + h)
    if not left or not right:
        return [box]

    return _recursive_split(binary, left, depth + 1) + _recursive_split(binary, right, depth + 1)


def _tighten(binary: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    sub = binary[y1:y2, x1:x2]
    rows = np.any(sub > 0, axis=1)
    cols = np.any(sub > 0, axis=0)
    if not rows.any() or not cols.any():
        return None
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    return (int(x1 + xmin), int(y1 + ymin), int(xmax - xmin + 1), int(ymax - ymin + 1))


def _pad_and_resize(crop: np.ndarray) -> np.ndarray:
    """Pad the crop to a square (black background, matches binary), then resize."""
    h, w = crop.shape[:2]
    side = max(h, w)
    padded = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    padded[y_off:y_off + h, x_off:x_off + w] = crop
    resized = cv2.resize(padded, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return resized
