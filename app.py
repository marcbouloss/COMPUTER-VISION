"""
Flask web interface — upload a photo, run the full pipeline, display the result.

Routes:
    GET  /       → upload page
    POST /solve  → run pipeline, return result page
"""
import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, url_for

from preprocessing import preprocess_full
from segmentation import segment_with_boxes
from recognizer import load_model, predict_equation
from solver import solve_equation

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'gif'}

_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model()
    return _model


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/solve', methods=['POST'])
def solve():
    if 'image' not in request.files:
        return render_template('index.html', error='No file uploaded.')

    file = request.files['image']
    if file.filename == '' or not allowed_file(file.filename):
        return render_template('index.html', error='Please upload a valid image file (jpg/png).')

    # Save uploaded file
    ext = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    save_path = Path(app.config['UPLOAD_FOLDER']) / filename
    file.save(str(save_path))

    # Run pipeline
    img = cv2.imread(str(save_path))
    if img is None:
        return render_template('index.html', error='Could not read the uploaded image.')

    try:
        gray, binary = preprocess_full(img)
        chars, boxes = segment_with_boxes(binary, gray=gray)

        if not chars:
            return render_template(
                'index.html',
                error='No characters detected. Try a clearer photo with dark ink on white paper.',
                image_url=url_for('static', filename=f'uploads/{filename}'),
            )

        print(f"[DEBUG] {len(boxes)} boxes after segmentation: {boxes}", flush=True)
        model = get_model()
        equation = predict_equation(chars, model, boxes=boxes)
        answer = solve_equation(equation)
        display_equation = equation

        # Draw bounding boxes on original for preview
        annotated = img.copy()
        for (x, y, w, h) in boxes:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)

        # Save annotated image
        ann_filename = f"ann_{filename}"
        ann_path = Path('static') / 'uploads' / ann_filename
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ann_path), annotated)

        # Also copy original to static/uploads so it can be served
        orig_static = Path('static') / 'uploads' / filename
        cv2.imwrite(str(orig_static), img)

        return render_template(
            'result.html',
            equation=display_equation,
            answer=answer,
            image_url=url_for('static', filename=f'uploads/{filename}'),
            annotated_url=url_for('static', filename=f'uploads/{ann_filename}'),
            num_chars=len(chars),
        )

    except Exception as e:
        return render_template('index.html', error=f'Pipeline error: {e}')


if __name__ == '__main__':
    app.run(debug=True, port=5000)
