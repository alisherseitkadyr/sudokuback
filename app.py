import os

# Reduce TensorFlow logging (must be set before TF is imported).
# 0 = all logs, 1 = INFO removed, 2 = WARNING removed, 3 = ERROR only
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from flask import Flask, request, jsonify
import cv2
import numpy as np
from preprocess import preprocess_sudoku, split_into_cells
from model import SudokuDigitModel
from solver import solve as solve_sudoku
from flask_cors import CORS

from pathlib import Path
import sys

app = Flask(__name__)
# Enable CORS so browser clients can call this API
CORS(app)
# Use the model shipped with the project by default. This is robust to
# working directory changes and avoids hard-coded user home paths.
model_file = Path(__file__).resolve().parent / 'digit_resnet_model.h5'
if not model_file.exists():
    sys.exit(f"Model file not found at {model_file}.\nPlace the trained .h5 file there or update the path in app.py to point to your model.")
model = SudokuDigitModel(model_path=str(model_file))

@app.route('/recognize', methods=['POST'])
def recognize():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    np_img = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    try:
        processed = preprocess_sudoku(img)
        cells = split_into_cells(processed)
        grid = model.predict_grid(cells)
        # Ensure plain Python ints for JSON serialization
        recognized = [[int(x) for x in row] for row in grid]

        # Solve the recognized grid
        try:
            solved = solve_sudoku(recognized)
        except ValueError as e:
            return jsonify({'recognized': recognized, 'error': str(e)}), 400

        return jsonify({'recognized': recognized, 'solved': solved})
    except ValueError as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    """Simple health endpoint reporting app and model status."""
    status = {'status': 'ok'}
    try:
        model_present = model is not None
    except NameError:
        model_present = False
    status['model_loaded'] = bool(model_present)
    return jsonify(status), 200

if __name__ == '__main__':
    # Allow overriding port via environment variable (useful if 5000 is busy)
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port)
