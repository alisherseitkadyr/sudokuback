import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import cv2

class SudokuDigitModel:
    def __init__(self, model_path='digit_resnet_sudoku.h5'):
        self.model = load_model(model_path)

    def predict_cell(self, cell_img):
        """
        Predict a single cell digit (0 if empty)
        """
        # Resize cell to match model input (e.g., 28x28)
        img_resized = cv2.resize(cell_img, (28, 28))
        # Normalize
        img_resized = img_resized.astype('float32') / 255.0
        # Convert to 3D array (H,W,C)
        if len(img_resized.shape) == 2:
            img_resized = np.expand_dims(img_resized, axis=-1)
        img_resized = np.expand_dims(img_resized, axis=0)  # batch dimension

        pred = self.model.predict(img_resized)
        digit = np.argmax(pred, axis=1)[0]

        return digit

    def predict_grid(self, cells):
        """
        Predict all 81 cells and return a 9x9 grid
        """
        grid = []
        for i in range(0, 81, 9):
            row = [self.predict_cell(c) for c in cells[i:i+9]]
            grid.append(row)
        return grid
