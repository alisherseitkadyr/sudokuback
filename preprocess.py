import cv2
import numpy as np

def preprocess_sudoku(img_array):
    """
    Preprocesses a Sudoku image (as NumPy array) to isolate the grid.
    Returns a top-down binary image of the Sudoku grid.
    """
    # Convert to grayscale if needed
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_array

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    edges = cv2.Canny(thresh, 50, 150, apertureSize=3)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_contour = None
    max_area = 0

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            area = cv2.contourArea(approx)
            if area > max_area:
                max_area = area
                best_contour = approx

    if best_contour is None:
        raise ValueError("No Sudoku grid detected.")

    # Reorder points for perspective transform
    def reorder_points(pts):
        pts = pts.reshape((4,2))
        new_pts = np.zeros((4,2), dtype=np.float32)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        new_pts[0] = pts[np.argmin(s)]      # top-left
        new_pts[2] = pts[np.argmax(s)]      # bottom-right
        new_pts[1] = pts[np.argmin(diff)]   # top-right
        new_pts[3] = pts[np.argmax(diff)]   # bottom-left
        return new_pts

    sudoku_contour = reorder_points(best_contour)

    output_size = 450
    pts2 = np.float32([[0,0],[output_size,0],[output_size,output_size],[0,output_size]])
    matrix = cv2.getPerspectiveTransform(sudoku_contour, pts2)
    warped = cv2.warpPerspective(thresh, matrix, (output_size, output_size))

    # Slight dilation
    kernel = np.ones((2,2), np.uint8)
    final = cv2.dilate(warped, kernel, iterations=1)

    return final

def split_into_cells(warped):
    """
    Splits the Sudoku grid into 81 individual cells.
    Returns a list of 9x9 images.
    """
    cells = []
    h, w = warped.shape
    cell_h, cell_w = h//9, w//9

    for i in range(9):
        for j in range(9):
            y1, y2 = i*cell_h, (i+1)*cell_h
            x1, x2 = j*cell_w, (j+1)*cell_w
            cell = warped[y1:y2, x1:x2]

            # Remove small noise
            kernel = np.ones((2,2), np.uint8)
            cell = cv2.morphologyEx(cell, cv2.MORPH_OPEN, kernel)

            # Pad cell
            pad = 4
            cell = cv2.copyMakeBorder(cell, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            cells.append(cell)

    return cells
