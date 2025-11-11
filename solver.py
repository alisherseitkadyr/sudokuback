from copy import deepcopy

def is_valid(grid, row, col, num):
    """Check if `num` can be placed at (row, col)"""
    # Check row and column
    for i in range(9):
        if grid[row][i] == num:
            return False
        if grid[i][col] == num:
            return False

    # Check 3x3 box
    start_row = (row // 3) * 3
    start_col = (col // 3) * 3
    for r in range(start_row, start_row + 3):
        for c in range(start_col, start_col + 3):
            if grid[r][c] == num:
                return False

    return True


def find_empty(grid):
    """Find the first empty cell (0). Returns (row, col) or None"""
    for r in range(9):
        for c in range(9):
            if grid[r][c] == 0:
                return r, c
    return None


def solve_sudoku(grid):
    """Solve a sudoku grid in-place. Grid should be a 9x9 list of ints with 0 for empty.
    Returns True if solved, False if unsolvable."""
    empty = find_empty(grid)
    if not empty:
        return True  # Solved
    row, col = empty

    for num in range(1, 10):
        if is_valid(grid, row, col, num):
            grid[row][col] = num
            if solve_sudoku(grid):
                return True
            grid[row][col] = 0  # Backtrack

    return False


def solve(grid):
    """Public helper: takes a 9x9 list (or nested numpy lists), returns solved grid or raises ValueError."""
    if len(grid) != 9 or any(len(row) != 9 for row in grid):
        raise ValueError("Grid must be 9x9")
    grid_copy = deepcopy([[int(cell) for cell in row] for row in grid])
    if solve_sudoku(grid_copy):
        return grid_copy
    raise ValueError("Sudoku puzzle is unsolvable")
