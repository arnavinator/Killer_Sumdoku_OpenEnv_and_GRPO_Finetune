"""ASCII art renderer with box-drawing characters for Sumdoku boards."""

from __future__ import annotations

from .board import Board, CellState

# Segment weight constants
_H = 'H'  # heavy (box boundary, different cage)
_L = 'L'  # light (box boundary, same cage -- cross-box cage)
_D = 'D'  # dashed (same box, different cage)
_N = 'N'  # none (same cage, same box)

# Characters for horizontal and vertical line segments
_HCHARS = {_H: '━', _L: '─', _D: '┄', _N: ' '}
_VCHARS = {_H: '┃', _L: '│', _D: '┆', _N: ' '}

# Junction lookup: (up, down, left, right) -> character
# Arms are H (heavy) or L (light). D is mapped to L before lookup.
# N means no arm in that direction.
_JUNCTIONS = {
    # All 16 cross combinations (all 4 arms present, H/L)
    (_H,_H,_H,_H): '╋', (_H,_H,_H,_L): '╉', (_H,_H,_L,_H): '╊', (_H,_H,_L,_L): '╂',
    (_H,_L,_H,_H): '╇', (_H,_L,_H,_L): '╃', (_H,_L,_L,_H): '╄', (_H,_L,_L,_L): '╀',
    (_L,_H,_H,_H): '╈', (_L,_H,_H,_L): '╅', (_L,_H,_L,_H): '╆', (_L,_H,_L,_L): '╁',
    (_L,_L,_H,_H): '┿', (_L,_L,_H,_L): '┽', (_L,_L,_L,_H): '┾', (_L,_L,_L,_L): '┼',
    # Right T-junctions (left=N)
    (_H,_H,_N,_H): '┣', (_H,_H,_N,_L): '┠', (_H,_L,_N,_H): '┡', (_H,_L,_N,_L): '┞',
    (_L,_H,_N,_H): '┢', (_L,_H,_N,_L): '┟', (_L,_L,_N,_H): '┝', (_L,_L,_N,_L): '├',
    # Left T-junctions (right=N)
    (_H,_H,_H,_N): '┫', (_H,_H,_L,_N): '┨', (_H,_L,_H,_N): '┩', (_H,_L,_L,_N): '┦',
    (_L,_H,_H,_N): '┪', (_L,_H,_L,_N): '┧', (_L,_L,_H,_N): '┥', (_L,_L,_L,_N): '┤',
    # Down T-junctions (up=N)
    (_N,_H,_H,_H): '┳', (_N,_H,_H,_L): '┱', (_N,_H,_L,_H): '┲', (_N,_H,_L,_L): '┰',
    (_N,_L,_H,_H): '┯', (_N,_L,_H,_L): '┭', (_N,_L,_L,_H): '┮', (_N,_L,_L,_L): '┬',
    # Up T-junctions (down=N)
    (_H,_N,_H,_H): '┻', (_H,_N,_H,_L): '┹', (_H,_N,_L,_H): '┺', (_H,_N,_L,_L): '┸',
    (_L,_N,_H,_H): '┷', (_L,_N,_H,_L): '┵', (_L,_N,_L,_H): '┶', (_L,_N,_L,_L): '┴',
    # Corners
    (_N,_H,_N,_H): '┏', (_N,_H,_N,_L): '┎', (_N,_H,_H,_N): '┓', (_N,_H,_L,_N): '┒',
    (_N,_L,_N,_H): '┍', (_N,_L,_N,_L): '┌', (_N,_L,_H,_N): '┑', (_N,_L,_L,_N): '┐',
    (_H,_N,_N,_H): '┗', (_H,_N,_N,_L): '┖', (_H,_N,_H,_N): '┛', (_H,_N,_L,_N): '┚',
    (_L,_N,_N,_H): '┕', (_L,_N,_N,_L): '└', (_L,_N,_H,_N): '┙', (_L,_N,_L,_N): '┘',
    # Straight lines (opposite arms only)
    (_H,_H,_N,_N): '┃', (_L,_L,_N,_N): '│',
    (_N,_N,_H,_H): '━', (_N,_N,_L,_L): '─',
    (_N,_N,_H,_L): '╼', (_N,_N,_L,_H): '╾',
    # No arms
    (_N,_N,_N,_N): ' ',
}


def _junction(up: str, down: str, left: str, right: str) -> str:
    """Look up the box-drawing junction character for the given arm weights."""
    # Map D (dashed) to L (light) for junction lookup
    key = (
        _L if up == _D else up,
        _L if down == _D else down,
        _L if left == _D else left,
        _L if right == _D else right,
    )
    return _JUNCTIONS.get(key, '┼')


def render(board: Board) -> str:
    """Render the board as ASCII art.

    Line weight convention:
    - Thick lines (━ ┃): Box boundaries between cells in DIFFERENT cages
    - Thin lines  (─ │): Box boundaries between cells in the SAME cage (cross-box cage)
    - Dashed lines (┄ ┆): Cage boundaries within the same box
    - Spaces: Cells in the same cage within the same box (no border)

    Cell content: '.' (empty), 'N' (given), '(N)' (user-entered)
    Cage sum labels appear in the top-left cell of each cage.
    """
    n = board.n
    box_rows = board.box_rows
    box_cols = board.box_cols
    cell_w = 5 if n >= 10 else 4

    # Precompute cage label cells (topmost-leftmost cell in each cage)
    cage_label_cell: dict[int, tuple[int, int]] = {}
    for cage in board.cages:
        sorted_cells = sorted(cage.cells, key=lambda c: (c[1], c[0]))
        cage_label_cell[cage.cage_id] = sorted_cells[0]

    def is_box_h(y1: int, y2: int) -> bool:
        return y1 // box_rows != y2 // box_rows

    def is_box_v(x1: int, x2: int) -> bool:
        return x1 // box_cols != x2 // box_cols

    def same_cage(x1: int, y1: int, x2: int, y2: int) -> bool:
        if not (0 <= x1 < n and 0 <= y1 < n and 0 <= x2 < n and 0 <= y2 < n):
            return False
        return board.get_cell(x1, y1).cage_id == board.get_cell(x2, y2).cage_id

    def h_seg_weight(col: int, row_above: int, row_below: int) -> str:
        """Weight of a horizontal segment at column `col` between two rows."""
        if row_above < 0 or row_below >= n:
            return _H  # outer border
        if is_box_h(row_above, row_below):
            return _L if same_cage(col, row_above, col, row_below) else _H
        return _N if same_cage(col, row_above, col, row_below) else _D

    def v_seg_weight(col_left: int, col_right: int, row: int) -> str:
        """Weight of a vertical segment between two columns at `row`."""
        if col_left < 0 or col_right >= n:
            return _H  # outer border
        if is_box_v(col_left, col_right):
            return _L if same_cage(col_left, row, col_right, row) else _H
        return _N if same_cage(col_left, row, col_right, row) else _D

    def cell_content(x: int, y: int) -> str:
        cell = board.get_cell(x, y)
        if cell.state == CellState.EMPTY:
            return "."
        elif cell.state == CellState.GIVEN:
            return str(cell.value)
        else:
            return f"({cell.value})"

    def cage_label(x: int, y: int) -> str | None:
        cell = board.get_cell(x, y)
        if cage_label_cell.get(cell.cage_id) == (x, y):
            return str(board.get_cage(cell.cage_id).target_sum)
        return None

    # h_line indices: 0 = top border, 1..n-1 = between rows, n = bottom border
    # v_line indices: 0 = left border, 1..n-1 = between cols, n = right border

    def junc(vx: int, hy: int) -> str:
        """Junction character at v_line vx, h_line hy."""
        # up: v_line[vx] weight at row hy-1
        if hy == 0:
            up = _N
        elif vx == 0 or vx == n:
            up = _H
        else:
            up = v_seg_weight(vx - 1, vx, hy - 1)

        # down: v_line[vx] weight at row hy
        if hy == n:
            down = _N
        elif vx == 0 or vx == n:
            down = _H
        else:
            down = v_seg_weight(vx - 1, vx, hy)

        # left: h_line[hy] weight at col vx-1
        if vx == 0:
            left = _N
        elif hy == 0 or hy == n:
            left = _H
        else:
            left = h_seg_weight(vx - 1, hy - 1, hy)

        # right: h_line[hy] weight at col vx
        if vx == n:
            right = _N
        elif hy == 0 or hy == n:
            right = _H
        else:
            right = h_seg_weight(vx, hy - 1, hy)

        return _junction(up, down, left, right)

    lines: list[str] = []

    # === TOP BORDER (h_line 0) ===
    line = junc(0, 0)
    for x in range(n):
        line += '━' * cell_w
        line += junc(x + 1, 0)
    lines.append(line)

    # === CELL ROWS ===
    for y in range(n):
        # --- Label row ---
        label_line = "┃"
        for x in range(n):
            lbl = cage_label(x, y)
            content = lbl.ljust(cell_w) if lbl else " " * cell_w
            label_line += content
            vw = v_seg_weight(x, x + 1, y) if x < n - 1 else _H
            label_line += _VCHARS[vw]
        lines.append(label_line)

        # --- Value row ---
        val_line = "┃"
        for x in range(n):
            content = cell_content(x, y).center(cell_w)
            val_line += content
            vw = v_seg_weight(x, x + 1, y) if x < n - 1 else _H
            val_line += _VCHARS[vw]
        lines.append(val_line)

        # --- Separator row (h_line y+1) ---
        hy = y + 1
        line = junc(0, hy)
        for x in range(n):
            if hy == n:
                seg = _H  # bottom border
            else:
                seg = h_seg_weight(x, y, y + 1)
            line += _HCHARS[seg] * cell_w
            line += junc(x + 1, hy)
        lines.append(line)

    return "\n".join(lines)
