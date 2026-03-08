"""Data model: Board, Cell, Cage, CellState."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class CellState(Enum):
    EMPTY = "empty"
    GIVEN = "given"
    ENTERED = "entered"


@dataclass
class Cage:
    cage_id: int
    cells: list[tuple[int, int]]  # list of (x, y)
    target_sum: int


@dataclass
class Cell:
    x: int
    y: int
    value: int = 0  # current displayed value (0 = empty)
    solution_value: int = 0
    state: CellState = CellState.EMPTY
    cage_id: int = -1


class Board:
    """Sumdoku board: n x n grid with box, row, column, and cage constraints."""

    def __init__(self, n: int, box_rows: int, box_cols: int) -> None:
        self.n = n
        self.box_rows = box_rows  # rows per box
        self.box_cols = box_cols  # cols per box
        # Row-major: _cells[y][x]
        self._cells: list[list[Cell]] = [
            [Cell(x=x, y=y) for x in range(n)] for y in range(n)
        ]
        self._cages: dict[int, Cage] = {}

    def get_cell(self, x: int, y: int) -> Cell:
        return self._cells[y][x]

    def set_solution(self, x: int, y: int, value: int) -> None:
        self._cells[y][x].solution_value = value

    def set_given(self, x: int, y: int) -> None:
        cell = self._cells[y][x]
        cell.state = CellState.GIVEN
        cell.value = cell.solution_value

    def enter_value(self, x: int, y: int, value: int) -> None:
        cell = self._cells[y][x]
        if cell.state == CellState.GIVEN:
            raise ValueError(f"Cannot enter value into given cell ({x}, {y})")
        if cell.state == CellState.ENTERED:
            raise ValueError(f"Cell ({x}, {y}) already has an entered value; clear it first")
        cell.state = CellState.ENTERED
        cell.value = value

    def clear_cell(self, x: int, y: int) -> None:
        cell = self._cells[y][x]
        if cell.state == CellState.GIVEN:
            raise ValueError(f"Cannot clear given cell ({x}, {y})")
        if cell.state == CellState.EMPTY:
            raise ValueError(f"Cell ({x}, {y}) is already empty")
        cell.state = CellState.EMPTY
        cell.value = 0

    def add_cage(self, cage: Cage) -> None:
        self._cages[cage.cage_id] = cage
        for x, y in cage.cells:
            self._cells[y][x].cage_id = cage.cage_id

    def get_cage(self, cage_id: int) -> Cage:
        return self._cages[cage_id]

    def get_cage_for_cell(self, x: int, y: int) -> Cage:
        cid = self._cells[y][x].cage_id
        return self._cages[cid]

    @property
    def cages(self) -> list[Cage]:
        return list(self._cages.values())

    def get_box_index(self, x: int, y: int) -> int:
        """Return the index of the box containing (x, y)."""
        box_row = y // self.box_rows
        box_col = x // self.box_cols
        return box_row * (self.n // self.box_cols) + box_col

    def get_row_values(self, y: int) -> list[int]:
        return [c.value for c in self._cells[y] if c.value != 0]

    def get_col_values(self, x: int) -> list[int]:
        return [self._cells[y][x].value for y in range(self.n) if self._cells[y][x].value != 0]

    def get_box_values(self, box_idx: int) -> list[int]:
        boxes_per_row = self.n // self.box_cols
        box_row = box_idx // boxes_per_row
        box_col = box_idx % boxes_per_row
        start_y = box_row * self.box_rows
        start_x = box_col * self.box_cols
        values = []
        for dy in range(self.box_rows):
            for dx in range(self.box_cols):
                v = self._cells[start_y + dy][start_x + dx].value
                if v != 0:
                    values.append(v)
        return values

    def get_cage_values(self, cage_id: int) -> list[int]:
        cage = self._cages[cage_id]
        return [self._cells[y][x].value for x, y in cage.cells if self._cells[y][x].value != 0]

    def empty_cells(self) -> list[tuple[int, int]]:
        result = []
        for y in range(self.n):
            for x in range(self.n):
                if self._cells[y][x].state == CellState.EMPTY:
                    result.append((x, y))
        return result

    def is_complete(self) -> bool:
        return len(self.empty_cells()) == 0

    def current_grid(self) -> list[list[int]]:
        """Return 2D grid of current values (0 for empty)."""
        return [[self._cells[y][x].value for x in range(self.n)] for y in range(self.n)]

    def solution_grid(self) -> list[list[int]]:
        """Return 2D grid of solution values."""
        return [[self._cells[y][x].solution_value for x in range(self.n)] for y in range(self.n)]
