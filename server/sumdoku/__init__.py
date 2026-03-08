"""Sumdoku (Killer Sudoku) puzzle generator and game engine.

Public API:
    Sumdoku(n=9, difficulty=20, seed=None, unique=True)
    .check(x, y, value) -> bool
    .enter(x, y, value) -> dict
    .display() -> str
    .clear(x, y) -> None
"""

from __future__ import annotations

from .board import Board, CellState
from .display import render
from .generator import generate_puzzle
from .solver import Solver
from .validation import validate_coords, validate_value


class Sumdoku:
    """Sumdoku puzzle: create, play, check, and display."""

    def __init__(
        self,
        n: int = 9,
        difficulty: int = 20,
        seed: int | None = None,
        unique: bool = True,
    ) -> None:
        self._unique = unique
        self._board: Board = generate_puzzle(n, difficulty, seed, unique)

    @property
    def n(self) -> int:
        return self._board.n

    @property
    def board(self) -> Board:
        return self._board

    def check(self, x: int, y: int, value: int) -> bool:
        """Check whether placing `value` at (x, y) is correct.

        If unique=True: compares against stored solution.
        If unique=False: checks if a solution exists with the current
        entries plus the proposed value.
        """
        n = self._board.n
        validate_coords(x, y, n)
        validate_value(value, n)

        if self._unique:
            return value == self._board.get_cell(x, y).solution_value
        else:
            return self._check_non_unique(x, y, value)

    def _check_non_unique(self, x: int, y: int, value: int) -> bool:
        """For non-unique puzzles, verify the entry is consistent."""
        n = self._board.n
        givens: dict[tuple[int, int], int] = {}

        # Collect all current values (givens + entered)
        for cy in range(n):
            for cx in range(n):
                cell = self._board.get_cell(cx, cy)
                if cell.value != 0:
                    givens[(cx, cy)] = cell.value

        # Add proposed value
        givens[(x, y)] = value

        solver = Solver(
            n, self._board.box_rows, self._board.box_cols,
            self._board.cages, givens,
        )
        return solver.has_solution()

    def enter(self, x: int, y: int, value: int) -> dict:
        """Attempt to enter a value. Returns status dict.

        Returns:
            {"correct": bool, "complete": bool, "message": str}
        """
        n = self._board.n
        validate_coords(x, y, n)
        validate_value(value, n)

        cell = self._board.get_cell(x, y)
        if cell.state == CellState.GIVEN:
            return {
                "correct": False,
                "complete": False,
                "message": f"Cell ({x}, {y}) is a given and cannot be modified.",
            }
        if cell.state == CellState.ENTERED:
            return {
                "correct": False,
                "complete": False,
                "message": f"Cell ({x}, {y}) already has an entered value. Clear it first.",
            }

        correct = self.check(x, y, value)
        if correct:
            self._board.enter_value(x, y, value)
            complete = self._board.is_complete()
            msg = "Correct!"
            if complete:
                msg = "Congratulations! Puzzle complete!"
            return {"correct": True, "complete": complete, "message": msg}
        else:
            return {
                "correct": False,
                "complete": False,
                "message": f"Value {value} is not correct for cell ({x}, {y}).",
            }

    def display(self) -> str:
        """Return ASCII art representation of the current board state."""
        return render(self._board)

    def clear(self, x: int, y: int) -> None:
        """Clear a user-entered value at (x, y)."""
        n = self._board.n
        validate_coords(x, y, n)
        self._board.clear_cell(x, y)
