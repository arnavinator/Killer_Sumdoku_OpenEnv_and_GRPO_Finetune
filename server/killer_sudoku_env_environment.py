# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Killer Sudoku Environment Implementation.

An RL environment for training LLMs on long-horizon reasoning via Sumdoku
puzzles with adaptive difficulty progression.
"""

from __future__ import annotations

import random
from collections import deque
from uuid import uuid4

from models import KillerSudokuAction, KillerSudokuObservation
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

from .sumdoku import Sumdoku
from .sumdoku.board import CellState
from .sumdoku.solver import SolverContradiction


# Valid n values: composite numbers >= 6
_VALID_N = [
    n for n in range(6, 101)
    if any(n % d == 0 and d >= 2 and n // d >= 2 for d in range(2, n))
]

_VALID_JUSTIFICATIONS = frozenset({
    "row_constraint",
    "column_constraint",
    "cage_sum",
    "propagation_of_prev_resolution",
    "logical_guess",
})


def _next_valid_n(n: int) -> int:
    """Return the next valid (composite) n above the given value."""
    for v in _VALID_N:
        if v > n:
            return v
    return _VALID_N[-1]


def _prev_valid_n(n: int) -> int:
    """Return the previous valid (composite) n below the given value, floor 6."""
    for v in reversed(_VALID_N):
        if v < n:
            return v
    return _VALID_N[0]  # 6


def _generate_rules_prompt(n: int) -> str:
    """Generate the full rules text for a Sumdoku puzzle of size n. Extended analysis and reasoning is encouraged."""
    from .sumdoku.validation import compute_box_dims
    box_rows, box_cols = compute_box_dims(n)
    return (
        f"KILLER SUDOKU (SUMDOKU) RULES - {n}x{n} Board\n"
        f"{'=' * 50}\n\n"
        f"1. Fill every cell with a number from 1 to {n}.\n"
        f"2. Each ROW must contain each number 1-{n} exactly once.\n"
        f"3. Each COLUMN must contain each number 1-{n} exactly once.\n"
        f"4. Each BOX ({box_rows}x{box_cols} region) must contain each number 1-{n} exactly once.\n"
        f"5. Cells are grouped into CAGES (shown by dashed borders).\n"
        f"   The numbers in each cage must sum to the cage's target (shown in top-left).\n"
        f"   No number may repeat within a cage.\n\n"
        f"COORDINATE SYSTEM:\n"
        f"  x = column (0 = leftmost, {n - 1} = rightmost)\n"
        f"  y = row    (0 = topmost,  {n - 1} = bottommost)\n\n"
        f"CELL DISPLAY:\n"
        f"  '.'   = empty cell (needs to be filled)\n"
        f"  'N'   = given (pre-filled, cannot be changed)\n"
        f"  '(N)' = your entered answer\n\n"
        f"AVAILABLE ACTIONS:\n"
        f"  1. propose_candidates(x, y, values) - Set candidate values for an empty cell.\n"
        f"     This helps you track which values are possible for each cell.\n"
        f"  2. eliminate_candidate(x, y, values, justification) - Remove candidate values\n"
        f"     from a cell with a reasoning justification. Valid justifications:\n"
        f"     row_constraint, column_constraint, cage_sum,\n"
        f"     propagation_of_prev_resolution, logical_guess\n"
        f"  3. enter_answer(x, y, value) - Place your final answer in a cell.\n"
        f"     Correct answers earn +1.0 reward. Incorrect answers cost -5.0.\n"
        f"     After 5 incorrect answers, the episode ends with an additional -10.0 penalty.\n"
        f"     Completing the puzzle earns a +5.0 bonus.\n\n"
        f"STRATEGY: Use propose_candidates and eliminate_candidate to reason through\n"
        f"the puzzle before committing answers with enter_answer.\n"
    )


class KillerSudokuEnvironment(Environment):
    """Killer Sudoku (Sumdoku) RL environment with adaptive difficulty.

    The agent solves Sumdoku puzzles using three action types:
    propose_candidates, eliminate_candidate, and enter_answer.
    Difficulty adjusts based on rolling performance over the last 5 games.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = False

    # Max steps per episode: n * n * 10 (e.g., 810 for 9x9).
    # Prevents infinite episodes from thinking-only action spam.
    _MAX_STEPS_PER_CELL = 10

    __slots__ = (
        '_state', '_n', '_difficulty', '_game_rewards', '_first_reset',
        '_sumdoku', '_incorrect_count', '_steps_since_enter',
        '_candidates', '_episode_reward', '_num_empty_cells',
        '_cached_rules_prompt', '_cached_rules_n',
        '_serialized_candidates', '_max_steps',
    )

    def __init__(self) -> None:
        self._state = State(episode_id=str(uuid4()), step_count=0)

        # Persistent state (survives across episodes)
        self._n: int = 9
        self._difficulty: int = 1
        self._game_rewards: deque[tuple[float, float]] = deque(maxlen=5)
        self._first_reset: bool = True

        # Episode state (reset each episode)
        self._sumdoku: Sumdoku | None = None
        self._incorrect_count: int = 0
        self._steps_since_enter: int = 0
        self._candidates: dict[tuple[int, int], list[int]] = {}
        self._episode_reward: float = 0.0
        self._num_empty_cells: int = 0

        # Caches
        self._cached_rules_prompt: str = ""
        self._cached_rules_n: int = -1
        self._serialized_candidates: dict[str, list[int]] = {}
        self._max_steps: int = self._n * self._n * self._MAX_STEPS_PER_CELL

    def _check_difficulty_progression(self) -> None:
        """Adjust difficulty based on rolling performance over last 5 games."""
        if len(self._game_rewards) < 5:
            return

        ratios = []
        for actual, max_possible in self._game_rewards:
            if max_possible > 0:
                ratios.append(actual / max_possible)
            else:
                ratios.append(0.0)
        avg_ratio = sum(ratios) / len(ratios)

        if avg_ratio >= 0.9:
            self._difficulty += 5
            if self._difficulty > 99:
                self._difficulty = 1
                self._n = _next_valid_n(self._n)
            self._game_rewards.clear()
        elif avg_ratio <= 0.1:
            if self._difficulty <= 1:
                # Already at minimum difficulty — regress n if possible
                if self._n <= 9:
                    self._difficulty = 1  # absolute floor
                else:
                    self._n = _prev_valid_n(self._n)
                    self._difficulty = 99
            else:
                self._difficulty = max(1, self._difficulty - 2)
            self._game_rewards.clear()

    def _serialize_candidates(self) -> dict[str, list[int]]:
        """Convert candidates dict to JSON-serializable format."""
        result: dict[str, list[int]] = {}
        for (x, y), vals in self._candidates.items():
            result[f"{x},{y}"] = vals
        self._serialized_candidates = result
        return result

    def _get_rules_prompt(self) -> str:
        """Return cached rules prompt, regenerating if n changed."""
        if self._cached_rules_n != self._n:
            self._cached_rules_prompt = _generate_rules_prompt(self._n)
            self._cached_rules_n = self._n
        return self._cached_rules_prompt

    def _make_observation(
        self,
        action_result: str = "",
        rules_prompt: str = "",
        done: bool = False,
        reward: float = 0.0,
    ) -> KillerSudokuObservation:
        """Build an observation from the current state."""
        board_display = self._sumdoku.display() if self._sumdoku else ""
        return KillerSudokuObservation(
            board_display=board_display,
            rules_prompt=rules_prompt,
            action_result=action_result,
            candidates=self._serialized_candidates,
            incorrect_answers=self._incorrect_count,
            n=self._n,
            difficulty=self._difficulty,
            done=done,
            reward=reward,
        )

    def reset(self) -> KillerSudokuObservation:
        """Reset the environment with a new puzzle.

        Records previous episode reward, checks difficulty progression,
        generates a new puzzle, and initializes candidates.
        """
        # Record previous episode reward (skip on very first reset)
        if not self._first_reset:
            max_possible = self._num_empty_cells * 1.0 + 5.0 if self._num_empty_cells > 0 else 0.0
            self._game_rewards.append((self._episode_reward, max_possible))
            self._check_difficulty_progression()
        self._first_reset = False

        self._state = State(episode_id=str(uuid4()), step_count=0)

        # Pick unique mode (95% True, 5% False)
        unique = random.random() < 0.95

        # Generate puzzle
        self._sumdoku = Sumdoku(n=self._n, difficulty=self._difficulty, unique=unique)

        # Initialize episode state
        self._incorrect_count = 0
        self._steps_since_enter = 0
        self._episode_reward = 0.0
        self._max_steps = self._n * self._n * self._MAX_STEPS_PER_CELL

        # Initialize candidates: every empty cell gets [1..n]
        empty_cells = self._sumdoku.board.empty_cells()
        self._num_empty_cells = len(empty_cells)
        all_values = list(range(1, self._n + 1))
        self._candidates = {(x, y): list(all_values) for x, y in empty_cells}
        self._serialize_candidates()

        rules_prompt = self._get_rules_prompt()

        return self._make_observation(
            action_result="New puzzle generated. Good luck!",
            rules_prompt=rules_prompt,
            done=False,
            reward=0.0,
        )

    def step(self, action: KillerSudokuAction) -> KillerSudokuObservation:  # type: ignore[override]
        """Execute an action in the environment.

        Dispatches to the appropriate handler based on action_type.
        Returns a malformed action penalty (-3.0) for invalid actions.
        """
        self._state.step_count += 1

        # Check step limit — terminates the episode to prevent infinite loops
        if self._state.step_count >= self._max_steps:
            reward = -10.0
            self._episode_reward += reward
            remaining = len(self._candidates)
            return self._make_observation(
                action_result=(
                    f"STEP LIMIT REACHED ({self._max_steps} steps). "
                    f"Episode over with {remaining} unsolved cell(s). (-10.0 penalty)"
                ),
                reward=reward,
                done=True,
            )

        action_type = action.action_type

        if action_type == "propose_candidates":
            return self._handle_propose_candidates(action)
        elif action_type == "eliminate_candidate":
            return self._handle_eliminate_candidate(action)
        elif action_type == "enter_answer":
            return self._handle_enter_answer(action)
        else:
            return self._malformed_action(f"Unknown action_type: '{action_type}'")

    def _malformed_action(self, msg: str) -> KillerSudokuObservation:
        """Return a -3.0 penalty for malformed actions."""
        reward = -3.0
        self._episode_reward += reward
        return self._make_observation(
            action_result=f"MALFORMED ACTION: {msg}",
            reward=reward,
        )

    def _validate_cell_empty(self, x: int, y: int) -> str | None:
        """Validate coordinates are in range and cell is empty. Returns error msg or None."""
        n = self._n
        if not (isinstance(x, int) and isinstance(y, int)):
            return f"Coordinates must be integers, got x={x}, y={y}"
        if not (0 <= x < n and 0 <= y < n):
            return f"Coordinates ({x}, {y}) out of range for {n}x{n} board"
        cell = self._sumdoku.board.get_cell(x, y)
        if cell.state != CellState.EMPTY:
            state_name = "a given" if cell.state == CellState.GIVEN else "already answered"
            return f"Cell ({x}, {y}) is {state_name} and cannot be modified"
        return None

    def _handle_propose_candidates(self, action: KillerSudokuAction) -> KillerSudokuObservation:
        """Handle propose_candidates action."""
        x, y = action.x, action.y
        values = action.values

        if values is None or not isinstance(values, list) or len(values) == 0:
            return self._malformed_action(
                "propose_candidates requires 'values' as a non-empty list of integers"
            )

        error = self._validate_cell_empty(x, y)
        if error:
            return self._malformed_action(error)

        # Validate all values are in range
        n = self._n
        for v in values:
            if not isinstance(v, int) or not (1 <= v <= n):
                return self._malformed_action(f"Value {v} out of range [1, {n}]")

        # Set candidates
        self._candidates[(x, y)] = sorted(set(values))
        self._serialize_candidates()

        # Reward: +0.1 if steps_since_enter < 6, else 0.0
        reward = 0.1 if self._steps_since_enter < 6 else 0.0
        self._steps_since_enter += 1
        self._episode_reward += reward

        return self._make_observation(
            action_result=f"Candidates for ({x}, {y}) set to {self._candidates[(x, y)]}",
            reward=reward,
        )

    def _handle_eliminate_candidate(self, action: KillerSudokuAction) -> KillerSudokuObservation:
        """Handle eliminate_candidate action."""
        x, y = action.x, action.y
        values = action.values
        justification = action.justification

        if values is None or not isinstance(values, list) or len(values) == 0:
            return self._malformed_action(
                "eliminate_candidate requires 'values' as a non-empty list of integers"
            )

        if justification is None or justification not in _VALID_JUSTIFICATIONS:
            return self._malformed_action(
                f"eliminate_candidate requires a valid 'justification'. "
                f"Got: {justification!r}. Valid: {sorted(_VALID_JUSTIFICATIONS)}"
            )

        error = self._validate_cell_empty(x, y)
        if error:
            return self._malformed_action(error)

        # Remove values from candidates
        current = self._candidates.get((x, y), [])
        new_candidates = [v for v in current if v not in values]
        if not new_candidates:
            # Don't allow eliminating all candidates
            return self._malformed_action(
                f"Cannot eliminate all candidates from ({x}, {y}). "
                f"Current: {current}, trying to remove: {values}"
            )
        self._candidates[(x, y)] = new_candidates
        self._serialize_candidates()

        # Reward: +0.1 if steps_since_enter < 6, else 0.0
        reward = 0.1 if self._steps_since_enter < 6 else 0.0
        self._steps_since_enter += 1
        self._episode_reward += reward

        eliminated = [v for v in values if v in current]
        return self._make_observation(
            action_result=(
                f"Eliminated {eliminated} from ({x}, {y}) "
                f"[{justification}]. Remaining: {new_candidates}"
            ),
            reward=reward,
        )

    def _handle_enter_answer(self, action: KillerSudokuAction) -> KillerSudokuObservation:
        """Handle enter_answer action."""
        x, y = action.x, action.y
        value = action.value

        if value is None or not isinstance(value, int):
            return self._malformed_action(
                "enter_answer requires 'value' as an integer"
            )

        n = self._n
        if not (1 <= value <= n):
            return self._malformed_action(f"Value {value} out of range [1, {n}]")

        if not (isinstance(x, int) and isinstance(y, int)):
            return self._malformed_action(f"Coordinates must be integers, got x={x}, y={y}")
        if not (0 <= x < n and 0 <= y < n):
            return self._malformed_action(
                f"Coordinates ({x}, {y}) out of range for {n}x{n} board"
            )

        # Reset thinking step counter
        self._steps_since_enter = 0

        # Try to enter the answer
        # SolverContradiction can occur in non-unique mode when the solver
        # finds an immediate contradiction — treat as incorrect answer.
        try:
            result = self._sumdoku.enter(x, y, value)
        except SolverContradiction:
            result = {
                "correct": False,
                "complete": False,
                "message": f"Value {value} is not correct for cell ({x}, {y}).",
            }

        if result["correct"]:
            reward = 1.0
            # Remove cell from candidates
            self._candidates.pop((x, y), None)
            self._serialize_candidates()

            msg = result["message"]

            if result["complete"]:
                reward += 5.0
                self._episode_reward += reward
                return self._make_observation(
                    action_result=f"CORRECT! {msg} Puzzle complete! Bonus +5.0!",
                    reward=reward,
                    done=True,
                )

            self._episode_reward += reward
            return self._make_observation(
                action_result=f"CORRECT! {msg} (+1.0)",
                reward=reward,
            )
        else:
            reward = -5.0
            self._incorrect_count += 1
            self._episode_reward += reward

            msg = result["message"]

            if self._incorrect_count >= 5:
                reward += -10.0
                self._episode_reward += -10.0
                return self._make_observation(
                    action_result=(
                        f"INCORRECT! {msg} (-5.0) "
                        f"5 incorrect answers reached. Episode over! (-10.0 penalty)"
                    ),
                    reward=reward,
                    done=True,
                )

            remaining = 5 - self._incorrect_count
            return self._make_observation(
                action_result=(
                    f"INCORRECT! {msg} (-5.0) "
                    f"{remaining} incorrect answer(s) remaining before episode ends."
                ),
                reward=reward,
            )

    @property
    def state(self) -> State:
        return self._state
