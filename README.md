---
title: Killer Sudoku Env Environment Server
emoji: 🎴
colorFrom: pink
colorTo: yellow
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# Killer Sudoku Environment

An OpenEnv environment for training LLMs on long-horizon reasoning via Killer Sudoku (Sumdoku) puzzles with adaptive difficulty progression.

## Overview

The agent solves Sumdoku puzzles by proposing candidate values, eliminating candidates through logical reasoning, and entering final answers. Difficulty automatically adapts based on rolling performance.

## Quick Start

### Direct (no Docker)

```python
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from killer_sudoku_env.server.killer_sudoku_env_environment import KillerSudokuEnvironment
from killer_sudoku_env.models import KillerSudokuAction

env = KillerSudokuEnvironment()
obs = env.reset()
print(obs.board_display)

# Enter an answer
obs = env.step(KillerSudokuAction(action_type="enter_answer", x=0, y=0, value=5))
print(obs.action_result, obs.reward)
```

### Docker

```bash
docker build -t killer_sudoku_env-env:latest -f server/Dockerfile .
```

```python
from killer_sudoku_env import KillerSudokuEnv, KillerSudokuAction

env = KillerSudokuEnv.from_docker_image("killer_sudoku_env-env:latest")
result = env.reset()
print(result.observation.board_display)
```

## Action Space

Three action types via `KillerSudokuAction`:

| Action | Required Fields | Description |
|--------|----------------|-------------|
| `propose_candidates` | `x`, `y`, `values` | Set candidate values for an empty cell |
| `eliminate_candidate` | `x`, `y`, `values`, `justification` | Remove candidates with reasoning |
| `enter_answer` | `x`, `y`, `value` | Place a final answer |

### Justifications for `eliminate_candidate`

- `row_constraint` — value already in row
- `column_constraint` — value already in column
- `cage_sum` — incompatible with cage target sum
- `propagation_of_prev_resolution` — follows from a previous elimination
- `logical_guess` — educated guess

## Observation Space

`KillerSudokuObservation` fields:

| Field | Type | Description |
|-------|------|-------------|
| `board_display` | `str` | ASCII art of the board |
| `rules_prompt` | `str` | Full rules (on reset only) |
| `action_result` | `str` | Feedback from last action |
| `candidates` | `Dict[str, List[int]]` | Candidates per cell (key: `"x,y"`) |
| `incorrect_answers` | `int` | Wrong answers this episode |
| `n` | `int` | Board size |
| `difficulty` | `int` | Current difficulty (1-100) |
| `done` | `bool` | Episode finished |
| `reward` | `float` | Reward for this step |

## Reward Structure

| Event | Reward |
|-------|--------|
| `propose_candidates` / `eliminate_candidate` (first 6 thinking steps) | +0.1 |
| `propose_candidates` / `eliminate_candidate` (after 6 thinking steps) | 0.0 |
| Correct answer | +1.0 |
| Incorrect answer | -5.0 |
| Puzzle completion bonus | +5.0 |
| 5th incorrect answer penalty | -10.0 |
| Step limit exceeded | -10.0 |
| Malformed action | -3.0 |

The thinking step counter resets to 0 each time `enter_answer` is called (correct or not).

## Termination Conditions

1. **Puzzle complete**: All cells correctly filled → +5.0 bonus, `done=True`
2. **5 incorrect answers**: → -10.0 penalty, `done=True`
3. **Step limit exceeded**: `n * n * 10` steps (e.g., 810 for 9x9) → -10.0 penalty, `done=True`

## Difficulty Progression

Starting values: `n=9`, `difficulty=1`.

After every 5 games, the system checks the rolling average of `actual_reward / max_possible_reward`:

- **avg_ratio ≥ 0.9**: difficulty += 5. If difficulty > 99: reset to difficulty=1, advance n to next composite number.
- **avg_ratio ≤ 0.1**: difficulty -= 2. If difficulty < 1: regress n to previous composite number with difficulty=99 (floor: n=6).

Valid n values are composite numbers ≥ 6: 6, 8, 9, 10, 12, 14, 15, 16, 18, ...

The floor is `n=9, difficulty=1` — the easiest possible puzzle. The agent can only progress upward in difficulty.

## Coordinate System

- `x` = column (0 = leftmost)
- `y` = row (0 = topmost)
- Board stored row-major: `cells[y][x]`

## Project Structure

```
killer_sudoku_env/
├── __init__.py                 # Exports: KillerSudokuAction, KillerSudokuObservation, KillerSudokuEnv
├── models.py                   # Action (3 types) and Observation data models
├── client.py                   # WebSocket client for remote server
├── test.py                     # Demo script (direct instantiation)
├── pyproject.toml              # Package config
├── CLAUDE.md                   # Developer reference
├── server/
│   ├── app.py                  # FastAPI server (HTTP + WebSocket)
│   ├── killer_sudoku_env_environment.py  # Core environment logic
│   └── sumdoku/                # Puzzle engine (copied from killer_sudoku_if)
│       ├── __init__.py         # Sumdoku class (public API)
│       ├── board.py            # Board, Cell, Cage data model
│       ├── solver.py           # Constraint propagation + backtracking
│       ├── generator.py        # Puzzle generation (3-phase)
│       ├── difficulty.py       # Difficulty → parameters mapping
│       ├── display.py          # ASCII art renderer
│       └── validation.py       # Input validators
```

## Deploying to Hugging Face Spaces

```bash
openenv push
openenv push --namespace my-org --private
```

## Running the Demo

```bash
cd killer_sudoku_env
python test.py
```

This exercises all action types, reward mechanics, termination, and difficulty progression without Docker.
