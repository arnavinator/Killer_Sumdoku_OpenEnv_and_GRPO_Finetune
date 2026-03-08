# CLAUDE.md - Killer Sudoku Environment

## Setup
```bash
source ../openenv-env/bin/activate   # Python 3.11, openenv pre-installed
cd killer_sudoku_env
```

## Commands
- Run demo: `python test.py`
- Run server: `uv run --project . server` or `python -m killer_sudoku_env.server.app`

## Architecture
- `models.py` — `KillerSudokuAction` (3 action types: propose_candidates, eliminate_candidate, enter_answer) and `KillerSudokuObservation`
- `client.py` — WebSocket client extending `EnvClient`, serializes action fields and deserializes observation
- `server/killer_sudoku_env_environment.py` — Core environment: reset/step, reward system, difficulty progression, candidate tracking
- `server/app.py` — FastAPI app using `create_app()` factory from openenv (no changes needed)
- `server/sumdoku/` — Puzzle engine copied from `killer_sudoku_if/sumdoku/` (no modifications)

## Key Conventions
- Coordinates: `x` = column, `y` = row, 0-indexed
- Board storage: row-major `cells[y][x]`
- Candidates dict: keys are `(x, y)` tuples internally, serialized as `"x,y"` strings in JSON
- `SUPPORTS_CONCURRENT_SESSIONS = False` — difficulty progression state is per-instance

## Reward Structure
- Thinking actions (propose/eliminate): +0.1 for first 6 steps after an enter_answer, then 0.0
- Correct answer: +1.0; Incorrect: -5.0
- Completion bonus: +5.0; 5-wrong penalty: -10.0
- Malformed action: -3.0

## Difficulty Progression
- Starts at n=9, difficulty=1
- After 5 games: avg(actual/max_possible) >= 0.9 → difficulty += 5; <= 0.1 → difficulty -= 2
- n advances/regresses through composite numbers >= 6 (floor: n=9)

## Gotchas
- `server/app.py` imports `models` from PYTHONPATH (set to `/app/env` in Docker via `from models import ...`)
- The sumdoku library is self-contained (stdlib only) — no extra dependencies needed
- `n` must be composite (not prime) for valid box dimensions
- The `enter` method on Sumdoku won't enter a value if the cell already has one — must `clear` first
