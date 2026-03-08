"""Solution generation, cage partitioning, and given selection."""

from __future__ import annotations

import random
from typing import Optional

from .board import Board, Cage, CellState
from .difficulty import DifficultyParams, compute_params
from .solver import count_solutions
from .validation import validate_n, validate_difficulty


def _generate_solution(
    n: int, box_rows: int, box_cols: int, rng: random.Random
) -> list[list[int]]:
    """Generate a valid complete Sudoku grid using shift + random permutations."""
    # Base grid using shift method
    grid = [[0] * n for _ in range(n)]
    for y in range(n):
        for x in range(n):
            grid[y][x] = (box_cols * (y % box_rows) + y // box_rows + x) % n + 1

    # Apply random permutations (10 rounds)
    for _ in range(10):
        # Digit permutation
        perm = list(range(1, n + 1))
        rng.shuffle(perm)
        mapping = {i + 1: perm[i] for i in range(n)}
        for y in range(n):
            for x in range(n):
                grid[y][x] = mapping[grid[y][x]]

        # Row swaps within bands
        for band in range(n // box_rows):
            rows_in_band = list(range(band * box_rows, (band + 1) * box_rows))
            rng.shuffle(rows_in_band)
            new_rows = [grid[r] for r in rows_in_band]
            for i, r in enumerate(range(band * box_rows, (band + 1) * box_rows)):
                grid[r] = new_rows[i]

        # Column swaps within stacks
        for stack in range(n // box_cols):
            cols_in_stack = list(range(stack * box_cols, (stack + 1) * box_cols))
            rng.shuffle(cols_in_stack)
            for y in range(n):
                new_vals = [grid[y][c] for c in cols_in_stack]
                for i, c in enumerate(range(stack * box_cols, (stack + 1) * box_cols)):
                    grid[y][c] = new_vals[i]

        # Band swaps
        bands = list(range(n // box_rows))
        rng.shuffle(bands)
        new_grid = [None] * n
        for new_band, old_band in enumerate(bands):
            for r in range(box_rows):
                new_grid[new_band * box_rows + r] = grid[old_band * box_rows + r]
        grid = new_grid

        # Stack swaps
        stacks = list(range(n // box_cols))
        rng.shuffle(stacks)
        for y in range(n):
            old_row = grid[y][:]
            for new_stack, old_stack in enumerate(stacks):
                for c in range(box_cols):
                    grid[y][new_stack * box_cols + c] = old_row[old_stack * box_cols + c]

        # Transpose (only if boxes are square: box_rows == box_cols)
        if box_rows == box_cols and rng.random() < 0.5:
            grid = [[grid[x][y] for x in range(n)] for y in range(n)]

    return grid


def _neighbors(x: int, y: int, n: int) -> list[tuple[int, int]]:
    """4-connected neighbors of (x, y) within an n x n grid."""
    result = []
    if x > 0:
        result.append((x - 1, y))
    if x < n - 1:
        result.append((x + 1, y))
    if y > 0:
        result.append((x, y - 1))
    if y < n - 1:
        result.append((x, y + 1))
    return result


def _partition_cages(
    n: int,
    box_rows: int,
    box_cols: int,
    solution: list[list[int]],
    cage_size_max: int,
    cross_box_allowed: bool,
    rng: random.Random,
) -> list[Cage]:
    """Partition the grid into contiguous cages."""
    assigned = [[False] * n for _ in range(n)]
    cage_list: list[list[tuple[int, int]]] = []

    def get_box(x: int, y: int) -> int:
        return (y // box_rows) * (n // box_cols) + (x // box_cols)

    # Iterate cells in random order
    cells = [(x, y) for y in range(n) for x in range(n)]
    rng.shuffle(cells)

    for sx, sy in cells:
        if assigned[sy][sx]:
            continue

        # Start a new cage
        cage_cells = [(sx, sy)]
        cage_vals = {solution[sy][sx]}
        assigned[sy][sx] = True
        cage_box = get_box(sx, sy)

        # Grow the cage
        size = 1
        while size < cage_size_max:
            # Find valid adjacent unassigned cells
            frontier = []
            for cx, cy in cage_cells:
                for nx, ny in _neighbors(cx, cy, n):
                    if not assigned[ny][nx] and (nx, ny) not in frontier:
                        if not cross_box_allowed and get_box(nx, ny) != cage_box:
                            continue
                        # No-repeat: skip if value already in cage
                        if solution[ny][nx] in cage_vals:
                            continue
                        frontier.append((nx, ny))

            if not frontier:
                break

            # Pick a random neighbor to add
            chosen = rng.choice(frontier)
            cage_cells.append(chosen)
            cage_vals.add(solution[chosen[1]][chosen[0]])
            assigned[chosen[1]][chosen[0]] = True
            size += 1

            # Randomly stop growing (bias towards smaller cages)
            if rng.random() < 0.3:
                break

        cage_list.append(cage_cells)

    # Post-process: try to merge singleton cages into adjacent cages
    merged = [False] * len(cage_list)
    cell_to_cage: dict[tuple[int, int], int] = {}
    for i, cells_in_cage in enumerate(cage_list):
        for c in cells_in_cage:
            cell_to_cage[c] = i

    for i, cells_in_cage in enumerate(cage_list):
        if len(cells_in_cage) != 1 or merged[i]:
            continue
        cx, cy = cells_in_cage[0]
        cell_val = solution[cy][cx]
        # Find adjacent cages that aren't singletons and aren't too large
        candidates = []
        for nx, ny in _neighbors(cx, cy, n):
            j = cell_to_cage.get((nx, ny))
            if j is not None and j != i and not merged[j]:
                if len(cage_list[j]) < cage_size_max:
                    if cross_box_allowed or get_box(cx, cy) == get_box(nx, ny):
                        # No-repeat: check the cell's value isn't already in the target cage
                        target_vals = {solution[ty][tx] for tx, ty in cage_list[j]}
                        if cell_val not in target_vals:
                            candidates.append(j)
        if candidates:
            target = rng.choice(candidates)
            cage_list[target].append((cx, cy))
            cell_to_cage[(cx, cy)] = target
            merged[i] = True

    # Build Cage objects
    cages = []
    cage_id = 0
    for i, cells_in_cage in enumerate(cage_list):
        if merged[i]:
            continue
        target_sum = sum(solution[y][x] for x, y in cells_in_cage)
        cages.append(Cage(cage_id=cage_id, cells=cells_in_cage, target_sum=target_sum))
        cage_id += 1

    return cages


def _select_givens_simple(
    n: int, target_givens: int, rng: random.Random
) -> set[tuple[int, int]]:
    """Randomly select target_givens cells as givens."""
    all_cells = [(x, y) for y in range(n) for x in range(n)]
    rng.shuffle(all_cells)
    return set(all_cells[:target_givens])


def _select_givens_unique(
    n: int,
    box_rows: int,
    box_cols: int,
    solution: list[list[int]],
    cages: list[Cage],
    target_givens: int,
    rng: random.Random,
) -> set[tuple[int, int]]:
    """Select givens ensuring the puzzle has a unique solution.

    Strategy: find two solutions, add a given at a cell where they differ,
    repeat until unique, then fill to target and try to remove excess.
    """
    from .solver import Solver, SolverContradiction, _SolverData

    # Precompute solver data once — reused across all solve() calls
    data = _SolverData(n, box_rows, box_cols, cages)

    givens: set[tuple[int, int]] = set()
    givens_dict: dict[tuple[int, int], int] = {}

    while True:
        try:
            solver = Solver(n, box_rows, box_cols, cages, givens_dict, _data=data)
            solutions = solver.solve(2)
        except SolverContradiction:
            solutions = []

        if len(solutions) <= 1:
            break

        # Find cells where the two solutions differ
        sol_a, sol_b = solutions[0], solutions[1]
        diff_cells = []
        for y in range(n):
            for x in range(n):
                if sol_a[y][x] != sol_b[y][x] and (x, y) not in givens:
                    diff_cells.append((x, y))

        if not diff_cells:
            break

        # Add a random difference cell as a given
        x, y = rng.choice(diff_cells)
        givens.add((x, y))
        givens_dict[(x, y)] = solution[y][x]

    # If we need more givens to reach target, add random ones
    if len(givens) < target_givens:
        all_cells = [(x, y) for y in range(n) for x in range(n)]
        rng.shuffle(all_cells)
        for x, y in all_cells:
            if len(givens) >= target_givens:
                break
            if (x, y) not in givens:
                givens.add((x, y))
                givens_dict[(x, y)] = solution[y][x]

    # Try to remove excess givens while maintaining uniqueness
    if len(givens) > target_givens:
        given_list = list(givens)
        rng.shuffle(given_list)
        for x, y in given_list:
            if len(givens) <= target_givens:
                break
            test_givens = {k: v for k, v in givens_dict.items() if k != (x, y)}
            try:
                solver = Solver(n, box_rows, box_cols, cages, test_givens, _data=data)
                if solver.count_solutions(2) == 1:
                    givens.discard((x, y))
                    del givens_dict[(x, y)]
            except SolverContradiction:
                pass

    return givens


def generate_puzzle(
    n: int = 9,
    difficulty: int = 20,
    seed: Optional[int] = None,
    unique: bool = True,
) -> Board:
    """Generate a complete Sumdoku puzzle and return a Board."""
    validate_difficulty(difficulty)
    box_rows, box_cols = validate_n(n)
    params = compute_params(difficulty)

    rng = random.Random(seed)

    # Phase 1: Generate solution grid
    solution = _generate_solution(n, box_rows, box_cols, rng)

    # Phase 2: Partition into cages
    cages = _partition_cages(
        n, box_rows, box_cols, solution,
        params.cage_size_max, params.cross_box_allowed, rng,
    )

    # Phase 3: Select givens
    target_givens = round(params.given_pct * n * n)

    if unique:
        given_cells = _select_givens_unique(
            n, box_rows, box_cols, solution, cages, target_givens, rng
        )
    else:
        given_cells = _select_givens_simple(n, target_givens, rng)

    # Build the Board
    board = Board(n, box_rows, box_cols)
    for y in range(n):
        for x in range(n):
            board.set_solution(x, y, solution[y][x])
    for cage in cages:
        board.add_cage(cage)
    for x, y in given_cells:
        board.set_given(x, y)

    return board
