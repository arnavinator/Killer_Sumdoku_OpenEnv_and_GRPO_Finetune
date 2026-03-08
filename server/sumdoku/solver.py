"""Constraint-propagation + backtracking solver (bitmask-based) for Sumdoku.

Performance-critical module. Key optimizations:
- Event-driven propagation queue instead of full-grid scans
- Precomputed cage value combinations with bitmask filtering
- Shared precomputed data (_SolverData) across multiple solves
- int.bit_count() for popcount (C-level operation)
- Inlined hot paths to reduce method-call overhead
- Flat arrays instead of 2D lists for cache locality
"""

from __future__ import annotations

from .board import Cage


class SolverContradiction(Exception):
    """Raised when constraint propagation detects an impossibility."""


def _precompute_combos(n: int, k: int, target: int) -> tuple[int, ...]:
    """Return bitmasks of k distinct values from 1..n summing to target."""
    result: list[int] = []

    def rec(min_v: int, rem_k: int, rem_sum: int, mask: int) -> None:
        if rem_k == 0:
            if rem_sum == 0:
                result.append(mask)
            return
        min_possible = rem_k * min_v + rem_k * (rem_k - 1) // 2
        if rem_sum < min_possible:
            return
        max_possible = rem_k * n - rem_k * (rem_k - 1) // 2
        if rem_sum > max_possible:
            return
        for v in range(min_v, n + 1):
            if v > rem_sum:
                break
            rec(v + 1, rem_k - 1, rem_sum - v, mask | (1 << v))

    rec(1, k, target, 0)
    return tuple(result)


class _SolverData:
    """Precomputed, immutable solver data shared across solves."""
    __slots__ = ('n', 'nn', 'box_rows', 'box_cols', 'full_mask',
                 'peers', 'cage_cells', 'cage_sums', 'cell_cage',
                 'cage_combos')

    def __init__(
        self,
        n: int,
        box_rows: int,
        box_cols: int,
        cages: list[Cage],
    ) -> None:
        self.n = n
        self.nn = n * n
        self.box_rows = box_rows
        self.box_cols = box_cols
        self.full_mask = ((1 << (n + 1)) - 1) & ~1

        nn = n * n

        # Precompute peer indices (flat) for each cell — use tuples for speed
        peers: list[tuple[int, ...]] = [None] * nn  # type: ignore
        for y in range(n):
            for x in range(n):
                p = set()
                for xx in range(n):
                    if xx != x:
                        p.add(y * n + xx)
                for yy in range(n):
                    if yy != y:
                        p.add(yy * n + x)
                by = (y // box_rows) * box_rows
                bx = (x // box_cols) * box_cols
                for dy in range(box_rows):
                    for dx in range(box_cols):
                        ny2, nx2 = by + dy, bx + dx
                        if (nx2, ny2) != (x, y):
                            p.add(ny2 * n + nx2)
                peers[y * n + x] = tuple(p)
        self.peers = peers

        # Cage data
        num_cages = len(cages)
        cage_cells: list[tuple[int, ...]] = [None] * num_cages  # type: ignore
        for i, cage in enumerate(cages):
            cage_cells[i] = tuple(cy * n + cx for cx, cy in cage.cells)
        self.cage_cells = cage_cells

        self.cage_sums = [cage.target_sum for cage in cages]

        cell_cage = [-1] * nn
        for i, cage in enumerate(cages):
            for cx, cy in cage.cells:
                cell_cage[cy * n + cx] = i
        self.cell_cage = cell_cage

        # Precompute valid value combinations for each cage
        cage_combos: list[tuple[int, ...]] = [None] * num_cages  # type: ignore
        for i, cage in enumerate(cages):
            cage_combos[i] = _precompute_combos(n, len(cage.cells), cage.target_sum)
        self.cage_combos = cage_combos


class Solver:
    """Bitmask-based constraint propagation + backtracking with MRV heuristic."""

    def __init__(
        self,
        n: int,
        box_rows: int,
        box_cols: int,
        cages: list[Cage],
        givens: dict[tuple[int, int], int] | None = None,
        _data: _SolverData | None = None,
    ) -> None:
        self.n = n

        if _data is not None:
            self._data = _data
        else:
            self._data = _SolverData(n, box_rows, box_cols, cages)

        d = self._data
        nn = d.nn

        self._cands = [d.full_mask] * nn
        self._vals = [0] * nn
        self._solved_count = 0

        self._queue: list[int] = []
        self._dirty_cages: set[int] = set()

        if givens:
            for (x, y), val in givens.items():
                idx = y * n + x
                if self._vals[idx] == val:
                    continue
                if self._vals[idx] != 0:
                    raise SolverContradiction(
                        f"Cell ({x},{y}) already assigned"
                    )
                self._assign(idx, val)
            self._propagate()

    def _snapshot(self) -> tuple[list[int], list[int], int]:
        return (self._cands[:], self._vals[:], self._solved_count)

    def _restore(self, snap: tuple[list[int], list[int], int]) -> None:
        self._cands = snap[0][:]
        self._vals = snap[1][:]
        self._solved_count = snap[2]
        self._queue.clear()
        self._dirty_cages.clear()

    def _assign(self, idx: int, val: int) -> None:
        """Assign value to cell and enqueue for propagation."""
        vals = self._vals
        cands = self._cands
        if vals[idx] == val:
            return
        if vals[idx] != 0:
            raise SolverContradiction("Already assigned")
        bit = 1 << val
        if not (cands[idx] & bit):
            raise SolverContradiction("Value not in candidates")
        cands[idx] = bit
        vals[idx] = val
        self._solved_count += 1
        self._queue.append(idx)
        ci = self._data.cell_cage[idx]
        if ci >= 0:
            self._dirty_cages.add(ci)

    def _propagate(self) -> None:
        """Event-driven constraint propagation with cage combo filtering."""
        queue = self._queue
        dirty_cages = self._dirty_cages
        cands = self._cands
        vals = self._vals
        d = self._data
        peers = d.peers
        cell_cage = d.cell_cage
        solved_count = self._solved_count

        while queue or dirty_cages:
            # Phase 1: Peer elimination
            while queue:
                idx = queue.pop()
                val = vals[idx]
                if val == 0:
                    continue
                bit = 1 << val
                for pidx in peers[idx]:
                    pc = cands[pidx]
                    if pc & bit:
                        pc &= ~bit
                        if pc == 0:
                            self._solved_count = solved_count
                            raise SolverContradiction("No candidates")
                        cands[pidx] = pc
                        if vals[pidx] == 0 and pc.bit_count() == 1:
                            v = (pc & -pc).bit_length() - 1
                            vals[pidx] = v
                            solved_count += 1
                            queue.append(pidx)
                            ci = cell_cage[pidx]
                            if ci >= 0:
                                dirty_cages.add(ci)

            # Phase 2: Cage combo filtering
            if not dirty_cages:
                break
            cages_to_process = list(dirty_cages)
            dirty_cages.clear()

            for cage_idx in cages_to_process:
                cells = d.cage_cells[cage_idx]
                target = d.cage_sums[cage_idx]
                combos = d.cage_combos[cage_idx]

                unsolved = []
                solved_bits = 0
                solved_sum = 0

                for cidx in cells:
                    v = vals[cidx]
                    if v != 0:
                        solved_sum += v
                        solved_bits |= (1 << v)
                    else:
                        unsolved.append(cidx)

                if not unsolved:
                    if solved_sum != target:
                        self._solved_count = solved_count
                        raise SolverContradiction("Cage sum mismatch")
                    continue

                num_unsolved = len(unsolved)

                # Union of unsolved candidates
                unsolved_union = 0
                for cidx in unsolved:
                    unsolved_union |= cands[cidx]

                if num_unsolved <= 2:
                    # Per-cell filtering for 1-2 unsolved cells (cheap & exact)
                    if num_unsolved == 1:
                        cidx = unsolved[0]
                        valid_for_cell = 0
                        for combo in combos:
                            if (combo & solved_bits) != solved_bits:
                                continue
                            rem = combo & ~solved_bits
                            valid_for_cell |= (rem & cands[cidx])
                        if valid_for_cell == 0:
                            self._solved_count = solved_count
                            raise SolverContradiction("No valid cage combination")
                        pc = cands[cidx]
                        if valid_for_cell != pc:
                            cands[cidx] = valid_for_cell
                            if valid_for_cell.bit_count() == 1:
                                v = (valid_for_cell & -valid_for_cell).bit_length() - 1
                                vals[cidx] = v
                                solved_count += 1
                                queue.append(cidx)
                                ci = cell_cage[cidx]
                                if ci >= 0:
                                    dirty_cages.add(ci)
                    else:
                        # 2 unsolved: exact per-cell with direct other check
                        cidx_a, cidx_b = unsolved[0], unsolved[1]
                        cands_a, cands_b = cands[cidx_a], cands[cidx_b]
                        valid_a = 0
                        valid_b = 0
                        for combo in combos:
                            if (combo & solved_bits) != solved_bits:
                                continue
                            rem = combo & ~solved_bits
                            # rem has exactly 2 bits set
                            ra = rem & cands_a
                            rb = rem & cands_b
                            # Check each value assignment
                            check = ra
                            while check:
                                vbit = check & -check
                                check ^= vbit
                                partner = rem & ~vbit
                                if partner & cands_b:
                                    valid_a |= vbit
                                    valid_b |= partner
                            check = rb
                            while check:
                                vbit = check & -check
                                check ^= vbit
                                partner = rem & ~vbit
                                if partner & cands_a:
                                    valid_b |= vbit
                                    valid_a |= partner
                        if valid_a == 0 or valid_b == 0:
                            self._solved_count = solved_count
                            raise SolverContradiction("No valid cage combination")
                        if valid_a != cands_a:
                            cands[cidx_a] = valid_a
                            if valid_a.bit_count() == 1 and vals[cidx_a] == 0:
                                v = (valid_a & -valid_a).bit_length() - 1
                                vals[cidx_a] = v
                                solved_count += 1
                                queue.append(cidx_a)
                                ci = cell_cage[cidx_a]
                                if ci >= 0:
                                    dirty_cages.add(ci)
                        if valid_b != cands_b:
                            cands[cidx_b] = valid_b
                            if valid_b.bit_count() == 1 and vals[cidx_b] == 0:
                                v = (valid_b & -valid_b).bit_length() - 1
                                vals[cidx_b] = v
                                solved_count += 1
                                queue.append(cidx_b)
                                ci = cell_cage[cidx_b]
                                if ci >= 0:
                                    dirty_cages.add(ci)
                else:
                    # 3+ unsolved cells
                    # Eliminate solved values from unsolved cells (no repeats)
                    if solved_bits:
                        for cidx in unsolved:
                            pc = cands[cidx]
                            new_pc = pc & ~solved_bits
                            if new_pc != pc:
                                if new_pc == 0:
                                    self._solved_count = solved_count
                                    raise SolverContradiction("No candidates after dedup")
                                cands[cidx] = new_pc
                                if vals[cidx] == 0 and new_pc.bit_count() == 1:
                                    v = (new_pc & -new_pc).bit_length() - 1
                                    vals[cidx] = v
                                    solved_count += 1
                                    queue.append(cidx)
                                    ci = cell_cage[cidx]
                                    if ci >= 0:
                                        dirty_cages.add(ci)
                        # Recompute unsolved_union after dedup
                        unsolved_union = 0
                        for cidx in unsolved:
                            if vals[cidx] == 0:
                                unsolved_union |= cands[cidx]

                    # Combo filtering
                    valid_union = 0
                    for combo in combos:
                        if (combo & solved_bits) != solved_bits:
                            continue
                        rem = combo & ~solved_bits
                        if (rem & unsolved_union) != rem:
                            continue
                        valid_union |= rem
                        if valid_union == unsolved_union:
                            break

                    if valid_union == 0:
                        self._solved_count = solved_count
                        raise SolverContradiction("No valid cage combination")

                    for cidx in unsolved:
                        pc = cands[cidx]
                        new_pc = pc & valid_union
                        if new_pc != pc:
                            if new_pc == 0:
                                self._solved_count = solved_count
                                raise SolverContradiction("No candidates")
                            cands[cidx] = new_pc
                            if vals[cidx] == 0 and new_pc.bit_count() == 1:
                                v = (new_pc & -new_pc).bit_length() - 1
                                vals[cidx] = v
                                solved_count += 1
                                queue.append(cidx)
                                ci = cell_cage[cidx]
                                if ci >= 0:
                                    dirty_cages.add(ci)

        self._solved_count = solved_count

    def _search(self, solutions: list, max_solutions: int) -> None:
        """Backtracking search with MRV heuristic."""
        if len(solutions) >= max_solutions:
            return

        nn = self._data.nn
        if self._solved_count == nn:
            n = self.n
            vals = self._vals
            solutions.append([vals[y * n:(y + 1) * n] for y in range(n)])
            return

        # MRV: find unsolved cell with fewest candidates
        best_idx, best_count = -1, self.n + 1
        cands = self._cands
        vals = self._vals
        for idx in range(nn):
            if vals[idx] == 0:
                cnt = cands[idx].bit_count()
                if cnt < best_count:
                    best_idx = idx
                    best_count = cnt
                    if cnt == 2:
                        break

        if best_idx == -1:
            return

        snap = self._snapshot()
        mask = cands[best_idx]
        while mask:
            if len(solutions) >= max_solutions:
                return
            lsb = mask & -mask
            val = lsb.bit_length() - 1
            mask ^= lsb
            try:
                self._assign(best_idx, val)
                self._propagate()
                self._search(solutions, max_solutions)
            except SolverContradiction:
                pass
            self._restore(snap)

    def solve(self, max_solutions: int = 1) -> list[list[list[int]]]:
        """Find up to max_solutions solutions. Returns list of grids."""
        solutions: list[list[list[int]]] = []
        try:
            self._search(solutions, max_solutions)
        except SolverContradiction:
            pass
        return solutions

    def count_solutions(self, max_solutions: int = 2) -> int:
        return len(self.solve(max_solutions))

    def has_solution(self) -> bool:
        return self.count_solutions(1) >= 1


def count_solutions(
    n: int,
    box_rows: int,
    box_cols: int,
    cages: list[Cage],
    givens: dict[tuple[int, int], int] | None = None,
    max_solutions: int = 2,
) -> int:
    solver = Solver(n, box_rows, box_cols, cages, givens)
    return solver.count_solutions(max_solutions)


def has_solution(
    n: int,
    box_rows: int,
    box_cols: int,
    cages: list[Cage],
    givens: dict[tuple[int, int], int] | None = None,
) -> bool:
    solver = Solver(n, box_rows, box_cols, cages, givens)
    return solver.has_solution()


def solve(
    n: int,
    box_rows: int,
    box_cols: int,
    cages: list[Cage],
    givens: dict[tuple[int, int], int] | None = None,
) -> list[list[int]] | None:
    """Solve and return a single solution grid, or None."""
    solver = Solver(n, box_rows, box_cols, cages, givens)
    solutions = solver.solve(1)
    return solutions[0] if solutions else None
