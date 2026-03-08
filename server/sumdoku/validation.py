"""Input validation helpers for Sumdoku."""

import math


def compute_box_dims(n: int) -> tuple[int, int]:
    """Find the most-square-like factor pair (a, b) where a*b=n and a <= b.

    Both factors must be >= 2, so prime n is rejected.
    Returns (box_rows, box_cols) where box_rows <= box_cols.
    """
    best_a = 1
    best_b = n
    for a in range(2, int(math.isqrt(n)) + 1):
        if n % a == 0:
            b = n // a
            if a >= 2 and b >= 2:
                best_a, best_b = a, b
    if best_a < 2:
        raise ValueError(
            f"n={n} is prime or has no factor pair with both factors >= 2; "
            "cannot form valid box dimensions"
        )
    return best_a, best_b


def validate_n(n: int) -> tuple[int, int]:
    """Validate board size n and return (box_rows, box_cols).

    Requirements: n must be an integer >= 4, and composite (not prime).
    """
    if not isinstance(n, int):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    if n < 4:
        raise ValueError(f"n must be >= 4, got {n}")
    return compute_box_dims(n)


def validate_difficulty(d: int) -> None:
    """Assert difficulty is an integer in [1, 100]."""
    if not isinstance(d, int):
        raise TypeError(f"difficulty must be an integer, got {type(d).__name__}")
    if not 1 <= d <= 100:
        raise ValueError(f"difficulty must be in [1, 100], got {d}")


def validate_coords(x: int, y: int, n: int) -> None:
    """Assert 0 <= x, y < n. x=column, y=row."""
    if not (isinstance(x, int) and isinstance(y, int)):
        raise TypeError("coordinates must be integers")
    if not (0 <= x < n and 0 <= y < n):
        raise ValueError(f"coordinates ({x}, {y}) out of range for n={n}")


def validate_value(v: int, n: int) -> None:
    """Assert v is an integer in [1, n]."""
    if not isinstance(v, int):
        raise TypeError(f"value must be an integer, got {type(v).__name__}")
    if not 1 <= v <= n:
        raise ValueError(f"value must be in [1, {n}], got {v}")
