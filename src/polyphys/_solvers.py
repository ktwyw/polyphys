"""Small, dependency-free numerical helpers used internally."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Callable

Func = Callable[[float], float]


def bisect(
    func: Func,
    lo: float,
    hi: float,
    *,
    xtol: float = 1e-15,
    rtol: float = 1e-12,
    maxiter: int = 300,
) -> float:
    """Find a root of ``func`` in ``[lo, hi]`` by bisection.

    ``func(lo)`` and ``func(hi)`` must have opposite signs.
    """
    f_lo, f_hi = func(lo), func(hi)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    if f_lo * f_hi > 0.0:
        raise ValueError("Root is not bracketed: func(lo) and func(hi) have the same sign.")

    for _ in range(maxiter):  # halve the bracket until it is narrower than the tolerance
        mid = 0.5 * (lo + hi)
        f_mid = func(mid)
        if f_mid == 0.0 or 0.5 * (hi - lo) <= xtol + rtol * abs(mid):
            return mid
        if f_lo * f_mid < 0.0:  # sign change in the lower half -> root lies in [lo, mid]
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    raise RuntimeError("Bisection did not converge.")


def positive_root(func: Func, guess: float = 1.0, *, max_expansions: int = 80) -> float:
    """Find a root of ``func`` on the positive real axis.

    Starting from ``guess``, the bracket ``[lo, hi]`` is widened geometrically
    (``lo /= 2``, ``hi *= 2``) until ``func`` changes sign, then bisection is used.
    Suitable for monotonic relations such as modulus vs. crosslink density.
    """
    if guess <= 0.0:
        raise ValueError("guess must be positive.")
    lo = hi = guess
    f_lo = f_hi = func(guess)
    if f_lo == 0.0:
        return guess
    for _ in range(max_expansions):  # widen the bracket geometrically until func changes sign
        lo /= 2.0
        hi *= 2.0
        f_lo, f_hi = func(lo), func(hi)
        if f_lo * f_hi <= 0.0:
            return bisect(func, lo, hi)
    raise RuntimeError("Could not bracket a positive root.")


def newton(func: Func, x0: float, *, dfunc: Func | None = None, tol: float = 1e-12, maxiter: int = 100) -> float:
    """Newton's method with a numerical derivative if ``dfunc`` is not given."""
    x = x0
    for _ in range(maxiter):
        f = func(x)
        if dfunc is None:
            h = 1e-6 * max(1.0, abs(x))
            d = (func(x + h) - func(x - h)) / (2 * h)
        else:
            d = dfunc(x)
        if d == 0.0:
            raise RuntimeError("Zero derivative in Newton iteration.")
        step = f / d
        x -= step
        if abs(step) <= tol * max(1.0, abs(x)):
            return x
    raise RuntimeError("Newton iteration did not converge.")


def solve_linear(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve the square linear system ``A x = b`` by Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if any(len(row) != n for row in matrix) or len(matrix) != n:
        raise ValueError("matrix must be square and match the length of rhs.")
    a = [list(map(float, row)) + [float(b)] for row, b in zip(matrix, rhs)]  # augmented matrix [A | b]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))  # largest entry in this column
        if abs(a[pivot][col]) < 1e-300:
            raise ValueError("Matrix is singular.")
        a[col], a[pivot] = a[pivot], a[col]
        for row in range(col + 1, n):  # forward elimination
            factor = a[row][col] / a[col][col]
            if factor:
                for k in range(col, n + 1):
                    a[row][k] -= factor * a[col][k]
    x = [0.0] * n  # back substitution
    for row in range(n - 1, -1, -1):
        s = a[row][n] - sum(a[row][k] * x[k] for k in range(row + 1, n))
        x[row] = s / a[row][row]
    return x


def lstsq_qr(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve ``min_x ||A x - b||_2`` for an overdetermined ``m x n`` matrix via Householder QR."""
    m = len(matrix)
    if m == 0 or len(rhs) != m:
        raise ValueError("matrix and rhs must be non-empty and have matching row count.")
    n = len(matrix[0])
    if n == 0:
        return []
    if any(len(row) != n for row in matrix) or m < n:
        raise ValueError("matrix must have uniform width n <= m.")
    r_mat = [list(map(float, row)) for row in matrix]
    qtb = [float(v) for v in rhs]

    for k in range(n):
        norm_x = math.hypot(*(r_mat[i][k] for i in range(k, m)))
        if norm_x < 1e-300:
            raise ValueError("Rank-deficient design matrix in Householder QR.")
        alpha = -math.copysign(norm_x, r_mat[k][k])
        v0 = r_mat[k][k] - alpha
        v_norm2 = v0 * v0 + sum(r_mat[i][k] ** 2 for i in range(k + 1, m))
        if v_norm2 == 0.0:
            continue
        r_mat[k][k] = alpha
        v_tail = [r_mat[i][k] for i in range(k + 1, m)]
        for i in range(k + 1, m):
            r_mat[i][k] = 0.0
        for j in range(k + 1, n):
            dot = v0 * r_mat[k][j] + sum(v_tail[idx] * r_mat[k + 1 + idx][j] for idx in range(m - k - 1))
            scale = 2.0 * dot / v_norm2
            r_mat[k][j] -= scale * v0
            for idx in range(m - k - 1):
                r_mat[k + 1 + idx][j] -= scale * v_tail[idx]
        dot_b = v0 * qtb[k] + sum(v_tail[idx] * qtb[k + 1 + idx] for idx in range(m - k - 1))
        scale_b = 2.0 * dot_b / v_norm2
        qtb[k] -= scale_b * v0
        for idx in range(m - k - 1):
            qtb[k + 1 + idx] -= scale_b * v_tail[idx]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = qtb[i] - sum(r_mat[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / r_mat[i][i]
    return x


def nnls(matrix: Sequence[Sequence[float]], rhs: Sequence[float], *, l2_penalty: float = 0.0) -> list[float]:
    """Solve ``min_{x >= 0} (||A x - b||_2^2 + l2_penalty ||x||_2^2)`` by Lawson-Hanson active-set QR."""
    m = len(matrix)
    if m == 0 or len(rhs) != m:
        raise ValueError("matrix and rhs must have matching non-zero row count.")
    n = len(matrix[0])
    if any(len(row) != n for row in matrix):
        raise ValueError("matrix rows must have uniform length.")
    if l2_penalty < 0.0:
        raise ValueError("l2_penalty must be non-negative.")

    aug_a = [list(map(float, row)) for row in matrix]
    aug_b = [float(v) for v in rhs]
    if l2_penalty > 0.0:
        lam = math.sqrt(l2_penalty)
        for j in range(n):
            reg_row = [0.0] * n
            reg_row[j] = lam
            aug_a.append(reg_row)
            aug_b.append(0.0)

    m_aug = len(aug_a)
    x = [0.0] * n
    passive: list[int] = []
    active_zero = set(range(n))
    scale = max(1.0, max((abs(v) for v in aug_b), default=1.0))
    tol = 1e-12 * scale

    for _ in range(max(30, 5 * n)):
        res = [aug_b[i] - sum(aug_a[i][j] * x[j] for j in passive) for i in range(m_aug)]
        if not active_zero:
            break
        best_j = max(active_zero, key=lambda j: sum(aug_a[i][j] * res[i] for i in range(m_aug)))
        best_w = sum(aug_a[i][best_j] * res[i] for i in range(m_aug))
        if best_w <= tol:
            break
        passive.append(best_j)
        active_zero.remove(best_j)

        while passive:
            sub_a = [[aug_a[i][j] for j in passive] for i in range(m_aug)]
            try:
                if m_aug >= len(passive):
                    z_p = lstsq_qr(sub_a, aug_b)
                else:
                    raise ValueError("underdetermined")
            except ValueError:
                # Tiny ridge fallback if columns in passive become collinear
                k_p = len(passive)
                ata = [[sum(sub_a[i][r] * sub_a[i][c] for i in range(m_aug)) for c in range(k_p)] for r in range(k_p)]
                for r in range(k_p):
                    ata[r][r] = ata[r][r] * (1.0 + 1e-12) + 1e-24
                atb = [sum(sub_a[i][r] * aug_b[i] for i in range(m_aug)) for r in range(k_p)]
                z_p = solve_linear(ata, atb)

            if min(z_p) > 0.0:
                for idx, j in enumerate(passive):
                    x[j] = z_p[idx]
                break

            alpha = min(x[j] / (x[j] - z_p[idx]) for idx, j in enumerate(passive) if z_p[idx] <= 0.0)
            for idx, j in enumerate(passive):
                x[j] += alpha * (z_p[idx] - x[j])
            moved = [j for j in passive if x[j] <= 1e-15 * scale]
            if not moved:
                bad_j = min(passive, key=lambda j: x[j])
                moved = [bad_j]
            for j in moved:
                x[j] = 0.0
                passive.remove(j)
                active_zero.add(j)

    return [max(0.0, v) for v in x]


def polyfit(x: Sequence[float], y: Sequence[float], degree: int) -> list[float]:
    """Least-squares polynomial fit. Returns coefficients ``[c0, c1, ..., c_degree]``."""
    if len(x) != len(y) or len(x) <= degree:
        raise ValueError("Need more data points than the polynomial degree.")
    m = degree + 1
    ata = [[sum(xi ** (i + j) for xi in x) for j in range(m)] for i in range(m)]  # normal equations
    aty = [sum(yi * xi**i for xi, yi in zip(x, y)) for i in range(m)]
    return solve_linear(ata, aty)


def linear_fit(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, float]:
    """Straight-line least squares. Returns ``(slope, intercept, r_squared)``."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Need at least two points.")
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((xi - mx) ** 2 for xi in x)
    if sxx == 0.0:
        raise ValueError("All x values are identical.")
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((yi - slope * xi - intercept) ** 2 for xi, yi in zip(x, y))
    ss_tot = sum((yi - my) ** 2 for yi in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, intercept, r2


def integrate(func: Func, a: float, b: float, n: int = 200) -> float:
    """Composite Simpson's rule on ``[a, b]`` with ``n`` (even) intervals."""
    if n % 2:
        n += 1
    h = (b - a) / n
    s = func(a) + func(b)
    for i in range(1, n):
        s += (4.0 if i % 2 else 2.0) * func(a + i * h)
    return s * h / 3.0


def minimize_scalar(func: Func, lo: float, hi: float, *, tol: float = 1e-10, maxiter: int = 200) -> float:
    """Golden-section search for the minimum of a unimodal ``func`` on ``[lo, hi]``."""
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = func(c), func(d)
    for _ in range(maxiter):
        if abs(hi - lo) <= tol * (abs(c) + abs(d)) + 1e-300:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = func(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = func(d)
    return 0.5 * (lo + hi)
