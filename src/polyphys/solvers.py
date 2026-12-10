"""Public numerical helpers for your own polymer-physics calculations.

Examples
--------
>>> from polyphys.solvers import bisect, linear_fit
>>> round(bisect(lambda x: x**2 - 2.0, 0.0, 2.0), 6)
1.414214
>>> slope, intercept, r2 = linear_fit([0, 1, 2, 3], [1, 3, 5, 7])
>>> round(slope, 6), round(intercept, 6), round(r2, 6)
(2.0, 1.0, 1.0)
"""

from ._solvers import (
    bisect,
    integrate,
    linear_fit,
    lstsq_qr,
    minimize_scalar,
    newton,
    nnls,
    polyfit,
    positive_root,
    solve_linear,
)

__all__ = [
    "bisect",
    "integrate",
    "linear_fit",
    "lstsq_qr",
    "minimize_scalar",
    "newton",
    "nnls",
    "polyfit",
    "positive_root",
    "solve_linear",
]
