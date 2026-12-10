"""Numerical helpers: bisection, bracket-expanding positive_root and Newton converge to known roots (sqrt 2,
ln 2, Lambert-type equations), Gaussian elimination solves a pivoting-sensitive system, least squares
recovers exact lines and polynomials, Simpson's rule is exact for cubics, and golden-section search finds
a parabola's vertex. Bad inputs (unbracketed roots, singular or non-square matrices) raise."""

import math

import pytest

from polyphys import solvers as sv


def test_bisect():
    assert sv.bisect(lambda x: x * x - 2.0, 0.0, 2.0) == pytest.approx(math.sqrt(2), rel=1e-12)
    assert sv.bisect(lambda x: math.cos(x) - x, 0.0, 1.0) == pytest.approx(0.7390851332151607, rel=1e-12)
    # exact roots at the bracket ends are returned directly
    assert sv.bisect(lambda x: x - 1.0, 1.0, 3.0) == 1.0
    assert sv.bisect(lambda x: x - 3.0, 1.0, 3.0) == 3.0
    with pytest.raises(ValueError, match="not bracketed"):
        sv.bisect(lambda x: x * x + 1.0, -1.0, 1.0)


def test_positive_root():
    assert sv.positive_root(lambda x: math.exp(x) - 2.0) == pytest.approx(math.log(2))
    assert sv.positive_root(lambda x: x**3 - 1e6, guess=1.0) == pytest.approx(100.0)
    assert sv.positive_root(lambda x: x - 1e-5, guess=10.0) == pytest.approx(1e-5)
    assert sv.positive_root(lambda x: x - 1.0, guess=1.0) == 1.0
    with pytest.raises(ValueError):
        sv.positive_root(lambda x: x, guess=0.0)
    with pytest.raises(RuntimeError):
        sv.positive_root(lambda x: x * x + 1.0)


def test_newton():
    assert sv.newton(lambda x: x * x - 2.0, 1.0) == pytest.approx(math.sqrt(2), rel=1e-12)
    assert sv.newton(lambda x: x * x - 2.0, 1.0, dfunc=lambda x: 2 * x) == pytest.approx(math.sqrt(2), rel=1e-12)
    # x e^x = 1: omega constant
    assert sv.newton(lambda x: x * math.exp(x) - 1.0, 0.5) == pytest.approx(0.5671432904097838, rel=1e-12)
    with pytest.raises(RuntimeError):
        sv.newton(lambda x: 1.0, 0.0, dfunc=lambda x: 0.0)


def test_solve_linear():
    a = [[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]]
    assert sv.solve_linear(a, [8.0, -11.0, -3.0]) == pytest.approx([2.0, 3.0, -1.0])
    # zero leading pivot needs row exchange
    assert sv.solve_linear([[0.0, 1.0], [1.0, 0.0]], [3.0, 4.0]) == pytest.approx([4.0, 3.0])
    with pytest.raises(ValueError, match="singular"):
        sv.solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        sv.solve_linear([[1.0, 2.0]], [1.0, 2.0])


def test_linear_fit():
    slope, intercept, r2 = sv.linear_fit([0, 1, 2, 3], [1, 3, 5, 7])
    assert (slope, intercept, r2) == pytest.approx((2.0, 1.0, 1.0))
    _, _, r2_noisy = sv.linear_fit([0, 1, 2, 3, 4], [0.1, 0.9, 2.2, 2.8, 4.1])
    assert 0.95 < r2_noisy < 1.0
    with pytest.raises(ValueError):
        sv.linear_fit([1.0], [1.0])
    with pytest.raises(ValueError):
        sv.linear_fit([1.0, 1.0], [1.0, 2.0])


def test_polyfit():
    xs = [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0]
    ys = [1.5 - 2.0 * x + 0.25 * x**2 for x in xs]
    assert sv.polyfit(xs, ys, 2) == pytest.approx([1.5, -2.0, 0.25])
    with pytest.raises(ValueError):
        sv.polyfit([1.0, 2.0], [1.0, 2.0], 2)


def test_integrate():
    # Simpson's rule is exact for cubics
    assert sv.integrate(lambda x: x**3 - 2 * x + 1, 0.0, 2.0, n=2) == pytest.approx(4.0 - 4.0 + 2.0)
    assert sv.integrate(math.sin, 0.0, math.pi) == pytest.approx(2.0, rel=1e-8)
    # odd n is bumped to even
    assert sv.integrate(lambda x: x * x, 0.0, 3.0, n=3) == pytest.approx(9.0)


def test_minimize_scalar():
    assert sv.minimize_scalar(lambda x: (x - 1.234) ** 2, -10.0, 10.0) == pytest.approx(1.234, abs=1e-6)
    assert sv.minimize_scalar(lambda x: x * math.log(x), 0.01, 2.0) == pytest.approx(1 / math.e, abs=1e-6)


def test_public_api():
    assert set(sv.__all__) == {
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
    }
