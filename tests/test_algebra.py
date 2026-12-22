from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal

import fgbuster.component_model as cm
from fgbuster.algebra import (
    D,
    P,
    P_dBdB,
    W,
    W_dB,
    W_dBdB,
    Wd,
    _mm,
    _mmm,
    _mtm,
    _mtmm,
    _mv,
    _T,
    comp_sep,
    invAtNA,
    logL_dB,
    multi_comp_sep,
)
from fgbuster.mixingmatrix import MixingMatrix

N_FREQ = 6
N_STOKES = 3
PARAMS = [1.54, 20, -3]
DX = 5e-4  # NOTE: this is a bit fine-tuned


def random_invN(rng, n_pixels):
    invN = rng.uniform(size=(n_pixels, N_STOKES, N_FREQ, N_FREQ))
    invN += _T(invN)
    invN += 10 * np.eye(N_FREQ)
    return 10 * invN


@pytest.fixture
def linear(rng):
    """Random mixing matrix without free parameters and noiseless data"""
    A = rng.uniform(size=(N_FREQ, 2))
    s = rng.uniform(size=(10, N_STOKES, 2))
    return SimpleNamespace(A=A, s=s, d=_mv(A, s), invN=random_invN(rng, 10))


@pytest.mark.parametrize('weighted', [False, True])
def test_P_and_D(linear, weighted):
    A = linear.A
    invN = linear.invN[0, 0] if weighted else None
    AtN = _mtm(A, invN) if weighted else A.T
    ref = _mmm(A, np.linalg.inv(_mm(AtN, A)), AtN)
    assert_array_almost_equal(P(A, invN), ref)
    assert_array_almost_equal(D(A, invN), np.eye(N_FREQ) - ref)


@pytest.mark.parametrize('projector', [P, D])
def test_idempotence(linear, projector):
    res = projector(linear.A, linear.invN[0, 0])
    assert_array_almost_equal(res, _mm(res, res))


def test_invAtNA(linear):
    A, invN = linear.A, linear.invN
    assert_array_almost_equal(invAtNA(A), np.linalg.inv(_mtm(A, A)))
    assert_array_almost_equal(invAtNA(A, invN),
                              np.linalg.inv(_mtmm(A, invN, A)))


def test_W_recovers_the_components(linear):
    assert_array_almost_equal(Wd(linear.A, linear.d), linear.s)
    assert_array_almost_equal(_mv(W(linear.A), linear.d), linear.s)


def test_comp_sep_without_parameters(linear):
    res = comp_sep(linear.A, linear.d, None, None, None)
    assert_array_almost_equal(res.s, linear.s)


def test_multi_comp_sep_without_parameters(linear, rng):
    patch_ids = np.arange(linear.d.shape[0]) // 2
    rng.shuffle(patch_ids)
    res = multi_comp_sep(linear.A, linear.d, None, None, None, patch_ids)
    assert_array_almost_equal(res.s, linear.s)


@pytest.fixture
def physical(rng):
    """Mixing matrix of CMB, dust and synchrotron, with its derivatives"""
    nu = np.logspace(1, 2.5, N_FREQ)
    mm = MixingMatrix(cm.CMB(), cm.Dust(200.), cm.Synchrotron(70.))
    return SimpleNamespace(
        A_ev=lambda params: mm.eval(nu, *params),
        A=mm.eval(nu, *PARAMS),
        A_dB=mm.diff(nu, *PARAMS),
        A_dBdB=mm.diff_diff(nu, *PARAMS),
        comp_of_dB=mm.comp_of_dB,
        invN=random_invN(rng, 2),
    )


def displaced(func, *steps):
    """Evaluate *func* after moving parameters by (index, number of DX)"""
    params = list(PARAMS)
    for i, n_steps in steps:
        params[i] += n_steps * DX
    return func(params)


def second_derivative(func, i, j):
    def f(i_step, j_step):
        return displaced(func, (i, i_step), (j, j_step))

    if i == j:
        return (f(1, 0) - 2 * f(0, 0) + f(-1, 0)) / DX**2
    return (f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)) / (4 * DX**2)


@pytest.mark.parametrize('i', range(3))
@pytest.mark.parametrize('weighted', [False, True])
def test_W_dB(physical, weighted, i):
    invN = physical.invN if weighted else None

    def func(params):
        return W(physical.A_ev(params), invN)

    numerical = (displaced(func, (i, 1)) - displaced(func)) / DX
    analytic = W_dB(physical.A, physical.A_dB, physical.comp_of_dB, invN)
    assert_allclose(numerical, analytic[i], rtol=1e-3)


@pytest.mark.parametrize('j', range(3))
@pytest.mark.parametrize('i', range(3))
@pytest.mark.parametrize('func, func_dBdB, weighted, rtol', [
    (P, P_dBdB, False, 0.15),
    (P, P_dBdB, True, 0.3),
    (W, W_dBdB, False, 0.1),
    (W, W_dBdB, True, 0.25),
], ids=['P', 'P_invN', 'W', 'W_invN'])
def test_second_derivatives(physical, func, func_dBdB, weighted, rtol, i, j):
    invN = physical.invN if weighted else None
    if weighted and func is P:
        invN = invN[0, 0]
    numerical = second_derivative(
        lambda params: func(physical.A_ev(params), invN), i, j)
    analytic = func_dBdB(physical.A, physical.A_dB, physical.A_dBdB,
                         physical.comp_of_dB, invN)
    assert_allclose(numerical, analytic[i][j], rtol=rtol)


@pytest.mark.parametrize('with_ids', [False, True])
def test_logL_dB_vanishes_at_the_true_parameters(physical, with_ids, rng):
    d = _mv(physical.A, rng.normal(size=(2, N_STOKES, 3)))
    comp_of_dB = physical.comp_of_dB
    if with_ids:
        comp_of_dB = [(c, np.arange(2)) for c in comp_of_dB]
    res = logL_dB(physical.A, d, physical.invN, physical.A_dB, comp_of_dB)
    assert_allclose(res, 0, atol=1e-6)  # Round-off is up to ~5e-7
