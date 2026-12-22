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
    _build_bound_inv_logL_and_logL_dB,
    _mm,
    _mmm,
    _mtm,
    _mtmm,
    _mv,
    _T,
    comp_sep,
    invAtNA,
    logL,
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


@pytest.fixture
def high_snr(rng):
    """Data with the signal-to-noise of LiteBIRD: -logL is ~1e10"""
    nu = np.array([40., 60., 90., 140., 200., 280., 400.])
    x = np.array(PARAMS, dtype=float)
    mm = MixingMatrix(cm.CMB(), cm.Dust(150.), cm.Synchrotron(20.))
    A_ev = mm.evaluator(nu)
    d = rng.normal(size=(100, 3)) @ A_ev(x).T * 300
    d += rng.normal(size=d.shape)
    return SimpleNamespace(x=x, d=d, A_ev=A_ev, A_dB_ev=mm.diff_evaluator(nu),
                           comp_of_dB=mm.comp_of_dB)


BOUNDS = [(0.5, 3), (10, 40), (-5, -1)]


@pytest.mark.parametrize('kwargs', [
    {'tol': 1e-2},
    {'method': 'TNC', 'bounds': BOUNDS, 'options': {'disp': True}},
], ids=['BFGS', 'TNC'])
def test_convergence_does_not_depend_on_x0(high_snr, rng, kwargs):
    p = high_snr

    def fit(x0):
        return comp_sep(p.A_ev, p.d, None, p.A_dB_ev, p.comp_of_dB, x0,
                        **kwargs)

    ref = fit(p.x)
    assert_allclose(ref.fun, -logL(p.A_ev(ref.x), p.d), rtol=1e-12)
    n_success = 0
    for _ in range(20):
        res = fit(p.x * rng.uniform(0.7, 1.3, 3))
        pull = (res.x - ref.x) / np.diag(ref.Sigma)**0.5
        assert_allclose(pull, 0, atol=0.05)
        n_success += res.success
    # Round-off can still prevent reaching tol, but only occasionally
    assert n_success >= 16


def test_svd_failure_gives_infinite_cost(high_snr):
    fun, _, _ = _build_bound_inv_logL_and_logL_dB(
        lambda x: np.full((7, 3), np.nan), high_snr.d, None)
    assert fun(high_snr.x) == np.inf


def test_A_dB_ev_can_return_an_array(high_snr):
    p = high_snr

    def full(x):
        return np.array([x[0], *p.x[1:]])

    res = comp_sep(lambda x: p.A_ev(full(x)), p.d, None,
                   lambda x: p.A_dB_ev(full(x))[0], 1, np.array([1.5]),
                   tol=1e-2)
    assert_allclose(res.x, p.x[0], rtol=1e-3)


def test_failed_patches_are_logged(high_snr, caplog):
    p = high_snr
    options = {'maxiter': 1}
    res = multi_comp_sep(p.A_ev, p.d, None, p.A_dB_ev, p.comp_of_dB,
                         np.arange(100) // 50, p.x * 0.9, options=options)
    assert not any(r.success for r in res.patch_res)
    assert 'failure in 2 patches' in caplog.text
    assert options == {'maxiter': 1}  # The input is not modified
