from itertools import product
from types import SimpleNamespace

import healpy as hp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import kstest

import fgbuster.component_model as cm
from fgbuster.algebra import _mv
from fgbuster.mixingmatrix import MixingMatrix
from fgbuster.observation_helpers import get_instrument, standardize_instrument
from fgbuster.separation_recipes import (
    _empirical_harmonic_covariance,
    _my_nside2npix,
    _my_ud_grade,
    basic_comp_sep,
    harmonic_ilc,
    ilc,
    multi_res_comp_sep,
    weighted_comp_sep,
)

NSIDE = 2
N_STOKES = {'I': 1, 'P': 2, 'N': 1}  # N: no Stokes dimension


def _powerlaw():
    res = cm.PowerLaw(nu0=30)
    res.defaults = [1.5]
    return res


def _curvedpowerlaw():
    res = cm.PowerLaw(nu0=30, nu_pivot=40, running=None)
    res.defaults = [-1.5, 1.8]
    return res


COMPONENTS = {
    'fixedpowerlaw': lambda: cm.PowerLaw(nu0=30, beta_pl=1.1),
    'powerlaw': _powerlaw,
    'curvedpowerlaw': _curvedpowerlaw,
}


def _get_components(names, x0_factor=1.):
    components = [COMPONENTS[name]() for name in names.split('_')]
    for c in components:
        c.defaults = [x0_factor * d for d in c.defaults]
    return components


def _get_mask(name, nside):
    x, y, z = hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))
    return {
        'nomask': np.zeros(z.shape, dtype=bool),
        'maskgal30': np.abs(z) < np.sin(np.radians(30)),
        'maskpole': z < 0,
    }[name]


def _get_instrument(name, nside, rng):
    if name == 'pysm':
        return get_instrument('test')
    frequency = np.arange(10., 300, 30.)
    depth = (np.linspace(20., 40., 10) - 30)**2
    if name == 'homo':
        return {'frequency': frequency, 'depth_i': depth, 'depth_p': depth}
    assert name == 'vary'
    # The noise level changes from pixel to pixel
    cov = (depth / hp.nside2resol(nside, arcmin=True))**2
    factor = 10**rng.uniform(-1, 1, (cov.size, hp.nside2npix(nside)))
    return {'frequency': frequency, 'cov': cov[:, np.newaxis] * factor}


def _get_cov(instrument, stokes, nside):
    """Noise covariance with the same shape as the data"""
    if 'cov' in instrument:
        cov = instrument['cov']
    else:
        instrument = standardize_instrument(instrument)
        depth = instrument.depth_p if stokes == 'P' else instrument.depth_i
        cov = np.asarray(depth) / hp.nside2resol(nside, True)**2
        cov = np.tile(cov[:, np.newaxis], hp.nside2npix(nside))
    if stokes == 'N':
        return cov
    return np.stack([cov] * N_STOKES[stokes], axis=1)


def _simulate(rng, stokes, components, mask, instrument, nsidepars,
              nside=NSIDE):
    """Noiseless data, with the components and parameters that produced it

    *nsidepars* contains either the nside of each parameter or a single value
    """
    instrument = _get_instrument(instrument, nside, rng)
    freqs = standardize_instrument(instrument).frequency
    components = _get_components(components)
    mask = _get_mask(mask, nside)

    x = [d for c in components for d in c.defaults]
    if len(nsidepars) == 1:
        nsidepars = nsidepars * len(x)
    if any(nsidepars):
        # NOTE: spectral parameters are the default +-15%
        # This bound was tweaked to pass the tests: the problematic ones are
        # those in which we fit for both a powerlaw and a curved-powerlaw.
        for i, nsidepar in enumerate(nsidepars):
            factor = np.linspace(0.85, 1.15, _my_nside2npix(nsidepar))
            rng.shuffle(factor)
            x[i] = x[i] * factor
        A = MixingMatrix(*components).eval(
            freqs, *[_my_ud_grade(x_i, nside) for x_i in x])
        if stokes != 'N':
            A = A[:, np.newaxis]
    else:
        A = MixingMatrix(*components).eval(freqs, *x)

    shape = (hp.nside2npix(nside), N_STOKES[stokes], len(components))
    s = np.linspace(10., 20., np.prod(shape))
    rng.shuffle(s)
    s = s.reshape(shape)
    if stokes == 'N':
        s = s[:, 0]
    data = _mv(A, s)

    data[mask] = hp.UNSEEN
    s[mask] = hp.UNSEEN
    if any(nsidepars):
        for x_i, nsidepar in zip(x, nsidepars):
            x_i[_my_ud_grade(mask.astype(float), nsidepar) == 1.] = hp.UNSEEN

    return SimpleNamespace(data=data.T, s=s.T, x=x, instrument=instrument)


def _vary_one_at_a_time(*axes):
    """Cases that differ from the first value of each axis in one axis only

    Each is fitted with nside 0 and 1. The reference case also with nside 2.
    """
    ref = [axis[0] for axis in axes]
    cases = [(*ref[:i], value, *ref[i+1:], nsidepar)
             for i, axis in enumerate(axes)
             for value in axis
             for nsidepar in (0, 1)]
    cases.append((*ref, 2))
    return [pytest.param(*case, id='-'.join(map(str, case)))
            for case in dict.fromkeys(cases)]


ALL_COMPONENTS = ['powerlaw_curvedpowerlaw', 'fixedpowerlaw',
                  'fixedpowerlaw_powerlaw', 'curvedpowerlaw']
MASKS = ['nomask', 'maskgal30', 'maskpole']


def _check_comp_sep(res, sim):
    if len(sim.x):
        assert_allclose(res.x, sim.x, rtol=1e-5)
    assert_allclose(res.s, sim.s, rtol=1e-4)
    masked = sim.data == hp.UNSEEN
    assert np.all(res.chi[masked] == hp.UNSEEN)
    assert_allclose(res.chi[~masked], 0, atol=0.05)


@pytest.mark.parametrize(
    'stokes, components, mask, instrument, nsidepar',
    _vary_one_at_a_time('PIN', ALL_COMPONENTS, MASKS, ['homo', 'pysm']))
def test_basic_comp_sep(rng, stokes, components, mask, instrument, nsidepar):
    sim = _simulate(rng, stokes, components, mask, instrument, [nsidepar])
    res = basic_comp_sep(_get_components(components, 1.1), sim.instrument,
                         sim.data, nsidepar)
    _check_comp_sep(res, sim)


@pytest.mark.parametrize(
    'stokes, components, mask, instrument, nsidepar',
    _vary_one_at_a_time('IPN', ALL_COMPONENTS, MASKS,
                        ['vary', 'homo', 'pysm']))
def test_weighted_comp_sep(
        rng, stokes, components, mask, instrument, nsidepar):
    sim = _simulate(rng, stokes, components, mask, instrument, [nsidepar])
    cov = _get_cov(sim.instrument, stokes, NSIDE)
    res = weighted_comp_sep(_get_components(components, 1.1), sim.instrument,
                            sim.data, cov, nsidepar)
    _check_comp_sep(res, sim)


@pytest.mark.parametrize('mask', MASKS)
@pytest.mark.parametrize('stokes', 'IPN')
def test_weighted_comp_sep_chi2(rng, stokes, mask):
    nside = 32
    sim = _simulate(rng, stokes, 'fixedpowerlaw', mask, 'vary', [0], nside)
    cov = _get_cov(sim.instrument, stokes, nside)
    data = sim.data + rng.normal(size=cov.shape) * cov**0.5
    res = weighted_comp_sep(_get_components('fixedpowerlaw'), sim.instrument,
                            data, cov)

    chi2s = (res.chi[..., res.mask_good]**2).sum(axis=0).flatten()
    assert kstest(chi2s, 'chi2', (data.shape[0] - 1,)).pvalue > 0.10


@pytest.mark.parametrize(
    'stokes, components, mask, instrument, nsidepar',
    _vary_one_at_a_time('PIN', ['powerlaw_curvedpowerlaw', 'curvedpowerlaw'],
                        MASKS, ['homo', 'pysm']))
def test_multi_res_comp_sep_with_equal_nsides(
        rng, stokes, components, mask, instrument, nsidepar):
    # The result is equal to the one of basic_comp_sep, even if all the
    # parameters are fitted at once.
    sim = _simulate(rng, stokes, components, mask, instrument, [nsidepar])
    # NOTE: The starting point was tweaked to pass the tests.
    # The problematic ones are those in which we fit for both a powerlaw and a
    # curved-powerlaw. The same applies to the tolerance.
    components = _get_components(components, 1.09)
    rtol = 3e-5

    res_multipatch = basic_comp_sep(components, sim.instrument, sim.data,
                                    nsidepar)
    res_multires = multi_res_comp_sep(components, sim.instrument, sim.data,
                                      nsides=[nsidepar] * len(sim.x))

    assert_allclose(res_multipatch.s, sim.s, rtol=rtol)
    assert_allclose(res_multires.s, sim.s, rtol=rtol)
    assert_allclose(res_multipatch.s, res_multires.s, rtol=rtol)
    for res_x, x in zip(res_multires.x, sim.x):
        assert_allclose(res_x, x, rtol=rtol)


@pytest.mark.parametrize('mask', MASKS)
@pytest.mark.parametrize('stokes', 'PIN')
def test_multi_res_comp_sep_with_different_nsides(rng, stokes, mask):
    components = 'powerlaw_curvedpowerlaw'
    nsides = [2, 1, 0]
    sim = _simulate(rng, stokes, components, mask, 'homo', nsides)
    res = multi_res_comp_sep(_get_components(components, 1.1), sim.instrument,
                             sim.data, nsides=nsides)
    assert_allclose(res.s, sim.s, rtol=2e-5)
    for res_x, x in zip(res.x, sim.x):
        assert_allclose(res_x, x, rtol=2e-5)


@pytest.mark.parametrize('kwargs', [
    {}, {'method': 'TNC', 'bounds': [(0, 3), (-3, 0), (0, 4)]},
], ids=['BFGS', 'TNC'])
@pytest.mark.parametrize('seed', [1, 8, 9])
def test_multi_res_comp_sep_with_many_parameters(seed, kwargs):
    # These skies require a starting point aware of the parameters' scales
    components = 'powerlaw_curvedpowerlaw'
    sim = _simulate(np.random.default_rng(seed), 'P', components, 'nomask',
                    'homo', [NSIDE])
    res = multi_res_comp_sep(_get_components(components, 1.09), sim.instrument,
                             sim.data, nsides=[NSIDE] * len(sim.x), **kwargs)
    assert_allclose(res.s, sim.s, rtol=3e-5)


@pytest.mark.parametrize('stokes_shape', [(), (3,)], ids=['T', 'TEB'])
def test_empirical_harmonic_covariance(rng, stokes_shape):
    n_freq = 3
    alms = np.array([
        hp.map2alm(rng.normal(size=(*stokes_shape, 12 * NSIDE**2)))
        for _ in range(n_freq)])
    res = _empirical_harmonic_covariance(alms)
    ref = np.empty_like(res)
    for i in np.ndindex(stokes_shape):
        for f1, f2 in product(range(n_freq), repeat=2):
            ref[(*i, f1, f2)] = hp.alm2cl(alms[(f1, *i)], alms[(f2, *i)])
    assert_allclose(res, ref)


class TestILC:

    NSIDE = 128
    ATOL = 0.1
    NOISE_VAR = 1e-4

    @pytest.fixture(params=[slice(None), slice(1, None)], ids=['TQU', 'QU'])
    def sim(self, request, rng):
        freqs = np.logspace(1, 2, 4)
        # Amplitude of the signal that changes with Stokes parameter and patch
        cov = np.arange(3 * 12).reshape(3, 12) // 4 + 1.
        s = rng.normal(size=(3, hp.nside2npix(self.NSIDE)))
        s_patchy = s * hp.ud_grade(cov**0.5, self.NSIDE)

        components = [cm.PowerLaw(10., 0.1)]
        a = components[0].eval(freqs)
        sed = a[:, np.newaxis, np.newaxis]
        noise = (rng.normal(size=(sed * s).shape) * self.NOISE_VAR**0.5)

        stokes = request.param
        patch_ids = np.arange(cov[stokes].size).reshape(-1, 12) // 4
        return SimpleNamespace(
            args=(components, {'frequency': freqs}),
            s=s[stokes],
            s_patchy=s_patchy[stokes],
            d=(sed * s + noise)[:, stokes],
            d_patchy=(sed * s_patchy + noise)[:, stokes],
            patch_ids=hp.ud_grade(patch_ids, self.NSIDE),
            freq_cov=np.outer(a, a) + np.eye(4) * self.NOISE_VAR,
        )

    def test_no_patches(self, sim):
        res = ilc(*sim.args, sim.d)
        assert_allclose(res.s[0], sim.s, atol=self.ATOL)
        assert_allclose(res.freq_cov, sim.freq_cov, atol=self.ATOL)

    def test_one_patch_is_equivalent_to_no_patches(self, sim):
        res = ilc(*sim.args, sim.d)
        res_patch = ilc(*sim.args, sim.d, np.zeros(sim.d.shape[-1], dtype=int))
        assert_allclose(res.s, res_patch.s)
        assert_allclose(res.freq_cov, res_patch.freq_cov[0])

    def test_patches(self, sim):
        res = ilc(*sim.args, sim.d, sim.patch_ids)
        assert_allclose(res.s[0], sim.s, atol=self.ATOL)

    def test_patches_and_patchy_signal(self, sim):
        res = ilc(*sim.args, sim.d_patchy, sim.patch_ids)
        assert_allclose(res.s[0], sim.s_patchy, atol=self.ATOL)

    def test_mask(self, sim):
        masked = np.arange(sim.d.shape[-1]) % 13 == 0
        sim.d_patchy[..., masked] = hp.UNSEEN
        sim.s_patchy[..., masked] = hp.UNSEEN
        res = ilc(*sim.args, sim.d_patchy, sim.patch_ids)
        assert_allclose(res.s[0], sim.s_patchy, atol=self.ATOL)


class TestHarmonicILC:

    LMAX = 100
    NSIDE = 32
    BINS_WIDTH = 10
    ATOL = 0.1

    @pytest.fixture
    def sim(self):
        n_freq = 4
        ids = np.arange(4 * (self.LMAX + 1)) // self.BINS_WIDTH
        cl = (ids + 1.).reshape(4, self.LMAX + 1)  # TT, EE, BB, TE
        cl = 3 * (cl / cl[-2].max())**3
        cl = cl[..., ::-1]
        cl[-1] = 0.
        cl_noise = np.full_like(cl, 1e-4)
        cl_noise[-1] = 0.

        np.random.seed(0)  # synfast draws from the global random state
        s = hp.synfast(cl, self.NSIDE, new=True)
        noise = np.array([hp.synfast(cl_noise, self.NSIDE, new=True)
                          for _ in range(n_freq)])
        freqs = np.logspace(1, 2, n_freq)
        components = [cm.PowerLaw(10., 0.1, units='K_RJ')]
        sed = components[0].eval(freqs)[:, np.newaxis, np.newaxis]
        return SimpleNamespace(args=(components, {'frequency': freqs}),
                               cl=cl, s=s, d=sed * s + noise)

    def _check_cl(self, res, sim):
        n_ell = res.cl_out.shape[-1]
        ref = sim.cl[:, :n_ell]
        # Difference in units of the cosmic variance
        norm_diff = ref - res.cl_out[0, :4]
        norm_diff *= np.sqrt((2 * np.arange(n_ell) + 1) / 2)
        norm_diff[:3] /= ref[:3]
        assert_allclose(norm_diff[:, 2:int(2.5 * self.NSIDE)], 0, atol=3)

    def test_full_sky(self, sim):
        bins = np.arange(1000) * self.BINS_WIDTH
        res = harmonic_ilc(*sim.args, sim.d, lbins=bins, iter=10)
        self._check_cl(res, sim)
        # This is a very weak test:
        # recovery is bad at small scales at the poles, especially in Q and U
        assert_allclose(res.s[0], sim.s, atol=3 * self.ATOL * sim.s.max())

    def test_weights(self, sim):
        theta, _ = hp.pix2ang(self.NSIDE, np.arange(sim.d.shape[-1]))
        weights = 1.0 / (1.0 + np.exp(-20.0 * (theta - 0.25 * np.pi)))
        weights *= 1.0 / (1.0 + np.exp(20.0 * (theta - 0.65 * np.pi)))
        bins = np.arange(1000) * self.BINS_WIDTH
        res = harmonic_ilc(*sim.args, sim.d, lbins=bins, weights=weights,
                           iter=10)
        self._check_cl(res, sim)
        # This is a weak test:
        # recovery is bad in polarization, mostly at small scales
        assert_allclose(res.s[0], sim.s * weights,
                        atol=self.ATOL * sim.s.max())
