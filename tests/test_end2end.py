import healpy as hp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import kstest

import fgbuster.component_model as cm
from fgbuster.observation_helpers import (
    _cmb2rj,
    _rj2cmb,
    get_instrument,
    get_noise_realization,
    get_observation,
    get_sky,
)
from fgbuster.separation_recipes import basic_comp_sep


@pytest.fixture
def instrument():
    res = get_instrument('LiteBIRD')
    if not hasattr(res, 'depth_i'):
        res['depth_i'] = res.depth_p / np.sqrt(2)
    return res


class TestNoiseless:

    @pytest.fixture
    def freq_maps(self, instrument):
        return get_observation(instrument, get_sky(16, 'c1d0s0f1'))

    @pytest.fixture
    def components(self):
        freefree = cm.PowerLaw(100.)
        freefree.defaults = [-2.14]  # Otherwise it is the same as Synchrotron
        return [cm.CMB(), cm.Dust(200.), cm.Synchrotron(100.), freefree]

    @staticmethod
    def _fit(components, instrument, freq_maps, **kwargs):
        """Start slightly off the input parameters, which are also returned"""
        x = [d for c in components for d in c.defaults]
        for c in components:
            c.defaults = [0.99 * d for d in c.defaults]
        return basic_comp_sep(components, instrument, freq_maps, **kwargs), x

    def test_temperature(self, components, instrument, freq_maps):
        res, x = self._fit(components, instrument, freq_maps[:, :1], tol=1e-12)
        assert_allclose(res.x, x, rtol=1e-4)
        assert_allclose(res.chi, 0, atol=0.07)

    def test_polarization(self, components, instrument, freq_maps):
        # Free-free is not polarized
        res, x = self._fit(components[:-1], instrument, freq_maps[:, 1:])
        assert_allclose(res.x, x, rtol=1e-5)
        assert_allclose(res.chi, 0, atol=0.01)


@pytest.mark.parametrize('units, nside, factor', [
    ('K_RJ', 8, 1.),
    ('K_CMB', 4, _cmb2rj(10.) * _rj2cmb(100.)),
])
def test_dependence_on_nu0(instrument, units, nside, factor):
    freq_maps = get_observation(instrument, get_sky(nside, 'c1s0'), unit=units)
    res10, res100 = (
        basic_comp_sep([cm.CMB(units=units), cm.Synchrotron(nu0, units=units)],
                       instrument, freq_maps)
        for nu0 in (10., 100.))
    assert_allclose(res100.Sigma, res10.Sigma)
    assert_allclose(res100.x, res10.x)
    assert_allclose(res100.s[0], res10.s[0], atol=1e-7)
    assert_allclose(res100.s[1], res10.s[1] * 10**res10.x[0] * factor)


def _single_spectrum_maps(instrument, model, snr, rng):
    """Noisy temperature maps with the same signal in all the pixels"""
    nside = 8
    signal = get_observation(instrument, get_sky(nside, model))[:, 0, 0]
    noise = get_noise_realization(nside, instrument, rng=rng)[:, 0]
    signal /= np.linalg.norm(signal)
    return signal[:, np.newaxis] * np.std(signal @ noise) * snr + noise


@pytest.mark.parametrize('model, component, snr', [
    ('s0', cm.Synchrotron(100.), 20),
    ('d0', cm.Dust(100., temp=20.), 10),
], ids=['synchrotron', 'dust'])
def test_Sigma_one_parameter(instrument, model, component, snr, rng):
    maps = _single_spectrum_maps(instrument, model, snr, rng)
    res = basic_comp_sep([component], instrument, maps,
                         nside=hp.get_nside(maps))
    white = (res.x[0] - component.defaults[0]) / res.Sigma[0, 0]**0.5
    assert kstest(white, 'norm').pvalue > 0.01


@pytest.mark.parametrize('model, components', [
    ('d0', [cm.Dust(150.)]),
    ('d0s0', [cm.Dust(150., temp=20.), cm.Synchrotron(150.)]),
], ids=['dust', 'dust_synchrotron'])
def test_Sigma_two_parameters(instrument, model, components, rng):
    maps = _single_spectrum_maps(instrument, model, snr=10000, rng=rng)
    nside = hp.get_nside(maps)
    res = basic_comp_sep(components, instrument, maps, nside=nside)
    diff = res.x.T - [d for c in components for d in c.defaults]
    assert_allclose(diff.T @ diff / len(diff), res.Sigma.T[0], rtol=1./nside)


def test_chi(instrument, rng):
    nside = 64
    components = [cm.Dust(150., beta_d=1.54, temp=20.),
                  cm.Synchrotron(150., -3.)]
    freq_maps = get_observation(instrument, get_sky(nside, 'd0s0'))
    noise_maps = get_noise_realization(nside, instrument, rng=rng)

    res = basic_comp_sep(components, instrument, freq_maps)
    snr = res.s / np.einsum('scc->cs', res.invAtNA)[..., np.newaxis]
    mask_snr = snr.max(axis=(0, 1)) < 1e6
    assert_allclose(res.chi[..., mask_snr], 0, atol=1e-3)

    res = basic_comp_sep(components, instrument, freq_maps + noise_maps)
    dof = (freq_maps.size - res.s.size) * mask_snr.mean()
    assert_allclose((res.chi[..., mask_snr]**2).sum(), dof, atol=3*dof**0.5)
