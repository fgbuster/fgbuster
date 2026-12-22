import numpy as np
import pysm3.units as u
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal

from fgbuster.component_model import AnalyticComponent, Dust, trapezoid
from fgbuster.observation_helpers import _jysr2rj, get_sky


def test_fixed_and_free_parameters_are_equivalent():
    freqs = np.array([50, 100, 300])
    temp = 19.6
    beta_d = 1.7
    ref = Dust(150.).eval(freqs, beta_d, temp)
    assert_array_almost_equal(
        Dust(150., beta_d=beta_d).eval(freqs, temp), ref)
    assert_array_almost_equal(
        Dust(150., temp=temp).eval(freqs, beta_d), ref)
    assert_array_almost_equal(
        Dust(150., temp=temp, beta_d=beta_d).eval(freqs), ref)


def _integrate(sed, nu):
    """Evaluate *sed* at the frequencies or integrate it over the bandpasses"""
    if isinstance(nu, np.ndarray):
        return sed(nu)
    return np.stack([trapezoid(sed(band_nu) * weight, band_nu * 1e9)
                     for band_nu, weight in nu], axis=-1)


def _add_freq_dimension(param):
    return param[..., np.newaxis] if isinstance(param, np.ndarray) else param


CENTERS = np.arange(1, 4) * 10


@pytest.fixture(params=['centers', 'bandpass'])
def nu(request, rng):
    if request.param == 'centers':
        return CENTERS
    return tuple((center * np.linspace(0.9, 1.1, 11),
                  rng.uniform(0.5, 1.5, 11)) for center in CENTERS)


@pytest.mark.parametrize('param0', [
    pytest.param(2., id='float'),
    pytest.param(np.array([2.]), id='scal'),
    pytest.param(np.arange(2, 7), id='vec'),
    pytest.param(np.arange(2, 7)[:, np.newaxis], id='vecbcast'),
])
@pytest.mark.parametrize('param1', [
    pytest.param(1.5, id='float'),
    pytest.param(np.array([1.5]), id='scal'),
    pytest.param(np.linspace(1.5, 2., 5), id='vec'),
    pytest.param(np.linspace(1.5, 2., 5)[:, np.newaxis, np.newaxis],
                 id='vecbcast'),
])
class TestAnalyticComponent:

    comp = AnalyticComponent('nu * param0 + nu**param1 + hundred', hundred=100)

    def test_eval(self, nu, param0, param1):
        p0, p1 = map(_add_freq_dimension, (param0, param1))
        ref = _integrate(lambda nu: nu * p0 + nu**p1 + 100., nu)
        assert_allclose(self.comp.eval(nu, param0, param1), ref)

    def test_diff(self, nu, param0, param1):
        p1 = _add_freq_dimension(param1)
        diff0, diff1 = self.comp.diff(nu, param0, param1)
        # NOTE: the first derivative does not depend on the parameters
        ref0 = _integrate(lambda nu: nu, nu)
        assert_allclose(diff0, np.broadcast_to(ref0, np.shape(diff0)))
        assert_allclose(diff1, _integrate(lambda nu: nu**p1 * np.log(nu), nu))


def test_bandpass_integration_against_pysm():
    n_samples = 10
    sky = get_sky(2, 'd1')
    freqs = np.linspace(80, 120, n_samples)
    weights = np.ones(n_samples)
    pysm_map = sky.get_emission(freqs * u.GHz, weights)[1].value  # Select Q

    weights = weights / _jysr2rj(freqs)
    weights /= trapezoid(weights, freqs * 1e9)
    dust = sky.components[0]
    fgb_map = Dust(dust.freq_ref_P.value, units='uK_RJ').eval(
        [(freqs, weights)], dust.mbb_index.value, dust.mbb_temperature.value)
    fgb_map = fgb_map[..., 0] * dust.Q_ref.value
    assert_allclose(pysm_map, fgb_map, rtol=1e-6)
