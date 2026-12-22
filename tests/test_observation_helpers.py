import numpy as np
import pytest
from numpy.testing import assert_allclose

from fgbuster.component_model import CMB, Dust, trapezoid
from fgbuster.mixingmatrix import MixingMatrix
from fgbuster.observation_helpers import standardize_instrument
from fgbuster.separation_recipes import weighted_comp_sep


def _bandpasses(*n_samples):
    res = []
    for center, n in zip((30, 90, 150), n_samples):
        nu = np.linspace(0.8, 1.2, n) * center
        res.append((nu, np.ones(n) / trapezoid(np.ones(n), nu * 1e9)))
    return res


def test_delta_frequencies():
    instrument = standardize_instrument(
        {'frequency': [30, 90], 'depth_p': [10, 5]})
    assert instrument.frequency.dtype == np.float64
    assert_allclose(instrument.frequency, [30., 90.])
    assert_allclose(instrument.depth_p, [10., 5.])


@pytest.mark.parametrize('n_samples', [(11, 11, 11), (11, 21, 31)],
                         ids=['same_size', 'different_sizes'])
def test_bandpasses(n_samples):
    bandpasses = _bandpasses(*n_samples)
    std_bandpasses = standardize_instrument(
        {'frequency': bandpasses}).frequency
    assert len(std_bandpasses) == 3
    for band, std_band in zip(bandpasses, std_bandpasses):
        for ref, res in zip(band, std_band):
            assert_allclose(np.asarray(res, dtype=float), ref)


def test_mixing_matrix_with_bandpasses_of_different_sizes():
    bandpasses = _bandpasses(11, 21, 31)
    std_bandpasses = standardize_instrument(
        {'frequency': bandpasses}).frequency
    mm = MixingMatrix(CMB(), Dust(150.))
    ref = [mm.eval([band], 1.54, 20.)[0] for band in bandpasses]
    assert_allclose(mm.eval(std_bandpasses, 1.54, 20.), ref)


def test_weighted_comp_sep_with_bandpasses_of_different_sizes(rng):
    bandpasses = _bandpasses(11, 21, 31)
    components = [CMB(), Dust(150., temp=20.)]
    A = MixingMatrix(*components).eval(bandpasses, 1.6)
    data = A @ rng.normal(size=(2, 100))
    res = weighted_comp_sep(components, {'frequency': bandpasses}, data,
                            np.ones_like(data))
    assert_allclose(res.x, [1.6], rtol=1e-5)
