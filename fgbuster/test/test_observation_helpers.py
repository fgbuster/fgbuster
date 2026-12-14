import unittest

import numpy as np
from numpy.testing import assert_allclose

from fgbuster.component_model import Dust
from fgbuster.mixingmatrix import MixingMatrix
from fgbuster.observation_helpers import standardize_instrument
from fgbuster.separation_recipes import weighted_comp_sep
from fgbuster.component_model import CMB


def _bandpass(center, n_samples):
    nu = np.linspace(0.8, 1.2, n_samples) * center
    weight = np.ones(n_samples) / np.trapezoid(np.ones(n_samples), nu * 1e9)
    return nu, weight


class TestStandardizeInstrument(unittest.TestCase):

    def test_delta_frequencies(self):
        std_instr = standardize_instrument(
            {'frequency': [30, 90], 'depth_p': [10, 5]})
        self.assertEqual(std_instr.frequency.dtype, np.float64)
        assert_allclose(std_instr.frequency, [30., 90.])
        assert_allclose(std_instr.depth_p, [10., 5.])

    def test_bandpasses_same_size(self):
        bandpasses = [_bandpass(c, 11) for c in (30, 90, 150)]
        std_instr = standardize_instrument({'frequency': bandpasses})
        self.assertEqual(len(std_instr.frequency), 3)
        for (nu, weight), (std_nu, std_weight) in zip(
                bandpasses, std_instr.frequency):
            assert_allclose(std_nu, nu)
            assert_allclose(std_weight, weight)

    def test_bandpasses_different_sizes(self):
        bandpasses = [_bandpass(c, n) for c, n in ((30, 11), (90, 21), (150, 31))]
        std_instr = standardize_instrument({'frequency': bandpasses})
        self.assertEqual(len(std_instr.frequency), 3)
        for (nu, weight), (std_nu, std_weight) in zip(
                bandpasses, std_instr.frequency):
            assert_allclose(np.asarray(std_nu, dtype=float), nu)
            assert_allclose(np.asarray(std_weight, dtype=float), weight)

        # The mixing matrix matches the band-by-band integration
        components = [CMB(), Dust(150.)]
        A = MixingMatrix(*components).eval(std_instr.frequency, 1.54, 20.)
        for i, band in enumerate(bandpasses):
            assert_allclose(
                A[i], MixingMatrix(*components).eval([band], 1.54, 20.)[0])

    def test_weighted_comp_sep_bandpasses_different_sizes(self):
        bandpasses = [_bandpass(c, n) for c, n in ((30, 11), (90, 21), (150, 31))]
        components = [CMB(), Dust(150., temp=20.)]
        A = MixingMatrix(*components).eval(bandpasses, 1.6)
        rng = np.random.default_rng(0)
        data = np.einsum('fc,cp->fp', A, rng.normal(size=(2, 100)))
        res = weighted_comp_sep(components, {'frequency': bandpasses}, data,
                                np.ones_like(data))
        assert_allclose(res.x, [1.6], rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
