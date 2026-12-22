import numpy as np
from numpy.testing import assert_allclose

from fgbuster import (
    CMB,
    Dust,
    Synchrotron,
    get_observation,
    get_sky,
    xForecast,
)


def test_d0s0_against_external_run():
    nside = 16
    depth_p = np.array([36.1, 19.6, 20.2, 11.3, 10.3, 8.4, 7.0, 5.8, 4.7, 7.0,
                        5.8, 8.0, 9.1, 11.4, 19.6])
    instrument = {
        'frequency': np.array([40.0, 50.0, 60.0, 68.4, 78.0, 88.5, 100.0,
                               118.9, 140.0, 166.0, 195.0, 234.9, 280.0,
                               337.4, 402.1]),
        'depth_i': depth_p / 1.41,
        'depth_p': depth_p,
    }
    freq_maps = get_observation(instrument, get_sky(nside, 'd0s0'))
    components = [CMB(), Dust(150.), Synchrotron(150.)]

    res = xForecast(components, instrument, freq_maps[:, 1:], 2, 2*nside - 1,
                    1.0, make_figure=False)

    # Reference values from an external xForecast run
    assert_allclose(res.x, [1.54000015, 19.99999402, -3.00000035], rtol=1e-3)
    assert_allclose(np.diag(res.Sigma_inv),
                    [1.07107731e+09, 8.80751745e+05, 8.80649611e+05],
                    rtol=5e-2)
    assert_allclose(res.noise[0], 6.985360419978725e-07, rtol=1e-2)
    r, sigma_r = res.cosmo_params['r']
    assert_allclose(r[0], 0.00100556, rtol=1e-2)
    assert_allclose(sigma_r[0], 0.0003163, rtol=1e-2)
