import unittest

import numpy as np
import openCOSMORS

from python_inputs import BINARY, TERNARY, make_inputs


def flash_inputs(names=TERNARY, thermal=False, given_k=False):
    ternary = len(names) == 3
    case = dict(names=names, T=350. if ternary else 308.15,
                P=83000. if ternary else 14000.,
                z=[.3, .4, .3] if ternary else [.5, .5],
                mode="flash", derivative=int(thermal))
    if given_k:
        case["K"] = [1.6, 1.1, .6] if ternary else [1.4, .7]
    return make_inputs(case)


def assert_split(test, c, feed, pressure):
    compositions = np.asarray(c["concentrations"]).reshape(2, len(feed))
    y, x = compositions
    np.testing.assert_allclose(compositions.sum(axis=1), 1., atol=1e-12)
    beta = (np.asarray(feed) - x) @ (y - x) / ((y - x) @ (y - x))
    test.assertGreater(beta, 0.)
    test.assertLess(beta, 1.)
    np.testing.assert_allclose(beta * y + (1. - beta) * x, feed, atol=1e-9, rtol=0)
    np.testing.assert_allclose(c["total_pressure"], pressure, rtol=1e-4)
    log_fugacity_difference = np.log(y) + c["ln_phi"][0] - np.log(x) - c["ln_phi"][1]
    # Retain the existing flash's 1e-3 stopping tolerance.
    test.assertLess(np.max(np.abs(log_fugacity_difference)), 1.1e-3)


class FlashBoundsTests(unittest.TestCase):
    def tearDown(self):
        openCOSMORS.initialize()

    def test_automatic_ternary_flash(self):
        options, parameters, components, calcs = flash_inputs()
        openCOSMORS.initialize()
        openCOSMORS.loadMolecules(options, parameters, components)
        openCOSMORS.loadCalculations(calcs)
        mapped = calcs[0]["concentrations"]
        openCOSMORS.calculate(parameters, calcs)
        assert_split(self, calcs[0], [.3, .4, .3], 83000.)


if __name__ == "__main__":
    unittest.main()
