import unittest

import numpy as np
import openCOSMORS

from python_inputs import BINARY, TERNARY
from test_python_flash import assert_split, flash_inputs


class FlashFeedTests(unittest.TestCase):
    def tearDown(self):
        openCOSMORS.initialize()

    def test_repeated_flash_and_replacement_feed(self):
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                options, parameters, components, calcs = flash_inputs(BINARY, given_k=True)
                c = calcs[0]
                if explicit:
                    # Phase guesses may differ from the explicitly specified feed.
                    c["concentrations"][:] = [.45, .55]
                else:
                    del c["overall_concentrations"]
                openCOSMORS.initialize()
                openCOSMORS.loadMolecules(options, parameters, components)
                openCOSMORS.loadCalculations(calcs)
                previous = {}
                for pressure in (14000., 14000., 14500., 14500.):
                    c["target_pressure"][:] = pressure
                    openCOSMORS.calculate(parameters, calcs)
                    assert_split(self, c, [.5, .5], pressure)
                    if pressure in previous:
                        np.testing.assert_allclose(c["concentrations"], previous[pressure], atol=1e-7, rtol=0)
                    previous[pressure] = c["concentrations"].copy()
                # A supplied feed can be replaced, or added after an implicit feed.
                feed = np.array([[.55, .45]])
                c["overall_concentrations"] = feed
                openCOSMORS.calculate(parameters, calcs)
                assert_split(self, c, feed[0], 14500.)
                np.testing.assert_array_equal(c["overall_concentrations"], feed)
                feed = c["overall_concentrations"]
                # Mutation through a retained feed reference also affects an index-only call.
                feed[:] = [.5, .5]
                result = openCOSMORS.calculate(parameters, [dict(index=0)])[0]
                assert_split(self, result, feed[0], 14500.)

    def test_explicit_ternary_feed_and_aliased_replacement(self):
        options, parameters, components, calcs = flash_inputs(TERNARY, given_k=True)
        c = calcs[0]
        c["concentrations"][:] = [.31, .38, .31]
        openCOSMORS.initialize()
        openCOSMORS.loadMolecules(options, parameters, components)
        openCOSMORS.loadCalculations(calcs)
        openCOSMORS.calculate(parameters, calcs)
        assert_split(self, c, [.3, .4, .3], 83000.)
        # Reuse the last phase split as a K guess for the changed feed.
        c["partition_coefficients"][:] = c["concentrations"][0] / c["concentrations"][1]
        # An input feed view must not subsequently become fugacity output.
        c["ln_phi"][0] = [.32, .4, .28]
        c["overall_concentrations"] = c["ln_phi"][:1]
        openCOSMORS.calculate(parameters, calcs)
        self.assertFalse(np.shares_memory(c["overall_concentrations"], c["ln_phi"]))
        np.testing.assert_array_equal(c["overall_concentrations"], [[.32, .4, .28]])
        assert_split(self, c, [.32, .4, .28], 83000.)

    def test_feed_view_is_detached_at_load(self):
        options, parameters, components, calcs = flash_inputs(BINARY, given_k=True)
        c = calcs[0]
        c["overall_concentrations"] = c["concentrations"][:1]
        openCOSMORS.initialize()
        openCOSMORS.loadMolecules(options, parameters, components)
        openCOSMORS.loadCalculations(calcs)
        self.assertFalse(np.shares_memory(c["overall_concentrations"], c["concentrations"]))
        for _ in range(2):
            openCOSMORS.calculate(parameters, calcs)
            np.testing.assert_array_equal(c["overall_concentrations"], [[.5, .5]])
            assert_split(self, c, [.5, .5], 14000.)

    def test_rejected_feed_does_not_skip_first_evaluation_setup(self):
        options, parameters, components, calcs = flash_inputs(BINARY, given_k=True)
        openCOSMORS.initialize()
        openCOSMORS.loadMolecules(options, parameters, components)
        openCOSMORS.loadCalculations(calcs)
        calcs[0]["overall_concentrations"] = np.array([[.9, .9]])
        with self.assertRaises(ValueError):
            openCOSMORS.calculate(parameters, calcs)
        calcs[0]["overall_concentrations"] = np.array([[.5, .5]])
        openCOSMORS.calculate(parameters, calcs)
        assert_split(self, calcs[0], [.5, .5], 14000.)


if __name__ == "__main__":
    unittest.main()
