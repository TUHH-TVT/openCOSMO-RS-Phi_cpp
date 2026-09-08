import copy
import unittest

import numpy as np
import openCOSMORS

from python_inputs import BINARY, TERNARY, property_inputs


def evaluate(options, parameters, components, calcs):
    openCOSMORS.initialize()
    openCOSMORS.loadMolecules(options, parameters, components)
    openCOSMORS.loadCalculations(calcs)
    mapped = calcs[0]["concentrations"]
    openCOSMORS.calculate(parameters, calcs)
    calcs[0]["concentrations"] = mapped
    return calcs[0]["ln_phi"].copy()


class CalculationReloadTests(unittest.TestCase):
    def tearDown(self):
        openCOSMORS.initialize()

    def test_reload_calculations_after_evaluation(self):
        options, parameters, components, calcs = property_inputs()
        new = copy.deepcopy(calcs)
        new[0]["concentrations"][:] = [[.2, .8], [.4, .6]]
        new[0]["temperatures"][:] = [315., 320.]
        expected = evaluate(options, parameters, components, copy.deepcopy(new))
        evaluate(options, parameters, components, calcs)
        mapped = new[0]["concentrations"]
        openCOSMORS.loadCalculations(new, True)
        openCOSMORS.calculate(parameters, new)
        self.assertTrue(np.isfinite(new[0]["ln_phi"]).all())
        np.testing.assert_allclose(new[0]["ln_phi"], expected, atol=2e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
