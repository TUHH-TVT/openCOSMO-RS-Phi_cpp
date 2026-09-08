import copy
import unittest

import numpy as np
import openCOSMORS

from python_inputs import BINARY
from test_python_flash import flash_inputs


def calculate(options, parameters, components, calcs):
    openCOSMORS.initialize()
    openCOSMORS.loadMolecules(options, parameters, components)
    openCOSMORS.loadCalculations(calcs)
    openCOSMORS.calculate(parameters, calcs)


class FlashThermalTests(unittest.TestCase):
    def tearDown(self):
        openCOSMORS.initialize()

    def test_caloric_outputs_match_final_phase_properties(self):
        options, parameters, components, calcs = flash_inputs(BINARY, thermal=True)
        # Two state points, with vapor rows first and liquid rows second.
        c = calcs[0]
        for key, value in c.items():
            if isinstance(value, np.ndarray):
                c[key] = np.repeat(value, 2, axis=0)
        c["concentrations"][:] = [[.5, .5], [.55, .45], [.5, .5], [.55, .45]]
        c["overall_concentrations"][:] = [[.5, .5], [.55, .45]]
        c["target_pressure"][:, 0] = [14000., 14500., 14000., 14500.]
        c["total_pressure"][:] = c["target_pressure"]
        disabled = copy.deepcopy(calcs)
        calculate({**options, "sw_residual_properties": 0}, parameters, components, disabled)
        np.testing.assert_array_equal(disabled[0]["hres"], 0.)
        np.testing.assert_array_equal(disabled[0]["cpres"], 0.)
        calculate(options, parameters, components, calcs)
        for key in ("concentrations", "molar_volumes", "total_pressure", "ln_phi"):
            np.testing.assert_allclose(c[key], disabled[0][key], atol=2e-6, rtol=2e-6)
        self.assertTrue((np.abs(c["hres"]) > 1.).all())
        self.assertTrue((np.abs(c["cpres"]) > .01).all())
        # Independently resolve each final phase at its returned T, P and x.
        # Check volume too, so a comparison cannot silently select another root.
        for row in range(4):
            with self.subTest(row=row):
                prop_options, prop_parameters, files, props = flash_inputs(BINARY, thermal=True)
                prop_options["sw_PT_Flash"] = 0
                p = props[0]
                p["concentrations"][:] = c["concentrations"][row]
                p["temperatures"][:] = c["temperatures"][row]
                p["target_pressure"][:] = c["total_pressure"][row]
                p["total_pressure"][:] = c["total_pressure"][row]
                calculate(prop_options, prop_parameters, files, props)
                phase = 0 if row < 2 else 1
                np.testing.assert_allclose(p["molar_volumes"][phase], c["molar_volumes"][row], rtol=1e-4)
                for key in ("hres", "cpres"):
                    np.testing.assert_allclose(p[key][phase], c[key][row], rtol=2e-4, atol=2e-4)


if __name__ == "__main__":
    unittest.main()
