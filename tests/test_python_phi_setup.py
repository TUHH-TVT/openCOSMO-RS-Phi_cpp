import unittest

import numpy as np
import openCOSMORS

from python_inputs import BINARY, TERNARY, property_inputs


class PhiSetupTests(unittest.TestCase):
    def tearDown(self):
        openCOSMORS.initialize()

    def test_vl_properties_without_equilibrium_switches(self):
        for names in (BINARY, TERNARY):
            with self.subTest(names=names):
                options, parameters, components, calcs = property_inputs(names, "VL")
                openCOSMORS.initialize()
                openCOSMORS.loadMolecules(options, parameters, components)
                openCOSMORS.loadCalculations(calcs)
                # Retain the mapped array even on versions returning a copy.
                concentrations = calcs[0]["concentrations"]
                openCOSMORS.calculate(parameters, calcs)
                self.assertTrue(np.isfinite(calcs[0]["ln_phi"]).all())
                self.assertTrue((calcs[0]["molar_volumes"] > 0).all())
                np.testing.assert_allclose(calcs[0]["total_pressure"], 14000., rtol=1e-4)
                np.testing.assert_allclose(concentrations.sum(axis=1), 1.)

    def test_switches_requiring_pure_subcalculations_still_load(self):
        for switch in ("sw_PT_Flash", "sw_Pdew", "sw_Pbub", "sw_Tdew", "sw_Tbub",
                       "sw_criticalPoint", "sw_criticalPoint_specifiedx",
                       "sw_azeotropicPoint", "sw_excess"):
            with self.subTest(switch=switch):
                options, parameters, components, calcs = property_inputs(calctype="VL")
                options[switch] = 1
                c = calcs[0]
                for key in ("critical_P", "critical_T", "gE", "hE", "cpE", "gM", "hM", "cpM"):
                    c[key] = np.zeros((2, 1))
                c["critical_x"] = np.zeros((2, len(components)))
                openCOSMORS.initialize()
                openCOSMORS.loadMolecules(options, parameters, components)
                openCOSMORS.loadCalculations(calcs)


if __name__ == "__main__":
    unittest.main()
