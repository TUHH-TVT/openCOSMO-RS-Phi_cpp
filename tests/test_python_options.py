import unittest

import openCOSMORS

from python_inputs import property_inputs


class FlashOptionTests(unittest.TestCase):
    def tearDown(self):
        openCOSMORS.initialize()

    def test_independent_optional_keys(self):
        for flash_options in ({}, {"useGivenInitialK": False},
                              {"noTracing": True},
                              {"useGivenInitialK": False, "noTracing": True}):
            with self.subTest(flash_options=flash_options):
                options, parameters, components, _ = property_inputs()
                options["sw_PT_Flash"] = 1
                parameters["parameters_PT_Flash"] = flash_options
                openCOSMORS.initialize()
                openCOSMORS.loadMolecules(options, parameters, components)


if __name__ == "__main__":
    unittest.main()
