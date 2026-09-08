"""Python-buffer regressions, each isolated from native crashes in a subprocess.

Build the Python module, then run with its directory on PYTHONPATH:
    PYTHONPATH=build python tests/test_python_buffer_ownership.py

Requires NumPy; molecular inputs and settings come from the bundled examples.
Normalized arrays installed in the calculation dictionary are authoritative:
incompatible dtype/stride/read-only inputs can be replaced by writable C-order
float64 arrays. Existing compatible arrays retain their identity and shape.
"""
import ast
import copy
import gc
import os
from pathlib import Path
import subprocess
import sys
import unittest
import weakref

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAMMA_KEYS = (
    "ln_gamma_x_SR_combinatorial_calc",
    "ln_gamma_x_SR_residual_calc",
    "ln_gamma_x_SR_calc",
)
PURE_PARAMETERS = [
    [153.60645445740928, 1.0336287205332177, 4.423459633632872, 16.979264160185735],
    [182.0802815397086, 0.970174606987601, 4.236619184631015, 18.484240761367914],
]


def inputs(phi=False, rows=2):
    tree = ast.parse((ROOT / "bindings/run_phi_mixture.py").read_text(encoding="utf-8-sig"))
    settings = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("options", "parameters"):
                settings[target.id] = ast.literal_eval(node.value)
    options, parameters = settings["options"], settings["parameters"]
    options["sw_phi"] = int(phi)
    parameters["pure_component_parameters"] = np.array(PURE_PARAMETERS)
    components = [str(ROOT / "bindings" / (name + ".orcacosmo"))
                  for name in ("cyclohexane", "methylcyclohexane")]
    x = np.linspace(.2, .4, rows)
    calculation = dict(
        index=0, component_indices=[0, 1],
        concentrations=np.column_stack((x, 1-x)),
        temperatures=np.full(rows, 308.15),
        reference_state_types=np.full(rows, 5 if phi else 3, dtype=np.int64),
        reference_state_concentrations=np.zeros((rows, 0)),
    )
    for key in GAMMA_KEYS:
        calculation[key] = np.zeros((rows, 2 + int(phi)))
    if phi:
        calculation["type"] = "LL"  # Property-only path, independent of the VL setup fix.
        for key in ("molar_volumes", "attractive_pressure", "repulsive_pressure", "hres", "cpres"):
            calculation[key] = np.zeros((rows, 1))
        for key in ("total_pressure", "target_pressure"):
            calculation[key] = np.full((rows, 1), 14000.)
        for key in ("ln_phi", "ln_phi_attractive", "ln_phi_repulsive"):
            calculation[key] = np.zeros((rows, 2))
    return options, parameters, components, [calculation]


def load(api, options, parameters, components, calculations):
    api.initialize()
    api.loadMolecules(options, parameters, components)
    api.loadCalculations(calculations)


def owned_conversions(api):
    options, parameters, components, calculations = inputs(phi=True)
    parameters["pure_component_parameters"] = PURE_PARAMETERS
    c = calculations[0]
    c["concentrations"] = np.asfortranarray(c["concentrations"].astype(np.float32))
    c["ln_phi"] = np.zeros((2, 2), dtype=np.float32)
    c["ln_phi"].flags.writeable = False
    load(api, options, parameters, components, calculations)
    assert parameters["pure_component_parameters"].dtype == np.float64
    assert c["reference_state_types"].dtype == np.int32
    refs = [weakref.ref(parameters.pop("pure_component_parameters")),
            weakref.ref(c["concentrations"]), weakref.ref(c["ln_phi"])]
    pointer = c["concentrations"].ctypes.data
    for key in ("concentrations", "ln_phi"):
        assert c[key].dtype == np.float64 and c[key].flags.c_contiguous and c[key].flags.writeable
    del c, calculations
    gc.collect()
    assert all(ref() is not None for ref in refs)
    result = api.calculate(parameters, [dict(index=0)])
    assert result[0]["concentrations"].shape == (2, 2)
    assert result[0]["concentrations"].ctypes.data == pointer
    assert np.isfinite(result[0]["ln_phi"]).all()
    del result
    api.initialize()
    gc.collect()
    assert all(ref() is None for ref in refs)


def multiple_calculations_and_subset(api):
    options, parameters, components, calculations = inputs(rows=3)
    for index in (1, 2):
        c = copy.deepcopy(calculations[0])
        c["index"] = index
        c["temperatures"] += index * 10
        c["concentrations"] = np.roll(c["concentrations"], index, axis=0).copy()
        calculations.append(c)
    load(api, options, parameters, components, calculations)
    api.calculate(parameters, calculations)
    expected = [c["ln_gamma_x_SR_calc"].copy() for c in calculations]
    refs = [weakref.ref(c["concentrations"]) for c in calculations]
    del c, calculations
    gc.collect()
    result = api.calculate(parameters, [dict(index=2), dict(index=0)])
    for c, index in zip(result, (2, 0)):
        assert c["concentrations"] is refs[index]()
        assert c["concentrations"].shape == (3, 2)
        np.testing.assert_allclose(c["ln_gamma_x_SR_calc"], expected[index], atol=2e-6, rtol=0)


def calculation_reload_releases_buffers(api):
    options, parameters, components, calculations = inputs()
    load(api, options, parameters, components, calculations)
    old = weakref.ref(calculations[0]["concentrations"])
    del calculations
    gc.collect()
    assert old() is not None
    replacement = inputs()[3]
    replacement[0]["concentrations"] = np.array([[.6, .4], [.8, .2]])
    api.loadCalculations(replacement, True)
    gc.collect()
    assert old() is None
    current = weakref.ref(replacement[0]["concentrations"])
    del replacement
    gc.collect()
    assert current() is not None
    api.initialize()
    gc.collect()
    assert current() is None


def unmanaged_arrays_remain_caller_owned(api):
    options, parameters, components, calculations = inputs()
    c = calculations[0]
    c["caller_metadata"] = np.array([1.])
    old_metadata = weakref.ref(c["caller_metadata"])
    load(api, options, parameters, components, calculations)
    replacement = np.array([2.])
    c["caller_metadata"] = replacement
    gc.collect()
    assert old_metadata() is None
    api.calculate(parameters, calculations)
    assert c["caller_metadata"] is replacement


def converted_concentration_reload(api):
    options, parameters, components, calculations = inputs()
    load(api, options, parameters, components, calculations)
    c = api.calculate(parameters, calculations)[0]
    original = c["concentrations"]
    old_gamma = c["ln_gamma_x_SR_calc"].copy()
    expected = np.asfortranarray(np.array([[.6, .4], [.8, .2]], dtype=np.float32))
    c["concentrations"] = expected
    api.calculate(parameters, calculations, True)
    assert c["concentrations"] is original
    np.testing.assert_array_equal(c["concentrations"], expected.astype(np.float64))
    updated = c["ln_gamma_x_SR_calc"].copy()
    assert np.isfinite(updated).all() and np.max(abs(updated-old_gamma)) > 1e-5
    fresh = copy.deepcopy(calculations)
    load(api, options, parameters, components, fresh)
    api.calculate(parameters, fresh)
    # The existing segment solver stops at 1e-6; warm and cold molecule
    # sums can differ by several times that tolerance.
    np.testing.assert_allclose(fresh[0]["ln_gamma_x_SR_calc"], updated, atol=5e-6, rtol=0)


def reference_modes_and_reload(api):
    for reference_type in (0, 1, 2, 3, 4):
        options, parameters, components, calculations = inputs()
        c = calculations[0]
        c["reference_state_types"][:] = reference_type
        if reference_type == 2:
            c["reference_state_concentrations"] = np.array([[.7, .3], [.9, .1]])
        load(api, options, parameters, components, calculations)
        api.calculate(parameters, calculations)
        assert np.isfinite(c["ln_gamma_x_SR_calc"]).all()
        if reference_type != 2:
            continue
        old = c["ln_gamma_x_SR_calc"].copy()
        expected = np.array([[.65, .35], [.85, .15]])
        c["reference_state_types"] = np.array([2, 2], dtype=np.int64)
        c["reference_state_concentrations"] = np.asfortranarray(expected)
        api.calculate(parameters, calculations, False, True)
        updated = c["ln_gamma_x_SR_calc"].copy()
        assert np.max(abs(updated-old)) > 1e-5
        np.testing.assert_array_equal(c["reference_state_concentrations"], expected)
        assert c["reference_state_concentrations"].flags.c_contiguous
        assert c["reference_state_types"].dtype == np.int32
        api.calculate(parameters, calculations, False, True)
        np.testing.assert_allclose(c["ln_gamma_x_SR_calc"], updated, atol=2e-6, rtol=0)
        np.testing.assert_array_equal(c["reference_state_concentrations"], expected)
        fresh = copy.deepcopy(calculations)
        load(api, options, parameters, components, fresh)
        api.calculate(parameters, fresh)
        np.testing.assert_allclose(fresh[0]["ln_gamma_x_SR_calc"], updated, atol=2e-6, rtol=0)


def optional_tensor_buffers(api):
    options, parameters, components, calculations = inputs(rows=3)
    options["sw_SR_calculateContactStatisticsAndAdditionalProperties"] = 2
    options["sw_SR_partialInteractionMatrices"] = ["E_mf", "G_hb"]
    c = calculations[0]
    shapes = {"contact_statistics": (3, 2, 2), "average_surface_energies": (3, 3, 2, 2),
              "partial_molar_energies": (3, 3, 2)}
    for key, shape in shapes.items():
        c[key] = np.asfortranarray(np.zeros(shape, dtype=np.float32))
    c["dGsolv"] = np.zeros((3, 1), dtype=np.float32)
    load(api, options, parameters, components, calculations)
    refs = {key: weakref.ref(c[key]) for key in (*shapes, "dGsolv")}
    del c, calculations
    gc.collect()
    result = api.calculate(parameters, [dict(index=0)])[0]
    for key, shape in shapes.items():
        assert result[key] is refs[key]()
        assert result[key].shape == shape and result[key].dtype == np.float64
        assert result[key].flags.c_contiguous and np.isfinite(result[key]).all()
    assert np.any(result["contact_statistics"] != 0)
    assert result["dGsolv"] is refs["dGsolv"]()  # Ownership only; no gas-energy data supplied.


def phi_multiple_state_points(api):
    options, parameters, components, calculations = inputs(phi=True, rows=4)
    c = calculations[0]
    c["concentrations"] = np.array([[.3, .7], [.7, .3], [.3, .7], [.7, .3]])
    c["temperatures"] = np.array([308.15, 320., 308.15, 320.])
    c["target_pressure"] = np.array([14000., 24000., 14000., 24000.])
    c["total_pressure"] = c["target_pressure"].copy()
    load(api, options, parameters, components, calculations)
    original = c["concentrations"]
    api.calculate(parameters, calculations)
    assert c["concentrations"] is original and original.shape == (4, 2)
    assert c["total_pressure"].shape == (4,)
    assert c["ln_phi"].shape == (4, 2) and np.isfinite(c["ln_phi"]).all()
    np.testing.assert_allclose(c["total_pressure"], c["target_pressure"], rtol=2e-4)


def invalid_shapes(api):
    for key, value in (("ln_phi", np.zeros((2, 1))),
                       ("molar_volumes", np.zeros((1, 2))),
                       ("reference_state_types", np.array([5])),
                       ("reference_state_concentrations", np.zeros((1, 0)))):
        options, parameters, components, calculations = inputs(phi=True)
        calculations[0][key] = value
        api.initialize()
        api.loadMolecules(options, parameters, components)
        try:
            api.loadCalculations(calculations)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid shape accepted for " + key)
    options, parameters, components, calculations = inputs(phi=True)
    parameters["pure_component_parameters"] = np.zeros((2, 3))
    api.initialize()
    try:
        api.loadMolecules(options, parameters, components)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid pure-parameter shape accepted")


CASES = (owned_conversions, multiple_calculations_and_subset, calculation_reload_releases_buffers, reference_modes_and_reload,
         optional_tensor_buffers, phi_multiple_state_points, invalid_shapes,
         unmanaged_arrays_remain_caller_owned, converted_concentration_reload)


class BufferOwnershipTests(unittest.TestCase):
    def test_native_cases(self):
        for case in CASES:
            with self.subTest(case=case.__name__):
                result = subprocess.run(
                    [sys.executable, "-X", "faulthandler", __file__, "--worker", case.__name__],
                    env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        import openCOSMORS
        next(case for case in CASES if case.__name__ == sys.argv[2])(openCOSMORS)
    else:
        unittest.main()
