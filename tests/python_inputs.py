"""Inputs using only the COSMO files and parameters bundled with this repository."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARAMS = {
    'cyclohexane': [153.60645445740928, 1.0336287205332177, 4.423459633632872, 16.979264160185735],
    'methylcyclohexane': [182.0802815397086, 0.970174606987601, 4.236619184631015, 18.484240761367914],
    'nhexane': [180.66276625980947, 0.9146656325217001, 3.3666431129786405, 17.692418203607357],
    'methane': [50.826951478727125, 0.5943262353122482, 3.1858544427725564, 10.669150253967132],
    'ethane': [73.48869746828207, 0.8031718195904861, 3.548049119383619, 12.683442985210894],
    'nButane': [126.3051060272007, 0.8597839041393577, 3.656973366271159, 15.658181790973256],
    'methanol': [56.08186814344738, 1.3518314651065213, 3.3225493224786162, 8.713083189565843],
}
BINARY = ['cyclohexane', 'methylcyclohexane']
TERNARY = ['nhexane'] + BINARY

def settings():
    tree = ast.parse((ROOT/'bindings/run_phi_mixture.py').read_text(encoding='utf-8-sig'))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ('options','parameters'):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    return values['options'], values['parameters']


def make_inputs(case):
    import numpy as np
    options, parameters = settings()
    options['sw_residual_properties'] = case['derivative']
    options['sw_PT_Flash'] = int(case['mode']=='flash')
    parameters['pure_component_parameters'] = np.array([PARAMS[name] for name in case['names']], dtype=np.float64)
    if case['mode']=='flash':
        parameters['parameters_PT_Flash'] = dict(useGivenInitialK='K' in case, noTracing=True)
    names = [str(ROOT/'bindings'/f'{name}.orcacosmo') for name in case['names']]
    z = np.array(case['z'], dtype=np.float64)
    n = len(z)
    c = dict(
        overall_concentrations=z[None,:].copy(), concentrations=np.tile(z,(2,1)),
        temperatures=np.full(2,case['T'],dtype=np.float64), molar_volumes=np.zeros((2,1)),
        total_pressure=np.full((2,1),case['P'],dtype=np.float64),
        target_pressure=np.full((2,1),case['P'],dtype=np.float64),
        attractive_pressure=np.zeros((2,1)), repulsive_pressure=np.zeros((2,1)), components=names,
        reference_state_types=np.full(2,5,dtype=np.int64), reference_state_concentrations=np.zeros((2,0)),
        type=case.get('calctype', 'VL' if case['mode']=='flash' else 'LL'),component_indices=list(range(n)),index=0)
    for key in ['chemical_Potentials','ln_phi_attractive','ln_phi_repulsive','ln_phi']:
        c[key]=np.zeros((2,n),dtype=np.float64)
    for key in ['ln_gamma_x_SR_combinatorial_calc','ln_gamma_x_SR_residual_calc','ln_gamma_x_SR_calc']:
        c[key]=np.zeros((2,n+1),dtype=np.float64)
    for key in ['hres','cpres']:
        c[key]=np.zeros((2,1),dtype=np.float64)
    if 'K' in case:
        c['partition_coefficients']=np.tile(np.array(case['K'],dtype=np.float64),(2,1))
    return options,parameters,names,[c]



def property_inputs(names=BINARY, calctype="LL"):
    return make_inputs(dict(names=names, T=308.15, P=14000.,
                            z=[1 / len(names)] * len(names),
                            mode="properties", derivative=0, calctype=calctype))
