"""Check downloaded A100 outputs against the Mac reference including actual shots."""
import json
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
folder=Path(sys.argv[1])
for distance in ('1.2','1.8'):
    cpu=json.loads((root/f'cpu-{distance}.json').read_text())
    gpu=json.loads((folder/f'{distance}.json').read_text())
    assert 'A100' in gpu['hardware'] and gpu['backend']=='a100'
    assert len(cpu['rows'])==len(gpu['rows'])==3
    for a,b in zip(cpu['rows'],gpu['rows']):
        assert a['seed']==b['seed'] and a['direct_counts']==b['direct_counts']
        assert a['new_direct_ids']==b['new_direct_ids'] and b['independent_final_shots']==10000
        for k,v in {'baseline':cpu['reference'],**a['results']}.items():
            w=gpu['reference'] if k=='baseline' else b['results'][k]
            assert w['determinants']==20000 and w['ritz_residual_Ha']<1e-8
            if abs(v['energy_Ha']-w['energy_Ha'])>1e-8 or v['selected_ids_sha256']!=w['selected_ids_sha256']:
                raise ValueError(f'{distance} seed={a["seed"]} condition={k}: CPU/A100 selection or energy differs')
    print(distance, gpu['hardware'], 'counts, selected spaces and energies verified.')
