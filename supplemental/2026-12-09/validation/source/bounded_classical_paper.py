"""HF-driven, integral-connected classical CI with at most 64 candidate subspace evaluations."""
from collections import defaultdict
from dataclasses import asdict
import math
import time
from classical_paper_matched import (BASE as EXHAUSTIVE,CASES,LIMITS,OUTPUT,INPUTS,load_json,
                                    load,write,Cache,np,hashlib,Path,populations)
from classical_controls import spin_complete
from benchmark.integral_connections import IntegralConnections

BASE=OUTPUT/'paper-inputs-bounded-classical-v1'
def run(m,h,g,D,S):
    solver=Cache(m,h,g).solver;conn=IntegralConnections(solver.backend,coupling_floor=1e-12,parent_cap=None)
    clock=time.process_time();state=solver.solve([m['hf_id']]);history=[];tested=0
    for step in range(1,9):
        cap_D=math.ceil(D*step/8);cap_S=math.ceil(S*step/8)
        ext=conn.external(state['ids'],state['coefficients'],state['energy_Ha'],1e-4)
        weights=defaultdict(float);contents={}
        for det,importance in zip(ext['ids'],ext['en_energy_importance']):
            if importance<=1e-18:continue
            a,b=populations(int(det),m['norb']);key=(a|b,a&b)
            weights[key]+=float(importance)
            if key not in contents:
                ids=spin_complete([int(det)],m['norb'])
                opened=(key[0]^key[1]).bit_count()
                size=len(ids);dim=size-(math.comb(opened,opened//2-1) if opened else 0)
                contents[key]=(ids,size,dim)
        candidates=set()
        for benefit_per_det in [False,True]:
            ranked=sorted(weights,key=lambda k:(-weights[k]/(contents[k][1] if benefit_per_det else 1),k))
            for width in (1,2,4,8):
                ids=set(state['ids']);used=state['singlet_dimension'];added=0
                for k in ranked:
                    batch,size,dim=contents[k]
                    assert not (set(batch)&set(state['ids']))
                    if len(ids)+size<=cap_D and used+dim<=cap_S:
                        ids.update(batch);used+=dim;added+=1
                    if added==width:break
                if added:candidates.add(tuple(sorted(ids)))
        energies=[]
        for candidate in sorted(candidates):
            sol=solver.solve(list(candidate))
            assert sol['singlet_dimension']<=cap_S and len(sol['ids'])<=cap_D
            energies.append(sol)
        before=state['energy_Ha']
        if energies:
            state=min(energies,key=lambda s:(s['energy_Ha'],s['ids']))
            assert state['energy_Ha']<before+1e-8
        tested+=len(energies)
        history.append(dict(step=step,D_cap=cap_D,S_cap=cap_S,external_determinants=len(ext['ids']),admissible_group_candidates=len(contents),
                    scored_subspaces=len(energies),energy_Ha=state['energy_Ha'],actual_D=len(state['ids']),actual_singlet_dimension=state['singlet_dimension']))
    assert tested<=64 and len(state['ids'])<=D and state['singlet_dimension']<=S
    return dict(D_cap=D,S_cap=S,history=history,candidate_diagonalizations=tested,initial_diagonalizations=1,chosen_ids=state['ids'],
              actual_D=len(state['ids']),actual_S=state['singlet_dimension'],energy_Ha=state['energy_Ha'],algorithm_CPU_seconds=time.process_time()-clock,
              matrix_element_requests=solver.backend.matrix_entry_requests,external_connectivity_counters=asdict(conn.statistics))

def main():
    write(BASE/'protocol.json',dict(cases=CASES,final_limits=LIMITS,iterations=8,maximum_candidate_diagonalizations=64,
        algorithm='Generate only external single/double connections of current Ritz vector from molecular integrals, rank spin groups by EN contribution or contribution per determinant. Pack up to 1, 2, 4, or 8 groups under linearly increasing determinant and singlet caps. Score all unique proposed enlargements, keep lowest singlet energy. No look-up from full CI or precomputed full-sector H matrix.',
        budget='At most 8 candidate diagonalizations per stage plus one HF initial solve. Counts are distinct from the cost of generating external connections. A comparison to 64 circuit evaluations is not an equality of CPU time or total operations.',
        purpose='Post hoc response to high intermediate cost of previous 400-determinant exhaustive-neighbour control. Include all 8 cases/limits, no tuning to a specific molecule.',
        software_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[]
    for case in CASES:
        # Main selection receives only the physical integrals and electron counts.
        m,h,g,H=load(case)
        for D,S in LIMITS:
            row=run(m,h,g,D,S)
            # Input independent full Hamiltonian is used only after the calculation.
            sol=Cache(m,h,g).solver.solve(row['chosen_ids']);v=np.zeros(H.shape[0]);v[row['chosen_ids']]=sol['coefficients']
            assert abs(v@(H@v)-row['energy_Ha'])<1e-8 and sol['full_S2_vector_norm']<1e-8
            ref=load_json(INPUTS/case/'qualification.json')['reference_energy_Ha']
            row.update(case=case,error_mHa=1000*(row['energy_Ha']-ref))
            rows.append(row)
    write(BASE/'analysis.json',dict(rows=rows,actual_QPU_shots=0))
if __name__=='__main__':main()
