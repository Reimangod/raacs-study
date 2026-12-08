"""Audit each final classical vector in the full occupation basis."""
from classical_paper_matched import BASE,CASES,load,load_json,np,Cache,INPUTS,write,of
def main():
    rows=[]
    for case in CASES:
        m,h,g,H=load(case);solver=Cache(m,h,g).solver
        spin=of.get_sparse_operator(of.s_squared_operator(m['norb']),n_qubits=m['n_qubits']).tocsr()
        ref=load_json(INPUTS/case/'qualification.json')['reference_energy_Ha']
        for group in load_json(BASE/f'{case}-classical.json')['results']:
            ids=group['selected_ids'];sol=solver.solve(ids)
            c=np.zeros(H.shape[0]);c[ids]=sol['coefficients']
            action=H@c;E=float(np.vdot(c,action).real);r=action-E*c
            assert abs(E-sol['energy_Ha'])<1e-9 and np.linalg.norm(r[ids])<1e-8 and np.linalg.norm(spin@c)<1e-8
            rows.append(dict(case=case,D=group['D_cap'],actual_D=len(ids),singlet_dimension=sol['singlet_dimension'],
                             energy_Ha=E,reference_Ha=ref,energy_error_mHa=1000*(E-ref),
                             within_space_residual_Ha=float(np.linalg.norm(r[ids])),
                             full_space_residual_Ha=float(np.linalg.norm(r)),full_spin_residual=float(np.linalg.norm(spin@c))))
    write(BASE/'full-space-audit.json',dict(rows=rows))
if __name__=='__main__':main()
