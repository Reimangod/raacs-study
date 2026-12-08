"""Verify unitary equivalence of two published SQD Hamiltonians with the RAACS integrals."""
import itertools,json,hashlib
import numpy as np
from pyscf import ao2mo
from pyscf.tools import fcidump
from large_reference import BASE,physical,write

def transform(g,u):
    return np.einsum('pqrs,pi,qj,rk,sl->ijkl',g,u,u,u,u,optimize=True)

def align(h,g,a,b):
    e,v=np.linalg.eigh(h); f,w=np.linalg.eigh(a)
    assert max(abs(e-f))<1e-10 and np.diff(e).min()>1e-9
    # For a nondegenerate one-body spectrum, only eigenvector signs remain free.
    ga,gb=transform(g,v),transform(b,w)
    assert np.max(abs(abs(ga)-abs(gb)))<1e-8
    pivots={}
    for index in zip(*np.where(abs(ga)>1e-6)):
        mask=0
        for i in index:
            mask^=1<<int(i)
        parity=int(ga[index]*gb[index]<0)
        while mask:
            bit=mask.bit_length()-1
            if bit not in pivots:
                pivots[bit]=(mask,parity)
                break
            row,rhs=pivots[bit]
            mask^=row;parity^=rhs
        if not mask:
            assert parity==0
    signs=0
    for bit,(mask,parity) in sorted(pivots.items()):
        if ((mask&signs).bit_count()%2)^parity:
            signs|=1<<bit
    rotation=(v*np.array([1-2*((signs>>i)&1) for i in range(len(e))]))@w.T
    dh=rotation.T@h@rotation-a
    dg=transform(g,rotation)-b
    return rotation,dict(min_onebody_eigenvalue_spacing=float(np.diff(e).min()),
        sign_constraints_rank=len(pivots),unitarity_error=float(np.max(abs(rotation.T@rotation-np.eye(len(a))))),
        h_error=float(np.max(abs(dh))),eri_error=float(np.max(abs(dg))),
        loose_operator_norm_error_bound_Ha=float(2*np.sum(abs(dh))+2*np.sum(abs(dg))))

def main():
    case='FE2S2-40-P2'
    m,archive,h,g=physical(case)
    folder=BASE/'external-SQD'; rows=[]
    for path in sorted(folder.glob('*fcidump*')):
        data=fcidump.read(str(path),verbose=False)
        assert (data['NORB'],data['NELEC'],data['MS2'],data['ECORE'])==(20,30,0,m['core_energy'])
        a=data['H1'];b=ao2mo.restore(1,data['H2'],20)
        U,row=align(h,g,a,b)
        assert row['h_error']<1e-9 and row['eri_error']<1e-9 and row['unitarity_error']<1e-10
        np.save(folder/(path.stem+'-rotation.npy'),U,allow_pickle=False)
        rows.append(dict(source=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**row))
    assert len(rows)==2
    data=(folder/'classical_methods_energies.txt').read_text().splitlines()
    energies={line.rsplit(maxsplit=1)[0]:float(line.rsplit(maxsplit=1)[1]) for line in data if line.strip() and line.rsplit(maxsplit=1)[1]!='(Eh)'}
    fixed=json.loads((BASE/'archive-comparison.json').read_text())['rows']
    bank=next(row['ideal_fixed_bank_Ha'] for row in fixed if row['case']==case)
    write(folder/'equivalence.json',dict(hamiltonians=rows,author_table=energies,source_commit='865bd762d3f96ee79bb362eb3dd46951b48b426e',archive_SCI=archive['sci_energy'],
        fixed_singlet_energy_Ha=bank,delta_from_DMRG_mHa=1000*(bank-energies['DMRG']),
        delta_HCI_from_DMRG_mHa=1000*(energies['HCI (best)']-energies['DMRG']),
        uncertainty='Agreement of two approximate references is not a certified error bound.'))
    print(rows,energies)
if __name__=='__main__':
    main()
