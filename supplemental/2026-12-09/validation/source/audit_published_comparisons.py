"""Cross-check PDF tables 26–33 against pinned CSV values, including missing trials."""
from pathlib import Path
import csv, hashlib, json, re, statistics, subprocess
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/raacs-validation-2026-12-01/published-controls-audit-v1'
BASE = Path('/LOCAL_STUDY_SOURCES')
REPO = BASE / 'raacs-study'
COMMIT = '82b43d2d85cbd4bc250bfe2e15cd6566ce3c606e'
PDF = next(Path('/LOCAL_HOME/Downloads').glob('QSCI_RAACS_数式*解説.pdf'))
CASES = ['LiH_R1.5','LiH_R3.0','BeH2_R1.3','BeH2_R2.5','H6_R1.4','H6_R2.2','NAPH20-BLOCK-BOYS','N2-32-R1p2-P2']
SMALL = ['B4','LUCJ_CCSD_L1','LUCJ_CCSD_L2','LUCJ_CCSD_L4','Compressed_LUCJ_CCSD_L2','LUCJ_MP2_L2','SqDRIFT5','SqDRIFT20']
LARGE = ['B4','LUCJ1','LUCJ2','LUCJ4','SqDRIFT5','SqDRIFT20']

def pinned(name):
    path = REPO / name
    contents = subprocess.check_output(['git','-C',str(REPO),'show',f'{COMMIT}:{name}'])
    assert path.read_bytes()==contents, name
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def audit():
    catalog = pinned('data/catalog.csv')
    missing = pinned('data/missing-sources.csv')
    pages = subprocess.check_output(['pdftotext','-layout',str(PDF),'-']).decode().split('\f')
    metrics = ['error_mHa','Recovery_percent','cnot_count','cnot_depth','total_depth']
    rows = []
    checks = Counter()
    for idx,case in enumerate(CASES):
        small = idx<6
        shots = 32768 if small else (753120 if idx==6 else 85120)
        cap = 4 if small else 32
        methods = SMALL if small else LARGE+(['SqDRIFT50'] if idx==6 else [])
        page = pages[47+idx]
        assert '表 '+str(26+idx)+'.' in page
        page_lines = page.splitlines()
        row_indices = [j for j,line in enumerate(page_lines) if re.search(r'(?:32,768|753,120|85,120)\s+(?:4|32)\s*$',line)]
        lines = [page_lines[j].split() for j in row_indices]
        assert len(lines)==len(methods)
        for method, tokens, pos in zip(methods,lines,row_indices):
            assert int(tokens[-2].replace(',',''))==shots and int(tokens[-1])==cap
            d = sorted([r for r in catalog if r['case']==case and r['historical_method_id']==method and
                r['context']==('SAME_FINAL_SHOTS' if small else 'EXACT_D') and int(r['final_shots'])==shots and int(r['R_target'])==cap],key=lambda r:int(r['replicate']))
            absent = [r for r in missing if r['case']==case and r['method']==method]
            assert len(d)==3 or (not d and len(absent)==3)
            dims = [int(r['D_actual']) if r['D_actual'] else None for r in d]
            if small:
                assert tokens[-8]==('/'.join(map(str,dims)) if dims else '—'),(case,method,dims,tokens)
            count = dims.count(cap**2)
            if not small:
                assert count in (0,3)
                assert page_lines[pos-1].strip()==("1024" if count==3 else "未到達")
                assert page_lines[pos+1].strip()==("全3回" if count==3 else "0/3")
            out = {}
            for key,printed in zip(metrics,tokens[-7:-2]):
                values = [float(r[key]) for r in d if r[key]]
                if key=='error_mHa' and idx==7:
                    values = [(float(r['energy_Ha'])-(-109.09813082003288))*1000 for r in d if r['energy_Ha']]
                if not values:
                    assert printed=='—',(method,key,printed)
                    checks['blank_verified']+=1
                    out[key]=None
                    continue
                value = statistics.mean(values)
                assert len(values)==3
                assert abs(value-float(printed)) <= (0.0005 if key=='error_mHa' else .005)+1e-8,(case,method,key,value,printed)
                checks['numeric_verified']+=1
                out[key]=value
            rows.append(dict(table=26+idx,case=case,method=method,shots=shots,target_D=cap**2,achieved=count,
                 actual_D=dims,missing_sources=len(absent) if not d else 0,source_record_ids=[r['record_id'] for r in d],
                 final_energy_Ha=[float(r['energy_Ha']) for r in d if r['energy_Ha']],**out))
    assert len(rows)==61
    OUT.mkdir(parents=True,exist_ok=True)
    result=dict(commit=COMMIT,pdf_sha256=hashlib.sha256(PDF.read_bytes()).hexdigest(),checks=checks,rows=rows)
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(checks,Counter((r['achieved'],r['missing_sources']) for r in rows))
if __name__=='__main__': audit()
