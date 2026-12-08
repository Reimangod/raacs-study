"""Finalize the registered bank and depth experiments when all their sources are present."""
from concurrent.futures import ThreadPoolExecutor
import fcntl,json,subprocess,sys,time
from pathlib import Path
from qualification import OUTPUT,ROOT,write

def run_study(name,script,count):
    directory=OUTPUT/name
    with (directory/'analysis-finalizer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while not (directory/'terminal.json').exists():
            time.sleep(10)
        if not (directory/'analysis.json').exists():
            with (directory/'final-analysis.log').open('a') as log:
                subprocess.run(['rtk','proxy',sys.executable,str(ROOT/script)],stdout=log,stderr=log,check=True)
        data=json.loads((directory/'analysis.json').read_text())
        assert len(data['rows'])==count
        if name=='large-depth-v1':
            subprocess.run(['rtk','proxy',sys.executable,str(ROOT/'large_cas_budget_curve.py'),'--compare'],check=True)
        return name

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as ex:
        futures=[ex.submit(run_study,*spec) for spec in [('bank-d128-v1','analyze_bank_d128.py',160),('large-depth-v1','analyze_large_depth.py',30)]]
        for future in futures:print(future.result(),flush=True)
    subprocess.run(['rtk','proxy',sys.executable,str(ROOT/'update_continuation_status.py')],check=True)
