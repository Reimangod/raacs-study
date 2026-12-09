"""Twenty independent constructions, using the previous CAS-input RAACS implementation."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess

OUT = Path(__file__).resolve().parent
SEEDS = range(7100, 7120)

def run_one(seed):
    with (OUT/f'{seed}.log').open('a') as log:
        subprocess.run([sys.executable, '-u', __file__, str(seed)], stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    print('Completed', seed, flush=True)

if __name__ == '__main__':
    if len(sys.argv)==2:
        sys.path.insert(0,str(OUT.parent/'h12-cas-raacs'))
        import build
        build.OUT = build.fio.ROOT = OUT
        build.run('1.8',int(sys.argv[1]))
    else:
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(run_one,SEEDS))
