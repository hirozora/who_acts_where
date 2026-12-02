"""Launch independent England fits and external replications, stopping on a failed dependency."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARMS = [('wy','pass'),('wy','all'),('sb','pass')]


def run(*args):
    name = '_'.join(args)
    log = HERE/'logs'/f'{name}.log'
    done = HERE/'logs'/f'{name}.done'
    with log.open('w') as handle:
        proc = subprocess.run(['bash','run_arm.sh',*args],cwd=HERE,stdout=handle,stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f'{name} failed ({proc.returncode}): {log}')
    done.write_text(datetime.now(timezone.utc).isoformat()+'\n')


def branch(family, provider, mark):
    run('fit',family,provider,mark)
    for country in (['eng','fra','ger'] if provider=='wy' else ['eng','fra']):
        run('score',family,provider,mark,country)


if __name__=='__main__':
    selected = sys.argv[1:]
    with ThreadPoolExecutor(max_workers=6) as pool:
        work = {pool.submit(branch,f,p,m):(f,p,m) for f in selected for p,m in ARMS}
        errors=[]
        for task in as_completed(work):
            try:
                task.result()
            except Exception as e:
                errors.append(str(e))
                print(e,flush=True)
    if errors: raise SystemExit(1)
