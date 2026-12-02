"""Seal the local protocol after the development reports and input audits pass."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess

import pandas as pd

ROOT=Path(__file__).resolve().parent
STATS=ROOT/'results/dev/statistics'
SOURCES={'wys':('eng','fra','ger'),'sb':('eng',)}

def read(path): return json.loads(path.read_text())

def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()

def main():
    pointer=ROOT/'FROZEN.json'
    if pointer.exists() or (ROOT/'results/confirm').exists():
        raise RuntimeError('A confirmation freeze or result directory already exists')
    revision=git('rev-parse','HEAD')
    if git('status','--porcelain','--untracked-files=normal'):
        raise RuntimeError('Commit the final source, manifests and fitted models before sealing.')
    for required in ['core.py','sequence_models.py','data_pipeline.py','panels.py','transitions.py',
                     'diagnostics.py','downstream.py','inference.py','confirm_run.py','report.py',
                     'PROTOCOL.md','models/core_wys.json','models/sb/sequence.pt']:
        if git('ls-files','--',required)!=required: raise ValueError(f'Unversioned: {required}')
    parity=read(ROOT/'results/I02_legacy_parity.json')
    if parity['raw_vs_original_forecast']['maximum_probability_error']!=0:
        raise ValueError('First-half compatibility audit failed')
    res=ROOT/'results'
    audits=read(res/'data_audit.json')
    counts={'wy':0,'sb':0}; ids={}
    for key,entry in audits['leagues'].items():
        fixture=ROOT/'manifests'/f'{key}.json'
        ids[key]=hashlib.sha256(fixture.read_bytes()).hexdigest()
        counts[key.split('_')[0]]+=sum(i['split']=='confirm' for i in read(fixture))
    assert counts=={'wy':1091,'sb':1127}
    decisions={}
    for src,leagues in SOURCES.items():
        root=res/'dev'/src
        counts_by_method=pd.read_parquet(root/'core_windows.parquet').groupby('model').size()
        assert counts_by_method.nunique()==1 and len(counts_by_method)==11
        assert read(res/f'I04_{src}.json')['cutoff_truncation_replay_windows']>0
        assert read(res/f'A2_{src}.json')['n']==1000
        docs=pd.read_csv(root/'downstream_metrics.csv')
        assert 'equal_league' in set(docs.league)
        assert (root/'calibration_matches.csv').stat().st_size>0
        for league in leagues:
            diag=pd.read_csv(root/league/'diagnostics_matches.csv',usecols=['experiment','stratum'])
            assert {'D3','D4','D10','D12','D13'}<=set(diag.experiment)
            if src=='sb': assert 'with_carry' in set(diag.stratum)
        t=read(ROOT/'models'/f'{src}_transitions.json')
        contrasts=pd.read_csv(STATS/f'{src}_contrasts.csv')
        def row(exp,model,ref,metric):
            df=contrasts.query("scope=='all' and league=='equal' and stratum=='all'")
            r=df[(df.experiment==exp)&(df.model==model)&(df.reference==ref)&(df.metric==metric)]
            if len(r)!=1: raise ValueError((exp,model,ref,metric,len(r)))
            x=r.iloc[0]
            return {k:float(x[k]) for k in ('gain','lo95','hi95')}
        mm=row('D1','M5','M7','joint')
        opt='M7' if -mm['gain']>.01 and -mm['hi95']>0 else 'M5'
        out={'main_model':opt,'development_M7_loss_minus_M5':mm,'substitution_model':t['selected'],
             'substitution_development':t['development_gate']['primary_all'][t['selected']+'_live']}
        if src=='sb':
            fine=row('D5','M5_fine','M1_fine','zone')
            out.update(fine_development=fine,retains_fine_claim=(fine['gain']>=.02 and fine['lo95']>0))
        decisions[src]=out
    tables=ROOT/'results/dev/report'
    for name in ('table1_data.csv','table2.csv','table3.csv','table4.csv','table5.csv','table6.csv',
                 'fig1_actor_vs_zone.png','fig2_prefix_by_axis.png','RESULTS.md'):
        if (tables/name).stat().st_size==0: raise ValueError(name)
    limits=read(STATS/'thresholds.json')
    snapshot=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),code_commit=revision,
                  statsbomb_commit='4b73468fc5b0f1950f9f66fada70ad3a4f9327cb',
                  manifests_sha256=ids,confirmation_matches=counts,thresholds=limits,
                  decisions=decisions,paired_draws=5000)
    freeze=ROOT/'freeze'
    freeze.mkdir(exist_ok=True)
    shutil.copyfile(STATS/'thresholds.json',freeze/'thresholds.json')
    body=json.dumps(snapshot,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    (freeze/'protocol_values.json').write_text(body)
    with (ROOT/'PROTOCOL.md').open('a') as f:
        f.write(f"\n## Frozen numerical record\n\nThe source and fitted-model commit is `{revision}`. "
                f"The freeze was recorded at {snapshot['frozen_at_utc']}. "
                "The nine fixture SHA-256 hashes, model selections, exact thresholds and effect estimates "
                "for the three development gates are in [the freeze record](freeze/protocol_values.json).\n")
    git('add','PROTOCOL.md','freeze/thresholds.json','freeze/protocol_values.json')
    git('-c','user.name=Football Research','-c','user.email=study@localhost','commit','-qm','Seal protocol, thresholds and development decisions before confirmation')
    pointer.write_text(body)
    print(f'Frozen code {revision}; protocol {git("rev-parse","HEAD")}',flush=True)

if __name__=='__main__': main()
