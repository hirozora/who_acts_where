"""Run the frozen confirmation and resume completed components from the journal."""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results" / "confirm"
LOG = ROOT / "logs"
STATE = LOG / "confirm_jobs"
SCHEDULE = {"wys":{"eng":114,"fra":190,"ger":153,"ita":319,"esp":315},
            "sb":{"eng":190,"fra":297,"ita":320,"esp":320}}
SOURCE = {"wys":"wy", "sb":"sb"}
PYTHON = sys.executable


@dataclass(frozen=True)
class Job:
    name: str
    argv: tuple
    outputs: tuple
    depends: tuple = ()


def graph():
    jobs={}
    def add(name, argv, outputs, depends=()):
        jobs[name]=Job(name, tuple(map(str,argv)), tuple(outputs), tuple(depends))
    checks=[]
    for s,leagues in SCHEDULE.items():
        for league in leagues:
            raw=SOURCE[s]
            out=RESULT/"audits"/f"I04_{raw}_{league}.json"
            key=f"inputs_{s}_{league}"
            add(key,["validate_study.py","inputs","--data",ROOT/"data"/f"{raw}_{league}",
                "--provider",s,"--stage","confirm","--out",out],[out])
            checks.append(key)
    for s, leagues in SCHEDULE.items():
        folder=RESULT/s
        for family,cli in [("core",["core.py","confirm",s]),("sequence",[
                "sequence_models.py","confirm",s,"--device","cuda:0" if s=="wys" else "cuda:1"])]:
            outputs=[folder/f"{family}_probs_{league}.npz" for league in leagues]
            audits=[f"inputs_{s}_{league}" for league in leagues]
            add(f"{family}_{s}",cli,[*outputs,folder/f"{family}_windows.parquet"],audits)
    for s in SCHEDULE:
        path=RESULT/s
        add(f"transitions_{s}",["transitions.py","confirm","--layer","A" if s=="wys" else "B"],
            [path/f for f in ["substitution_cases.csv","red_zone_counts.csv","tactical_shift_cases.csv",
             "lateral_recognition_cases.csv","lateral_recognition_curve.csv","teammate_matching.csv",
             "transitions_league_means.csv","substitution_unknown_ids.csv","transition_support.json",
             "transitions_matches.csv"]],[f"inputs_{s}_{league}" for league in SCHEDULE[s]])
        add(f"downstream_{s}",["downstream.py","confirm",s],[path/f for f in
            ["actor_identification_matches.parquet","attribution_risk_histograms.parquet",
             "downstream_eligibility.csv","downstream_metrics.csv"]],[f"core_{s}"])
        add(f"calibration_{s}",["calibration.py","confirm",s],[path/"calibration_matches.csv"],
            [f"core_{s}",f"sequence_{s}"])
    for s,leagues in SCHEDULE.items():
        for league in leagues:
            raw=SOURCE[s]
            key=f"diagnostics_{s}_{league}"
            add(key,["diagnostics.py","score","--source",raw,"--league",league,"--stage","confirm"],
                [RESULT/s/league/"diagnostics_matches.csv"],[f"inputs_{s}_{league}"])
    statistics=RESULT/"statistics"
    add("inference",["inference.py","--stage","confirm","--thresholds",ROOT/"freeze"/"thresholds.json",
        "--root",ROOT],[statistics/f"{s}_{what}.csv" for s in SCHEDULE for what in
        ("contrasts","hypotheses","cohort")],[k for k in jobs if k not in checks])
    score_checks=[]
    for s in SCHEDULE:
        key=f"score_audit_{s}"
        out=RESULT/"audits"/f"recomputed_{s}.json"
        add(key,["audit_scores.py","confirm",s,"--out",out],[out],["inference",f"core_{s}"])
        score_checks.append(key)
    report=RESULT/"report"
    add("report",["report.py","--stage","confirm","--root",ROOT],[report/f for f in
        ["table1_data.csv",*[f"table{n}.csv" for n in range(2,7)],"fig1_actor_vs_zone.png",
         "fig2_prefix_by_axis.png","table6_worldcup.csv","case_forecast.png","regular_cases.csv",
         "transition_cases.csv","hypotheses.csv","cross_source_decisions.csv","RESULTS.md"]],["inference",*checks,*score_checks])
    return jobs


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def journal(task,status,**extra):
    record=dict(time=stamp(),task=task,status=status,**extra)
    with (LOG/"run_journal.jsonl").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write(json.dumps(record,ensure_ascii=False)+"\n")
        f.flush()
        os.fsync(f.fileno())
    print(f"{record['time']} {task} {status}",flush=True)


def marker(name):
    return STATE/(name+".done.json")


def confirmed_ids(s):
    by={}
    for league,n in SCHEDULE[s].items():
        source=ROOT/"manifests"/f"{SOURCE[s]}_{league}.json"
        records=json.loads(source.read_text())
        ids={int(r["match_id"]) for r in records if r["split"]=="confirm"}
        if len(ids)!=n: raise ValueError(f"{s}/{league}: expected {n} confirmation fixtures, got {len(ids)}")
        by[league]=ids
    return by


def check_calendar(frame,s):
    expected=confirmed_ids(s)
    actual={league:set(block.match_id.astype(int)) for league,block in frame.groupby("league")}
    if expected!=actual or frame.match_id.nunique()!=sum(SCHEDULE[s].values()):
        raise ValueError(f"Scored fixture membership differs from frozen {s} manifest")


def verify(job):
    import pandas as pd
    import pyarrow.parquet as pq
    for path in job.outputs:
        if not path.is_file() or path.stat().st_size==0:
            raise ValueError(f"Missing or empty output {path}")
        ext=path.suffix
        if ext==".json":
            with path.open() as f: json.load(f)
        elif ext==".parquet":
            if pq.ParquetFile(path).metadata.num_rows<=0: raise ValueError(f"Zero-row Parquet {path}")
        elif ext==".csv":
            with path.open(newline="") as f:
                reader=csv.reader(f)
                if len(next(reader))<2: raise ValueError(f"Invalid CSV header {path}")
                # Some transition case lists are deliberately empty (e.g. Wyscout tactical labels).
                if job.name=="report" and not next(reader,None): raise ValueError(f"No table entries {path}")
        elif ext==".npz":
            with zipfile.ZipFile(path) as zf:
                if "index.npy" not in zf.namelist() or len(zf.namelist())<2:
                    raise ValueError(f"Incomplete probability archive {path}")
        elif ext==".png":
            with path.open("rb") as f:
                if f.read(8)!=b"\x89PNG\r\n\x1a\n": raise ValueError(f"Invalid PNG {path}")
                f.seek(-12,os.SEEK_END)
                if f.read(8)!=b"\x00\x00\x00\x00IEND": raise ValueError(f"Truncated PNG {path}")
    if job.name.startswith(("core_","sequence_")):
        s=job.name.split("_")[1]
        data=pd.read_parquet(job.outputs[-1],columns=["league","match_id","model","team_id","cut"])
        for model,rows in data.groupby("model"):
            check_calendar(rows,s)
            if len(rows)!=8*sum(SCHEDULE[s].values()) or rows.duplicated(["league","match_id","team_id","cut"]).any():
                raise ValueError(f"Incomplete or duplicated model-window scores for {s} {model}")
    elif job.name.startswith(("transitions_","calibration_")):
        s=job.name.split("_")[1]
        check_calendar(pd.read_csv(job.outputs[-1],usecols=["league","match_id"]).drop_duplicates(),s)
    elif job.name.startswith("inputs_"):
        d=json.loads(job.outputs[0].read_text())
        _,s,league=job.name.split("_")
        if (d["stage"]!="confirm" or d["study_team_windows_history_verified"]!=8*SCHEDULE[s][league]
                or not d["M5_predictions_equal_after_future_deletion"]):
            raise ValueError(f"Incomplete input audit for {s} {league}")
    elif job.name=="inference":
        for s,n in [("wys",5),("sb",6)]:
            check_calendar(pd.read_csv(RESULT/"statistics"/f"{s}_cohort.csv"),s)
            if len(pd.read_csv(RESULT/"statistics"/f"{s}_hypotheses.csv"))!=n:
                raise ValueError(f"Incomplete Holm family for {s}")
    elif job.name=="report":
        for s in SCHEDULE:
            check_calendar(pd.read_csv(RESULT/"statistics"/f"{s}_cohort.csv"),s)


def worker(job):
    with (STATE/f"{job.name}.lock").open("a") as guard:
        # A restarted coordinator may attach while the previous worker is still alive.
        fcntl.flock(guard,fcntl.LOCK_EX)
        if marker(job.name).exists():
            verify(job)
            return
        started=STATE/f"{job.name}.started.json"
        log=LOG/f"confirm_{job.name}.log"
        cmd=[PYTHON,*job.argv]
        try:
            if started.is_file() and all(p.is_file() for p in job.outputs):
                # The scorer finished writing its terminal artifact before its worker
                # could commit the completion marker. Validate and adopt its outputs.
                verify(job)
                result="recovered"
            else:
                for dep in job.depends:
                    if not marker(dep).is_file(): raise RuntimeError(f"Unfinished prerequisite {dep}")
                started.write_text(json.dumps(dict(time=stamp(),command=cmd,log=str(log)))+"\n")
                journal(job.name,"running",command=cmd,log=str(log))
                for path in job.outputs: path.parent.mkdir(parents=True,exist_ok=True)
                with log.open("a",buffering=1) as out:
                    out.write(f"\n{stamp()} {shlex.join(cmd)}\n")
                    # Passing the lock descriptor blocks duplicate launches if this worker dies before its scorer.
                    env={**os.environ,"PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                         "MKL_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8"}
                    subprocess.run(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,
                                   pass_fds=(guard.fileno(),),check=True)
                verify(job)
                result="completed"
            receipt=dict(time=stamp(),status=result,command=cmd,outputs=[str(p.relative_to(ROOT)) for p in job.outputs])
            temp=marker(job.name).with_suffix(".tmp")
            with temp.open("w") as f:
                f.write(json.dumps(receipt,indent=2)+"\n"); f.flush(); os.fsync(f.fileno())
            temp.replace(marker(job.name))
            journal(job.name,result,log=str(log))
        except Exception as e:
            with log.open("a") as out: traceback.print_exc(file=out)
            journal(job.name,"failed",reason=str(e),log=str(log))
            raise


def main(jobs,max_running):
    import status
    with (STATE/"coordinator.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for s in SCHEDULE: confirmed_ids(s)
        pending=list(jobs)
        finished=set()
        failed=set()
        running={}
        last=0.
        journal("confirmation","started",jobs=max_running)
        while pending or running:
            for name,p in list(running.items()):
                code=p.poll()
                if code is not None:
                    del running[name]
                    (finished if code==0 else failed).add(name)
            for name in list(pending):
                job=jobs[name]
                if failed.intersection(job.depends):
                    pending.remove(name); failed.add(name)
                    journal(name,"blocked",prerequisites=sorted(failed.intersection(job.depends)))
                elif len(running)<max_running and set(job.depends)<=finished:
                    pending.remove(name)
                    running[name]=subprocess.Popen([PYTHON,__file__,"--worker",name],cwd=ROOT,start_new_session=True)
            if time.monotonic()-last>10 or not pending and not running:
                status.summary()
                last=time.monotonic()
            if running: time.sleep(1)
        journal("confirmation","failed" if failed else "completed",failed_tasks=sorted(failed))
        status.summary()
        if failed: raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=4,choices=range(1,7))
    parser.add_argument("--worker",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not (ROOT/"FROZEN.json").is_file() or not (ROOT/"freeze"/"thresholds.json").is_file():
        parser.error("This run requires FROZEN.json and freeze/thresholds.json.")
    STATE.mkdir(parents=True,exist_ok=True)
    plan=graph()
    if args.worker: worker(plan[args.worker])
    else: main(plan,args.jobs)
