"""Local development forecasting only. This executable never reads scoring truth."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.flusight_revision_stable import (Settings, SEEDS, ode_fit, neural_fit,
                                    persistence, log_trend, observed_window)
import torch
DATA=ROOT/"data/flusight_pilot"
OUT=ROOT/"results/flusight_revision_stable"
SET=Settings()
MODELS=("persistence","log_trend","strict_ode","weak_ode","dinn")
FIXED={"complete":(), "interior_two":(3,9), "late_1":(11,), "late_2":(10,11),
       "late_3":(9,10,11), "interior_gap":(4,5,6)}
RANDOM_SEEDS=(103,211,307,401,503)

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(counts): return hashlib.sha256(np.asarray(counts,dtype="<f8").tobytes()).hexdigest()

def verify_gate():
    gate=json.loads((OUT/"gate.json").read_text())
    if not gate["checks"] or not all(x["passed"] for x in gate["checks"]):
        raise RuntimeError("Current correctness gate is not passed")
    if gate["settings"]!=asdict(SET):
        raise RuntimeError("Settings differ from tested settings")
    for name,h in gate["hashes"].items():
        if sha(ROOT/name)!=h: raise RuntimeError("Stale gate: "+name)

def load_windows():
    rows=list(csv.DictReader((DATA/"inputs.csv").open()))
    rounds=json.loads((DATA/"input_manifest.json").read_text())["rounds"]
    dates=[r["reference_date"] for r in rounds]
    assert len(dates)==7 and len(rows)==84
    for record in rounds:
        ref=record["reference_date"]; day=date.fromisoformat(ref)
        assert datetime.fromisoformat(record["merged_at"])<=datetime.fromisoformat(record["cutoff"])
        group=[r for r in rows if r["reference_date"]==ref]
        expect=[day-timedelta(weeks=12-i) for i in range(12)]
        assert [date.fromisoformat(r["week_end"]) for r in group]==expect
        y=np.array([float(r["count"]) if r["count"] else np.nan for r in group])
        assert np.isfinite(y).sum()==record["observed_weeks"]
        assert str(expect[np.flatnonzero(np.isfinite(y))[-1]])==record["latest_included"]
        yield ref,y

def masks(y):
    for name,index in FIXED.items():
        z=y.copy(); z[list(index)]=np.nan
        yield name,z
    for fraction in (.1,.2,.3,.5):
        for seed in RANDOM_SEEDS:
            z=y.copy()
            available=np.flatnonzero(np.isfinite(z))
            n=int(np.floor(len(available)*fraction+.5))
            index=np.random.default_rng(seed).choice(available,size=n,replace=False)
            z[index]=np.nan
            yield f"random_{int(100*fraction)}_{seed}",z

def json_value(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))

def job_key(origin,scenario,trend,variant): return f"{origin}__{scenario}__{'trend' if trend else 'constant'}__{variant}"

def compute(job):
    origin,scenario,y,trend,variant,settings,cold=job
    torch.set_num_threads(1)
    obs,T=observed_window(y)
    preds={"persistence":persistence(y),"log_trend":log_trend(y)}
    records=[]
    accepted={m:[] for m in MODELS[2:]}
    for index,seed in enumerate(SEEDS):
        strict=None
        for model in MODELS[2:]:
            tic=time.monotonic()
            fit=None; error=None
            try:
                if model=="strict_ode":
                    fit=ode_fit(y,trend,index,settings)
                    strict=fit if fit["accepted"] else None
                elif model=="weak_ode": fit=ode_fit(y,trend,index,settings,True,strict)
                else: fit=neural_fit(y,trend,index,settings,strict)
                if fit["accepted"]: accepted[model].append(fit["prediction"])
            except (RuntimeError,ValueError,FloatingPointError, np.linalg.LinAlgError) as exc:
                error=str(exc)
            saved={k:v for k,v in (fit or {}).items() if k not in ("trajectory",)}
            records.append({"model":model,"start":index,"seed":seed,"error":error,
                            "seconds":time.monotonic()-tic,**saved})
    if cold:
        try:
            fit=neural_fit(y,trend,0,settings,cold=True)
            records.append({"model":"dinn_cold_diagnostic","start":0,"seed":1007,**fit})
        except (RuntimeError,ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            records.append({"model":"dinn_cold_diagnostic","error":str(exc)})
    fallback={}
    for model,values in accepted.items():
        fallback[model]=not bool(values)
        preds[model]=np.median(values,axis=0) if values else preds["persistence"]
    results=[]
    for model,pred in preds.items():
        if len(pred)!=3 or not np.isfinite(pred).all(): raise RuntimeError("Invalid prediction")
        for h,value in enumerate(pred,1):
            results.append({"reference_date":origin,"scenario":scenario,"family":"trend" if trend else "constant",
                            "variant":variant,"model":model,"horizon":h,
                            "target_end_date":str(date.fromisoformat(origin)+timedelta(weeks=h)),
                            "forecast":float(value),"fallback":fallback.get(model,False),
                            "accepted_starts":len(accepted[model]) if model in accepted else None,
                            "observed_weeks":int(np.isfinite(y).sum()),"last_observation_age_weeks":13-T,
                            "input_hash":digest(y)})
    return {"key":job_key(origin,scenario,trend,variant),"results":results,"fit_diagnostics":records,
            "counts":y.tolist(),"settings":asdict(settings)}

def job_list(phase):
    for origin,y in load_windows():
        for scenario,z in masks(y):
            if phase=="fixed" and scenario not in FIXED: continue
            if phase=="random" and scenario in FIXED: continue
            if phase=="sensitivity" and scenario!="complete": continue
            for trend in (False,True):
                variants={"primary":SET} if phase!="sensitivity" else {
                    "phi_1":replace(SET,phi=1.),"sigma_005":replace(SET,sigma=.05),
                    "sigma_05":replace(SET,sigma=.5),"prior_half":replace(SET,prior_width=SET.prior_width/2),
                    "prior_double":replace(SET,prior_width=SET.prior_width*2),
                    "gamma_3":replace(SET,gamma=1/3),"gamma_5":replace(SET,gamma=1/5)}
                for variant,setting in variants.items():
                    yield origin,scenario,z,trend,variant,setting,(scenario=="complete" and variant=="primary")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=["fixed","random","sensitivity"],required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    verify_gate()
    folder=OUT/"jobs"; folder.mkdir(exist_ok=True)
    jobs=list(job_list(args.phase))
    expected=[job_key(*job[:2],job[3],job[4]) for job in jobs]
    source_hashes={str(p.relative_to(ROOT)):sha(p) for p in
                   [Path(__file__).resolve(),ROOT/"src/flusight_revision.py",ROOT/"src/flusight_revision_stable.py",OUT/"gate.json",
                    DATA/"inputs.csv",DATA/"input_manifest.json"]}
    manifest=OUT/f"{args.phase}_manifest.json"
    proposed={"expected":expected,"source_hashes":source_hashes,"settings":asdict(SET)}
    if manifest.exists() and json.loads(manifest.read_text())!=proposed:
        raise RuntimeError("Existing job outputs belong to a different manifest")
    manifest.write_text(json.dumps(proposed,indent=2)+"\n")
    pending=[j for j,key in zip(jobs,expected) if not (folder/(key+".json")).exists()]
    print(f"{args.phase}: {len(pending)} pending / {len(jobs)} planned",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done,record in enumerate(pool.map(compute,pending),1):
            path=folder/(record["key"]+".json")
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record,default=json_value,indent=2)+"\n")
            tmp.replace(path)
            print(f"{done}/{len(pending)} {record['key']}",flush=True)
    assert all((folder/(key+".json")).exists() for key in expected)
    print("Forecast phase complete; no scoring truth read.",flush=True)
if __name__=="__main__": main()
