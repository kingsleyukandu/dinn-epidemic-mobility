"""Forecast for a frozen season. This module cannot access scoring truth."""
import argparse,csv,json,hashlib,os,sys,time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from datetime import date,datetime,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.flusight_geo_neural import Settings,SEEDS,ode_fit,neural_fit,persistence,log_trend
from src.lagged_mlp import predict as mlp
from scripts.run_flusight_revision_stable import masks
OUT=ROOT/"results/flusight_evaluation"
DATA=ROOT/"data/flusight_evaluation"
MODELS=("persistence","log_trend","strict_ode","weak_ode","dinn","mlp")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(y):return hashlib.sha256(np.asarray(y,dtype="<f8").tobytes()).hexdigest()
def json_value(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def windows(season):
    manifest=json.loads((DATA/f"{season}_inputs.json").read_text())
    data=list(csv.DictReader((DATA/f"{season}_inputs.csv").open()))
    index={}
    for r in data:
        key=(r["reference_date"],r["location"],int(r["delay"]))
        index.setdefault(key,[]).append(r)
    assert len(index)==len(manifest["windows"])
    for m in manifest["sources"]:
        assert datetime.fromisoformat(m["merged_at"])<=datetime.fromisoformat(m["cutoff"])
    summary={(m["reference_date"],m["location"],m["delay"]):m for m in manifest["windows"]}
    for key,rows in index.items():
        ref,loc,k=key
        assert [r["week_end"] for r in rows]==[str(date.fromisoformat(ref)-timedelta(weeks=12-i)) for i in range(12)]
        y=np.array([float(r["count"]) if r["count"] else np.nan for r in rows])
        assert np.isfinite(y).sum()==summary[key]["observed_weeks"]
        ratio=manifest["population"][loc]/manifest["population"]["32"]
        if not np.isfinite(y).any():
            yield (ref,loc,"complete" if k==0 else f"actual_delay_{k}",y,ratio)
            continue
        if k:
            yield ref,loc,f"actual_delay_{k}",y,ratio
        else:
            for scenario,masked in masks(y):
                yield ref,loc,scenario,masked,ratio

def key(j):return "__".join(j[:3])

def compute(job):
    ref,loc,scenario,y,ratio=job
    obs=np.flatnonzero(np.isfinite(y))
    if not len(obs):
        return {"key":key(job),"excluded":True,"reason":"No forecast-time observations","rows":[]}
    settings=replace(Settings(),phi=4./ratio,count_offset=.5/ratio)
    normalized=y/ratio
    predictions={"persistence":persistence(y),"log_trend":log_trend(y)}
    predictions["mlp"],mlp_failed=mlp(y)
    values={m:[] for m in ("strict_ode","weak_ode","dinn")}
    records=[]
    for i,seed in enumerate(SEEDS):
        warm=None
        for model in values:
            f=None;error=None;start=time.monotonic()
            try:
                if model=="strict_ode":
                    f=ode_fit(normalized,False,i,settings)
                    warm=f if f["accepted"] else None
                elif model=="weak_ode":f=ode_fit(normalized,False,i,settings,True,warm)
                else:f=neural_fit(normalized,False,i,settings,warm)
                if f["accepted"]: values[model].append(f["prediction"]*ratio)
            except (RuntimeError,ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                error=str(exc)
            result={k:v for k,v in (f or {}).items() if k not in ("trajectory","train_mu")}
            records.append({"model":model,"start":i,"seed":seed,"error":error,"seconds":time.monotonic()-start,**result})
    failed={"mlp":mlp_failed}
    for model,estimates in values.items():
        failed[model]=not bool(estimates)
        predictions[model]=np.median(estimates,axis=0) if estimates else predictions["persistence"]
    rows=[]
    for model,pred in predictions.items():
        assert len(pred)==3 and np.isfinite(pred).all()
        for h,v in enumerate(pred,1):
            rows.append({"reference_date":ref,"location":loc,"scenario":scenario,"model":model,
                         "horizon":h,"target_end_date":str(date.fromisoformat(ref)+timedelta(weeks=h)),
                         "forecast":float(v),"fallback":failed.get(model,False),
                         "accepted_starts":len(values[model]) if model in values else None,
                         "observed_weeks":len(obs),"last_observation_age_weeks":12-int(obs[-1]),
                         "input_hash":digest(y)})
    return {"key":key(job),"excluded":False,"rows":rows,"diagnostics":records,"population_ratio":ratio,"settings":asdict(settings)}

def main():
    p=argparse.ArgumentParser();p.add_argument("--season",choices=["validation","holdout"],required=True)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args();season=args.season
    folder=OUT/season;folder.mkdir(exist_ok=True)
    jobs=list(windows(season));keys=[key(j) for j in jobs]
    assert len(keys)==len(set(keys)) and keys
    files=[Path(__file__).resolve(),ROOT/"src/flusight_geo.py",ROOT/"src/flusight_geo_neural.py",
           ROOT/"src/lagged_mlp.py",ROOT/"scripts/run_flusight_revision_stable.py",
           ROOT/"docs/flusight_pilot/frozen_evaluation_2026-12-23.md",
           DATA/f"{season}_inputs.csv",DATA/f"{season}_inputs.json",DATA/"verified_rounds.json"]
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files}
    if season=="holdout":
        gate=json.loads((OUT/"validation_gate.json").read_text())
        assert gate["passed"] and gate["frozen_source_hashes"]=={k:hashes[k] for k in gate["frozen_source_hashes"]}
    manifest={"season":season,"keys":keys,"source_hashes":hashes}
    mpath=folder/"manifest.json"
    if mpath.exists():assert json.loads(mpath.read_text())==manifest
    mpath.write_text(json.dumps(manifest,indent=2)+"\n")
    pending=[j for j in jobs if not (folder/(key(j)+".json")).exists()]
    print(season,len(pending),"pending of",len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(compute,pending),1):
            dest=folder/(result["key"]+".json");tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,default=json_value,separators=(",",":"))+"\n")
            tmp.replace(dest)
            if i%25==0 or i==len(pending):print(i,len(pending),flush=True)
    assert all((folder/(k+".json")).exists() for k in keys)
    # Store a compact separate fingerprint before opening any seasonal truth.
    all_hashes={k:sha(folder/(k+".json")) for k in keys}
    (folder/"prediction_hashes.json").write_text(json.dumps(all_hashes,sort_keys=True,indent=2)+"\n")
    print("Forecasts complete, no truth read.",flush=True)
if __name__=="__main__":main()
