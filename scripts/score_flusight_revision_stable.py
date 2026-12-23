"""Separate development scoring executable; never invoked by forecast code."""
import argparse
import csv
from collections import defaultdict
from datetime import date,timedelta
import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/flusight_revision_stable"
MODELS=("persistence","log_trend","strict_ode","weak_ode","dinn")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def score(phase):
    manifest=json.loads((OUT/f"{phase}_manifest.json").read_text())
    for name,h in manifest["source_hashes"].items():
        assert sha(ROOT/name)==h, "Changed source: "+name
    rows=[]
    pred_hashes={}
    for key in manifest["expected"]:
        path=OUT/"jobs"/(key+".json")
        pred_hashes[key]=sha(path)
        item=json.loads(path.read_text())
        group=item["results"]
        assert len(group)==15 and {(r["model"],r["horizon"]) for r in group}=={(m,h) for m in MODELS for h in (1,2,3)}
        for r in group:
            assert r["target_end_date"]==str(date.fromisoformat(r["reference_date"])+timedelta(weeks=r["horizon"]))
            assert np.isfinite(r["forecast"])
        rows.extend(group)
    truth={(r["reference_date"],int(r["horizon"])):float(r["count"])
           for r in csv.DictReader((ROOT/"data/flusight_pilot/truth_dev.csv").open())}
    assert len(truth)==21 and all(np.isfinite(list(truth.values())))
    groups=defaultdict(list)
    for r in rows:
        key=(r["family"],r["variant"],r["scenario"],r["model"])
        err=r["forecast"]-truth[(r["reference_date"],r["horizon"])]
        for h in ("all",r["horizon"]): groups[key+(h,)].append((err,r["fallback"]))
    metrics=[]
    for (family,variant,scenario,model,h),values in sorted(groups.items(),key=lambda p:str(p[0])):
        e=np.array([v[0] for v in values]); fail=np.array([v[1] for v in values])
        metrics.append({"family":family,"variant":variant,"scenario":scenario,"model":model,"horizon":h,
                        "n":len(e),"mae":float(abs(e).mean()),"rmse":float(np.sqrt((e**2).mean())),
                        "fallback_fraction":float(fail.mean()),
                        "successful_mae":float(abs(e[~fail]).mean()) if (~fail).any() else ""})
    assert all(sha(OUT/"jobs"/(key+".json"))==h for key,h in pred_hashes.items())
    with (OUT/f"{phase}_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    print(f"{phase}: scored {len(rows)} forecasts, {len(metrics)} metric rows.")
    return metrics

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--phase",choices=["fixed","random","sensitivity"],required=True)
    score(p.parse_args().phase)
