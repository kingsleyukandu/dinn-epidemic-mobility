"""Pre-score review addendum: fresh-only and best-objective sensitivities.

These descriptive analyses do not replace the frozen all-origin estimates.
"""
import csv,json
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/flusight_evaluation"
def read(p):return list(csv.DictReader(p.open()))
def save(p,rows):
    if not rows:return
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(season):
    manifest=json.loads((ROOT/"data/flusight_evaluation"/f"{season}_inputs.json").read_text())
    fresh=set();ages=[]
    for r in manifest["windows"]:
        if r["delay"]:continue
        ref,loc=r["reference_date"],r["location"]
        latest=r["latest_input"]; expected=str(date.fromisoformat(ref)-timedelta(weeks=1))
        if latest==expected:fresh.add((ref,loc))
        ages.append({"reference_date":ref,"location":loc,"latest_input":latest,"expected_latest":expected,
                     "observed_weeks":r["observed_weeks"],"fresh":latest==expected})
    save(OUT/f"{season}_input_age.csv",ages)
    scored=read(OUT/f"{season}_scored.csv")
    targets={(r["reference_date"],r["location"],r["horizon"]):float(r["truth"]) for r in scored}
    medians={(r["reference_date"],r["location"],r["scenario"],r["model"],r["horizon"]):float(r["forecast"]) for r in scored}
    fresh_results=defaultdict(list);official={}
    for r in scored:
        if r["scenario"]=="complete" and (r["reference_date"],r["location"]) in fresh:
            fresh_results[(r["location"],r["model"])].append(float(r["absolute_error"]))
    for r in read(OUT/f"{season}_cdc_medians.csv"):
        k=(r["reference_date"],r["location"],r["horizon"])
        if k[:2] in fresh:fresh_results[(r["location"],r["model"])].append(float(r["absolute_error"]))
        if r["model"]=="FluSight-baseline":
            p=medians[k[:2]+("complete","persistence",k[2])]
            official[k]={"reference_date":k[0],"location":k[1],"horizon":k[2],"fresh":k[:2] in fresh,
                         "local_persistence":p,"cdc_baseline":float(r["forecast"]),"difference":float(r["forecast"])-p}
    save(OUT/f"{season}_fresh_only.csv",[{"location":k[0],"model":k[1],"n":len(v),"mae":float(np.mean(v))} for k,v in sorted(fresh_results.items())])
    save(OUT/f"{season}_baseline_vintage_check.csv",list(official.values()))
    # Each job contains accepted latent-fit diagnostics. Select smallest
    # training objective, not smallest forecast error; never change primary.
    results=defaultdict(list);spread=defaultdict(list)
    folder=OUT/season
    for k in json.loads((folder/"manifest.json").read_text())["keys"]:
        d=json.loads((folder/(k+".json")).read_text())
        if d["excluded"]:continue
        ref,loc,scenario=k.split("__");ratio=d["population_ratio"]
        for model in ("strict_ode","weak_ode","dinn"):
            good=[r for r in d["diagnostics"] if r["model"]==model and r.get("accepted")]
            if good:
                best=min(good,key=lambda r:r["objective"]);prediction=np.array(best["prediction"])*ratio
                ranges=np.ptp(np.array([r["prediction"] for r in good])*ratio,axis=0)
            else:
                prediction=np.array([medians[(ref,loc,scenario,model,str(h))] for h in (1,2,3)])
                ranges=np.full(3,np.nan)
            for h,p,s in zip((1,2,3),prediction,ranges):
                key=(ref,loc,str(h))
                if key not in targets:continue
                group=(loc,scenario,model)
                results[group].append(abs(p-targets[key]))
                if np.isfinite(s):spread[group].append(s)
    out=[]
    for (loc,scenario,model),err in sorted(results.items()):
        sp=spread[(loc,scenario,model)]
        out.append({"location":loc,"scenario":scenario,"model":model,
                    "n":len(err),"best_objective_mae":float(np.mean(err)),
                    "mean_accepted_start_range":float(np.mean(sp)) if sp else "",
                    "max_accepted_start_range":float(np.max(sp)) if sp else ""})
    save(OUT/f"{season}_best_objective_sensitivity.csv",out)
    print(season,len(fresh),"fresh reference-state windows",len(official),"matched CDC baseline values",flush=True)
if __name__=="__main__":
    for season in ("validation","holdout"):run(season)
