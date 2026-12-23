"""Score frozen point forecasts only after every forecast is written and hashed."""
import argparse,csv,io,json,hashlib,sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_flusight_evaluation import get,parse,RAW,sha as byte_sha
from scripts.run_flusight_evaluation import sha,MODELS
DATA=ROOT/"data/flusight_evaluation";OUT=ROOT/"results/flusight_evaluation"
# Public hub revision recorded before scoring, December 23, 2026.
HUB_COMMIT="d4c04cd18ce739e98fd36d957c2cf0778b10f344"
ARCHIVE={"validation":"2025-07-19","holdout":"2026-07-04"}
HOLDOUT_SHA="901f542a4ddfdb0cda05b2a1a29228f31a1c80ab4354e6c8a051b73c20d773b9"

def save(path,rows):
    assert rows
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def score(season):
    folder=OUT/season
    manifest=json.loads((folder/"manifest.json").read_text())
    for path,h in manifest["source_hashes"].items():assert sha(ROOT/path)==h
    hashes=json.loads((folder/"prediction_hashes.json").read_text())
    assert set(hashes)==set(manifest["keys"])
    rows=[];excluded=[]
    for k,hashvalue in hashes.items():
        p=folder/(k+".json")
        assert sha(p)==hashvalue
        record=json.loads(p.read_text())
        assert record["key"]==k
        if record["excluded"]:
            excluded.append({"key":k,"reason":record["reason"]});continue
        group=record["rows"]
        assert len(group)==len(MODELS)*3 and {(r["model"],r["horizon"]) for r in group}=={(m,h) for m in MODELS for h in (1,2,3)}
        for r in group:
            assert r["target_end_date"]==str(date.fromisoformat(r["reference_date"])+timedelta(weeks=r["horizon"]))
            assert np.isfinite(r["forecast"]) and r["forecast"]>=0
        rows.extend(group)
    assert rows
    info=json.loads((DATA/f"{season}_inputs.json").read_text())
    states=info["states"];pop=info["population"]
    truth_url=f"{RAW}/{HUB_COMMIT}/auxiliary-data/target-data-archive/target-hospital-admissions_{ARCHIVE[season]}.csv"
    data=get(truth_url)
    if season=="holdout":assert byte_sha(data)==HOLDOUT_SHA,"Unexpected holdout archive bytes"
    truth=parse(data,states)
    scored=[];missing=set()
    for r in rows:
        y=truth[r["location"]].get(date.fromisoformat(r["target_end_date"]),np.nan)
        if not np.isfinite(y):
            missing.add((r["reference_date"],r["location"],r["horizon"]));continue
        r={**r,"truth":float(y),"absolute_error":abs(r["forecast"]-y),
           "signed_error":r["forecast"]-y}
        scored.append(r)
    assert scored
    save(OUT/f"{season}_scored.csv",scored)
    # Secondary archived CDC forecasts: only compare on complete-input keys.
    def cdc_forecasts(job):
        ref,model=job
        url=f"{RAW}/{HUB_COMMIT}/model-output/{model}/{ref}-{model}.csv"
        try:raw=get(url)
        except OSError as exc:return [],{"reference_date":ref,"model":model,"url":url,"error":str(exc)}
        result=[]
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            if row.get("target")!="wk inc flu hosp" or row["location"].zfill(2) not in states:continue
            if row.get("output_type")!="quantile":continue
            if float(row["output_type_id"])!=.5:continue
            h=int(row["horizon"]);loc=row["location"].zfill(2)
            if h not in (1,2,3):continue
            d=date.fromisoformat(ref)+timedelta(weeks=h)
            assert str(d)==row["target_end_date"]
            y=truth[loc].get(d,np.nan);p=float(row["value"])
            if np.isfinite(y) and np.isfinite(p):
                result.append({"reference_date":ref,"location":loc,"scenario":"complete",
                               "model":model,"horizon":h,"forecast":p,"truth":y,"absolute_error":abs(p-y)})
        return result,{"reference_date":ref,"model":model,"url":url,"sha256":byte_sha(raw),"n":len(result)}
    complete={(r["reference_date"],r["location"],r["horizon"]) for r in scored if r["scenario"]=="complete"}
    cdc=[];sources=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for estimates,source in pool.map(cdc_forecasts,[(ref,model) for ref in info["references"] for model in ("FluSight-baseline","FluSight-ensemble")]):
            cdc.extend(e for e in estimates if (e["reference_date"],e["location"],e["horizon"]) in complete)
            sources.append(source)
    if cdc:save(OUT/f"{season}_cdc_medians.csv",cdc)
    metric_groups=defaultdict(list)
    for r in scored:
        group=(r["location"],r["scenario"],r["model"])
        for h in (r["horizon"],"all"):metric_groups[group+(h,)].append(r)
    metrics=[]
    for (loc,scenario,model,h),group in sorted(metric_groups.items(),key=lambda v:str(v[0])):
        err=np.array([r["signed_error"] for r in group]);fail=np.array([r["fallback"] for r in group],bool)
        # Denominator is a pre-filing population reference, not an infection count.
        mae=float(abs(err).mean())
        metrics.append({"location":loc,"scenario":scenario,"model":model,"horizon":h,"n":len(group),
                        "mae":mae,"mae_per100k":mae*1e5/pop[loc],"rmse":float(np.sqrt((err**2).mean())),
                        "fallback_fraction":float(fail.mean()),"successful_mae":float(abs(err[~fail]).mean()) if (~fail).any() else ""})
    save(OUT/f"{season}_metrics.csv",metrics)
    pair={(r["reference_date"],r["location"],r["scenario"],r["horizon"],r["model"]):r["absolute_error"] for r in scored}
    paired=[]
    for r in scored:
        if r["model"]!="dinn":continue
        k=(r["reference_date"],r["location"],r["scenario"],r["horizon"])
        paired.append({"reference_date":k[0],"location":k[1],"scenario":k[2],"horizon":k[3],
                "dinn_minus_persistence":r["absolute_error"]-pair[k+("persistence",)],
                "dinn_minus_strict_ode":r["absolute_error"]-pair[k+("strict_ode",)]})
    save(OUT/f"{season}_paired.csv",paired)
    assert all(sha(folder/(k+".json"))==h for k,h in hashes.items())
    audit={"truth_url":truth_url,"truth_sha256":byte_sha(data),"prediction_hashes_verified":len(hashes),
           "scored_rows":len(scored),"excluded_jobs":excluded,"missing_truth_keys":sorted(missing),"cdc_sources":sources}
    (OUT/f"{season}_score_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(season,len(scored),"scored forecasts",len(excluded),"excluded jobs",len(missing),"missing truth keys",flush=True)
    if season=="validation":
        # Operational reliability, not whether DINN is more accurate, is the
        # gate for opening holdout. This criterion was set before scoring.
        fallback={m:float(np.mean([r["fallback"] for r in scored if r["model"]==m])) for m in MODELS}
        passed=(not missing and fallback["dinn"]<=.10 and fallback["strict_ode"]<=.10)
        frozen={k:v for k,v in manifest["source_hashes"].items() if not k.endswith("_inputs.csv") and not k.endswith("_inputs.json")}
        (OUT/"validation_gate.json").write_text(json.dumps({"passed":bool(passed),"fallback_rates":fallback,
                        "frozen_source_hashes":frozen,"scoring_code_sha256":sha(Path(__file__))},indent=2)+"\n")
        print("Validation reliability gate",passed,fallback,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--season",choices=["validation","holdout"],required=True)
    score(p.parse_args().season)
