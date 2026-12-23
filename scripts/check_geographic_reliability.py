"""Score-blind checks of scale and multi-state fitting on pre-holdout inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from datetime import date,timedelta
from dataclasses import replace
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_flusight_evaluation import get,parse,sha,STATES
from scripts.run_flusight_evaluation import compute
from src.flusight_geo_neural import Settings,ode_fit,neural_fit
from src.flusight_geo import rk_path,exact_forecast
OUT=ROOT/"results/flusight_evaluation"

def main():
    manifest=json.loads((ROOT/"data/flusight_evaluation/validation_inputs.json").read_text())
    pop=manifest["population"]
    sources={s["reference_date"]:s for s in manifest["sources"]}
    jobs=[]
    for ref in ("2025-02-01","2025-04-05","2025-05-31"):
        s=sources[ref]
        raw=get(s["source_url"]);assert sha(raw)==s["sha256"]
        vals=parse(raw,STATES)
        for loc in STATES:
            counts=np.array([vals[loc].get(date.fromisoformat(ref)-timedelta(weeks=12-i),np.nan) for i in range(12)])
            jobs.append((ref,loc,"score_blind",counts,pop[loc]/pop["32"]))
    with ProcessPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(compute,jobs))
    records=[]
    for r in results:
        record={"key":r["key"],"excluded":r["excluded"],
                "fallback_methods":[x["model"] for x in r["rows"] if x["horizon"]==1 and x["fallback"]]}
        records.append(record)
    # Known synthetic trajectory scales, same per-capita physical process.
    y,path,ok=rk_path(np.log([1.12,45.]),1e4,0.,.25,np.zeros((12,2)),96)
    target=exact_forecast(path[-1],1e4,0.,12,.25)
    for ratio in (1.,pop["06"]/pop["32"],pop["48"]/pop["32"]):
        # Fits operate on normalized counts and a physically scaled data loss.
        set=replace(Settings(),phi=4/ratio,count_offset=.5/ratio)
        st=ode_fit(y,False,0,set)
        nn=neural_fit(y,False,0,set,st)
        records.append({"synthetic_ratio":ratio,"strict_accepted":st["accepted"],
                        "neural_accepted":nn["accepted"],
                        "strict_relative_error":float(np.max(abs(st["prediction"]-target)/(1+target))),
                        "neural_relative_error":float(np.max(abs(nn["prediction"]-target)/(1+target)))})
    (OUT/"geographic_score_blind_checks.json").write_text(json.dumps(records,indent=2)+"\n")
    print(records)
if __name__=="__main__":main()
