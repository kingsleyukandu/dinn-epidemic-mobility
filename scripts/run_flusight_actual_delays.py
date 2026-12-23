"""Evaluate actual older published snapshots without accessing scoring truth."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date,datetime,timedelta
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_flusight_revision_stable import compute,SET,job_key,json_value,sha,verify_gate,OUT
from scripts.score_flusight_revision_stable import score
DATA=ROOT/"data/flusight_revision"

def main():
    verify_gate()
    rows=list(csv.DictReader((DATA/"actual_delay_inputs.csv").open()))
    sources=json.loads((DATA/"actual_delay_manifest.json").read_text())
    jobs=[]
    for m in sources["rounds"]:
        ref=m["reference_date"];scenario=f"actual_delay_{m['delay']}"
        assert datetime.fromisoformat(m["merged_at"])<=datetime.fromisoformat(m["cutoff"])
        group=[r for r in rows if r["reference_date"]==ref and r["scenario"]==scenario]
        assert [r["week_end"] for r in group]==[str(date.fromisoformat(ref)-timedelta(weeks=12-i)) for i in range(12)]
        y=np.array([float(r["count"]) if r["count"] else np.nan for r in group])
        assert np.isfinite(y).sum()==m["observed_weeks"]
        for trend in (False,True): jobs.append((ref,scenario,y,trend,"primary",SET,False))
    assert jobs and len(jobs)==2*len(sources["rounds"])
    hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),
            ROOT/"src/flusight_revision.py",ROOT/"src/flusight_revision_stable.py",
            ROOT/"scripts/run_flusight_revision_stable.py",OUT/"gate.json",DATA/"actual_delay_inputs.csv",DATA/"actual_delay_manifest.json"]}
    expected=[job_key(*j[:2],j[3],j[4]) for j in jobs]
    (OUT/"actual_manifest.json").write_text(json.dumps({"expected":expected,"source_hashes":hashes},indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=6) as pool:
        for r in pool.map(compute,jobs):
            (OUT/"jobs"/(r["key"]+".json")).write_text(json.dumps(r,indent=2,default=json_value)+"\n")
            print(r["key"],flush=True)
    score("actual")
if __name__=="__main__": main()
