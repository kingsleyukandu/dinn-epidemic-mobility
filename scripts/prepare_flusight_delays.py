"""Retrieve earlier public development snapshots, independent of scoring truth."""
import csv,io,json,hashlib
from datetime import date,datetime,timedelta
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from prepare_flusight_pilot import read_nevada,window,cutoff,download,sha,ROUNDS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/flusight_revision"; OUT.mkdir(exist_ok=True)
API="https://api.github.com"
REPO="cdcepi/FluSight-forecast-hub"
RAW=f"https://raw.githubusercontent.com/{REPO}"
def api(path):
    with urlopen(Request(API+path,headers={"Accept":"application/vnd.github+json"}),timeout=30) as res:
        return json.load(res)

def snapshot_before(ref):
    end=cutoff(ref)
    beginning=end-timedelta(days=5)
    query=f"repo:{REPO} is:pr is:merged merged:{beginning.date()}..{end.date()}"
    response=api("/search/issues?"+urlencode({"q":query,"per_page":100}))
    candidates=[x for x in response["items"] if x.get("closed_at") and
                datetime.fromisoformat(x["closed_at"])<=end]
    if response["incomplete_results"] or response["total_count"]>100:
        raise RuntimeError("Incomplete search for "+str(ref))
    for x in sorted(candidates,key=lambda x:x["closed_at"],reverse=True):
        pr=api(f"/repos/{REPO}/pulls/{x['number']}")
        merged=pr.get("merged_at")
        if not merged or datetime.fromisoformat(merged)>end: continue
        commit=pr["merge_commit_sha"]
        url=f"{RAW}/{commit}/target-data/target-hospital-admissions.csv"
        raw=download(url)
        return {"earlier_reference":str(ref),"cutoff":end.isoformat(),"merged_at":merged,
                "pr_url":pr["html_url"],"commit":commit,"source_url":url,"sha256":sha(raw)},read_nevada(raw)
    raise RuntimeError("No verified pre-cutoff merge for "+str(ref))

def main():
    reqs=[(date.fromisoformat(ref),delay) for ref,*_ in ROUNDS for delay in (1,2,3)]
    earlier=sorted({orig-timedelta(weeks=delay) for orig,delay in reqs})
    sources={}; failures={}
    # Fetch sequentially so public API rate limits are respected.
    for ref in earlier:
        try:
            sources[ref]=snapshot_before(ref)
            print(ref,sources[ref][0]["pr_url"],flush=True)
        except Exception as exc:
            failures[str(ref)]=str(exc);print(ref,"unavailable",str(exc),flush=True)
    records=[]; metadata=[]
    for orig,delay in reqs:
        ref=orig-timedelta(weeks=delay)
        if ref not in sources: continue
        source,values=sources[ref]
        dates,counts=window(values,orig)
        # Never use a week later than the earlier cutoff's nominal latest week.
        counts=np.array([v if d<=ref-timedelta(weeks=1) else np.nan for d,v in zip(dates,counts)])
        if not np.isfinite(counts).any():
            failures[f"{orig}/{delay}"]="no overlapping observations";continue
        metadata.append({**source,"reference_date":str(orig),"delay":delay,"observed_weeks":int(np.isfinite(counts).sum())})
        records.extend({"reference_date":str(orig),"scenario":f"actual_delay_{delay}","week_end":str(d),
                        "count":float(v) if np.isfinite(v) else ""} for d,v in zip(dates,counts))
    if records:
        with (OUT/"actual_delay_inputs.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (OUT/"actual_delay_manifest.json").write_text(json.dumps({"rounds":metadata,"failures":failures},indent=2)+"\n")
    print(len(metadata),"of",len(reqs),"actual delay windows",flush=True)
if __name__=="__main__": main()
