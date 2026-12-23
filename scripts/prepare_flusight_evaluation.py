"""Download only forecast-time inputs for the selected frozen season."""
import argparse,csv,io,json,hashlib,time
from concurrent.futures import ThreadPoolExecutor
from datetime import date,datetime,timedelta
from urllib.request import urlopen
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/flusight_evaluation"
RAW="https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub"
POP_COMMIT="48ed6f6bdaaca7db6dc825f4e68fd9f0445689cd"
STATES=("32","06","04","49","48","12","36")
def get(url):
    for attempt in range(3):
        try:
            with urlopen(url,timeout=30) as r: return r.read()
        except OSError:
            if attempt==2: raise
            time.sleep(2*(attempt+1))
def sha(raw): return hashlib.sha256(raw).hexdigest()
def parse(raw,states):
    result={s:{} for s in states}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        loc=r["location"].zfill(2)
        if loc not in result: continue
        d=date.fromisoformat(r.get("date") or r["target_end_date"])
        if d.weekday()!=5 or d in result[loc]: raise ValueError("Invalid or duplicate date")
        value=r["value"];v=float(value) if value not in ("","NA","NaN") else np.nan
        if np.isinf(v) or v<0: raise ValueError("Invalid count")
        result[loc][d]=v
    return result

def main(season):
    plan=json.loads((OUT/"verified_rounds.json").read_text())
    refs=[date.fromisoformat(x) for x in plan["rounds"][season]]
    states=("32",) if season=="validation" else STATES
    candidates={date.fromisoformat(m["reference_date"]):m for m in plan["candidates"]}
    verified={p["pr_number"]:p for p in plan["verified"]}
    dates=sorted({r-timedelta(weeks=k) for r in refs for k in range(4)})
    def acquire(ref):
        m=candidates[ref];p=verified[m["pr_number"]]
        assert p["merged"] and p["merge_commit_sha"]==m["candidate_commit"]
        assert datetime.fromisoformat(p["merged_at"])<=datetime.fromisoformat(m["cutoff"])
        url=f"{RAW}/{m['candidate_commit']}/target-data/target-hospital-admissions.csv"
        data=get(url)
        return ref,{**m,"pr_url":p["url"],"merged_at":p["merged_at"],"sha256":sha(data),"source_url":url},parse(data,states)
    with ThreadPoolExecutor(max_workers=6) as pool:
        fetched={r:(m,x) for r,m,x in pool.map(acquire,dates)}
    pop_url=f"{RAW}/{POP_COMMIT}/auxiliary-data/locations.csv";praw=get(pop_url)
    population={r["location"].zfill(2):int(r["population"]) for r in csv.DictReader(io.StringIO(praw.decode())) if r["location"].zfill(2) in STATES}
    assert len(population)==7 and all(v>0 for v in population.values())
    rows=[];summary=[]
    for ref in refs:
        for k in range(4):
            earlier=ref-timedelta(weeks=k)
            m,data=fetched[earlier]
            for s in states:
                count=[];window=[ref-timedelta(weeks=12-i) for i in range(12)]
                for day in window:
                    v=data[s].get(day,np.nan) if day<=earlier-timedelta(weeks=1) else np.nan
                    count.append(v)
                    rows.append({"reference_date":str(ref),"location":s,"delay":k,
                                 "week_end":str(day),"count":float(v) if np.isfinite(v) else ""})
                seen=np.flatnonzero(np.isfinite(count))
                summary.append({"reference_date":str(ref),"location":s,"delay":k,"observed_weeks":len(seen),
                                "latest_input":str(window[seen[-1]]) if len(seen) else None,
                                "source_reference":str(earlier)})
    with (OUT/f"{season}_inputs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    manifest={"season":season,"references":[str(r) for r in refs],"states":states,
              "sources":[m for m,x in fetched.values()],"windows":summary,
              "population":population,"population_url":pop_url,"population_sha256":sha(praw)}
    (OUT/f"{season}_inputs.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(season,len(rows),"rows,",len(summary),"date/state/vintage windows.",
          sum(x["observed_weeks"]==0 for x in summary),"unavailable.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--season",choices=["validation","holdout"],required=True)
    main(p.parse_args().season)
