"""Enumerate round cutoffs and candidate public merge commits, no target data."""
from datetime import date,datetime,timedelta
from zoneinfo import ZoneInfo
import subprocess,re,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HISTORY=ROOT.parent/"flusight-public-history"
OUT=ROOT/"data/flusight_evaluation";OUT.mkdir(exist_ok=True)
def weekly(first,last):
    current=date.fromisoformat(first)
    while current<=date.fromisoformat(last):
        yield current;current+=timedelta(weeks=1)
def cutoff(ref):
    return datetime.combine(ref-timedelta(days=3),datetime.min.time(),ZoneInfo("America/New_York"))+timedelta(hours=23)
def main():
    rounds={"validation":list(weekly("2025-02-01","2025-05-31")),
            "holdout":list(weekly("2025-11-22","2026-05-23"))}
    reqs={d-timedelta(weeks=k) for dates in rounds.values() for d in dates for k in range(4)}
    lines=subprocess.check_output(["git","log","--first-parent","--format=%H%x09%cI%x09%s","--grep=Merge pull request"],cwd=HISTORY,text=True).splitlines()
    merges=[]
    for line in lines:
        commit,when,title=line.split("\t",2)
        m=re.match(r"Merge pull request #(\d+)",title)
        if m: merges.append((datetime.fromisoformat(when),int(m.group(1)),commit))
    meta=[]
    for ref in sorted(reqs):
        end=cutoff(ref)
        times=[m for m in merges if m[0]<=end]
        when,number,commit=max(times)
        age=(end-when).total_seconds()/3600
        meta.append({"reference_date":str(ref),"cutoff":end.isoformat(),"candidate_commit":commit,
                     "pr_number":number,"commit_timestamp":when.isoformat(),"age_hours":age})
    (OUT/"candidate_rounds.json").write_text(json.dumps({"rounds":{k:[str(x) for x in v] for k,v in rounds.items()},"candidates":meta},indent=2)+"\n")
    print("Rounds", {k:len(v) for k,v in rounds.items()},"candidate merges",len(meta))
    print("Stale candidate merges (>24 hours)",[(m["reference_date"],round(m["age_hours"],1)) for m in meta if m["age_hours"]>24])
if __name__=="__main__": main()
