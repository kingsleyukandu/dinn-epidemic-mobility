"""Retrieve only the Nevada development windows from public CDC snapshots.

Each source is pinned to a public pull request merge before the deadline.
Merge timestamps are independent evidence of publication, unlike a Git
committer timestamp. Verify source bytes on repeat runs.
"""
import csv
import hashlib
import io
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.request import urlopen
from zoneinfo import ZoneInfo
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/flusight_pilot"
REPO="https://github.com/cdcepi/FluSight-forecast-hub"
RAW="https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub"
# Public merges during the corresponding forecast round, before the cutoff.
ROUNDS=[
    ("2023-11-04",173,"2023-11-01T22:27:37Z","48ed6f6bdaaca7db6dc825f4e68fd9f0445689cd"),
    ("2023-11-25",263,"2023-11-22T17:32:06Z","eafb8bc7a72bd5c1f449c03329271c1f68f45987"),
    ("2023-12-23",405,"2023-12-20T18:19:59Z","089384f82d79e6d114c187d28122c25c66f4ac6d"),
    ("2024-01-20",565,"2024-01-18T03:52:35Z","3e4861d48be593953d784b78b79170d9f4445163"),
    ("2024-02-17",680,"2024-02-14T23:58:38Z","a2c3d20d2d4d7d65a47905bf039c8bba677e91db"),
    ("2024-03-09",802,"2024-03-07T03:29:55Z","6e0e8c86fbf4eef3d33030e23046de64f3355dc1"),
    ("2024-04-06",936,"2024-04-04T02:58:32Z","1d68602d00577ec7678f59c968f68d4a35b12147"),
]
EXCLUSIONS=[{"reference_date":"2023-10-07",
             "reason":"Before official first forecast deadline, 2023-10-11."}]
# Official 2023/24 evaluation code points to this frozen seasonal truth.
TRUTH_URL=RAW+"/main/auxiliary-data/target-data-archive/target-hospital-admissions_2024-04-27.csv"
TRUTH_SHA="e1fd0418067fb0b5795541282e11823b042d2fd6ae2ddc26807cb782e742e628"

def download(url):
    with urlopen(url,timeout=35) as response:
        return response.read()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read_nevada(data):
    """Preserve missingness; return only unique Saturday NV observations."""
    rows=csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    observations={}
    for row in rows:
        if row["location"].zfill(2)!="32": continue
        week=date.fromisoformat(row.get("date") or row["target_end_date"])
        if week.weekday()!=5 or week in observations:
            raise ValueError(f"Invalid or repeated date: {week}")
        value=row["value"]
        observations[week]=float(value) if value not in ("","NA","NaN") else np.nan
        if observations[week]<0: raise ValueError("Negative observed count")
    return observations

def window(observations,reference):
    last=reference-timedelta(days=7)
    dates=[last-timedelta(weeks=11-i) for i in range(12)]
    return dates,np.array([observations.get(d,np.nan) for d in dates])

def cutoff(reference):
    return datetime.combine(reference-timedelta(days=3),datetime.min.time(),
                            ZoneInfo("America/New_York"))+timedelta(hours=23)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]; metadata=[]
    # Do not load scoring truth until the training file and manifest are saved.
    for ref,pr,merged,commit in ROUNDS:
        reference=date.fromisoformat(ref)
        timestamp=datetime.fromisoformat(merged)
        assert timestamp<=cutoff(reference)
        url=f"{RAW}/{commit}/target-data/target-hospital-admissions.csv"
        data=download(url)
        observations=read_nevada(data)
        dates,values=window(observations,reference)
        archive_url=f"{RAW}/main/auxiliary-data/target-data-archive/target-hospital-admissions_{ref}.csv"
        archive=download(archive_url)
        _,archived=window(read_nevada(archive),reference)
        latest=max(d for d,v in zip(dates,values) if np.isfinite(v))
        metadata.append({"reference_date":ref,"cutoff":cutoff(reference).isoformat(),
                         "pr_url":f"{REPO}/pull/{pr}","merged_at":merged,
                         "commit":commit,"source_url":url,"source_sha256":sha(data),
                         "archive_url":archive_url,"archive_sha256":sha(archive),
                         "window_matches_archive":bool(np.array_equal(values,archived,equal_nan=True)),
                         "latest_included":str(latest),
                         "observed_weeks":int(np.isfinite(values).sum())})
        records.extend({"reference_date":ref,"week_end":str(d),
                        "count":"" if not np.isfinite(v) else v}
                       for d,v in zip(dates,values))
        print(ref,"latest",latest,"archive matches",metadata[-1]["window_matches_archive"])
    save_csv("inputs.csv",records)
    (OUT/"input_manifest.json").write_text(json.dumps({"rounds":metadata,
                          "exclusions":EXCLUSIONS},indent=2)+"\n")
    truth=download(TRUTH_URL)
    if sha(truth)!=TRUTH_SHA: raise ValueError("Truth archive hash changed")
    observations=read_nevada(truth)
    scores=[]
    for ref,*_ in ROUNDS:
        for h in (1,2,3):
            target=date.fromisoformat(ref)+timedelta(weeks=h)
            scores.append({"reference_date":ref,"horizon":h,"target_end_date":str(target),
                           "count":observations[target]})
    save_csv("truth_dev.csv",scores)
    (OUT/"truth_manifest.json").write_text(json.dumps(
        {"source_url":TRUTH_URL,"sha256":TRUTH_SHA,
         "evaluation_code":"https://github.com/cdcepi/FluSight-manuscripts/blob/main/FluSight2023_24/flusight23_24_analytic.R",
         "scope":"development only"},indent=2)+"\n")

def save_csv(filename,rows):
    with (OUT/filename).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":
    main()
