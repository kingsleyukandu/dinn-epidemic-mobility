"""Recheck pinned CDC source hashes and quantify later archive revisions."""
import json
from pathlib import Path
from datetime import date
import numpy as np
from prepare_flusight_pilot import download,read_nevada,window,sha

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/flusight_pilot"
manifest=json.loads((DATA/"input_manifest.json").read_text())
out=[]
for item in manifest["rounds"]:
    ref=date.fromisoformat(item["reference_date"])
    raw=download(item["source_url"])
    archive=download(item["archive_url"])
    if sha(raw)!=item["source_sha256"] or sha(archive)!=item["archive_sha256"]:
        raise ValueError("Snapshot changed since initial retrieval")
    dates,first=window(read_nevada(raw),ref)
    _,second=window(read_nevada(archive),ref)
    changes=[]
    for d,a,b in zip(dates,first,second):
        if not (a==b or np.isnan(a) and np.isnan(b)):
            changes.append({"week_end":str(d),"historical":None if np.isnan(a) else float(a),
                            "archive":None if np.isnan(b) else float(b)})
    out.append({"reference_date":str(ref),"n_differences":len(changes),"differences":changes})
    print(str(ref),len(changes),flush=True)
(ROOT/"results/flusight_pilot/vintage_audit.json").write_text(json.dumps(out,indent=2)+"\n")

# CDC's posted baseline medians provide an external check of the latest
# observation (the baseline is not an independent competitor here).
import csv
import io
from urllib.error import HTTPError
baseline_checks=[]
for item in manifest["rounds"]:
    ref=item["reference_date"]
    url=f"https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/{item['commit']}/model-output/FluSight-baseline/{ref}-FluSight-baseline.csv"
    try:
        baseline=download(url)
    except HTTPError as error:
        if error.code!=404: raise
        url=url.replace(item["commit"],"main")
        baseline=download(url)
    rows=csv.DictReader(io.StringIO(baseline.decode()))
    values=[float(r["value"]) for r in rows if r["location"].zfill(2)=="32"
            and r["target"]=="wk inc flu hosp" and float(r["output_type_id"])==.5
            and int(r["horizon"]) in (1,2,3)]
    historical=read_nevada(download(item["source_url"]))
    latest=historical[date.fromisoformat(item["latest_included"])]
    assert len(values)==3 and all(abs(v-latest)<=1 for v in values)
    baseline_checks.append({"reference_date":ref,"source_url":url,
                            "sha256":sha(baseline),"baseline_medians":values,
                            "latest_count":latest})
(ROOT/"results/flusight_pilot/baseline_check.json").write_text(json.dumps(baseline_checks,indent=2)+"\n")
print("All seven latest counts match the official baseline medians.")
