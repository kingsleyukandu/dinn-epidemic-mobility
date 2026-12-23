"""Re-download the seven pinned public input snapshots; never open truth."""
import csv,json
from datetime import date
from pathlib import Path
import numpy as np
from prepare_flusight_pilot import download,sha,read_nevada,window
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/flusight_pilot"
rows=list(csv.DictReader((DATA/"inputs.csv").open()))
out=[]
for m in json.loads((DATA/"input_manifest.json").read_text())["rounds"]:
    raw=download(m["source_url"])
    assert sha(raw)==m["source_sha256"]
    dates,counts=window(read_nevada(raw),date.fromisoformat(m["reference_date"]))
    source=[r for r in rows if r["reference_date"]==m["reference_date"]]
    assert [str(d) for d in dates]==[r["week_end"] for r in source]
    expected=np.array([float(r["count"]) if r["count"] else np.nan for r in source])
    assert np.array_equal(counts,expected,equal_nan=True)
    out.append({"reference_date":m["reference_date"],"sha256":sha(raw),"verified_rows":len(source)})
    print(out[-1],flush=True)
(ROOT/"results/flusight_revision_stable/input_audit.json").write_text(json.dumps(out,indent=2)+"\n")
