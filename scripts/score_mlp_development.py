"""Add the count-only neural comparator on frozen development inputs."""
import csv,sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.lagged_mlp import predict
from concurrent.futures import ProcessPoolExecutor
OUT=ROOT/"results/flusight_revision_stable"
def run(path):
    d=json.loads(path.read_text())
    pred,fallback=predict(np.array(d["counts"],dtype=float))
    ref=d["results"][0]["reference_date"];scenario=d["results"][0]["scenario"]
    return [(ref,scenario,h,float(v),bool(fallback)) for h,v in enumerate(pred,1)]
if __name__=="__main__":
    paths=sorted((OUT/"jobs").glob("*__constant__primary.json"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        groups=list(pool.map(run,paths))
    truth={(r["reference_date"],int(r["horizon"])):float(r["count"]) for r in csv.DictReader((ROOT/"data/flusight_pilot/truth_dev.csv").open())}
    rows=[{"reference_date":ref,"scenario":s,"horizon":h,"forecast":p,"fallback":f,"absolute_error":abs(p-truth[ref,h])}
          for group in groups for ref,s,h,p,f in group]
    with (OUT/"mlp_development.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(len(rows),np.mean([r["absolute_error"] for r in rows]),np.mean([r["fallback"] for r in rows]))
