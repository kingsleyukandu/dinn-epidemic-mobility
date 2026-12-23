"""Extra development-only sensitivity of feature representation."""
import json,sys,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.flusight_feature_sensitivity import neural_fit,ode_fit,Settings
from scripts.run_flusight_revision_stable import load_windows
OUT=ROOT/"results/flusight_revision_stable"
VARIANTS=[
    ("rank8",dict(feature_count=8)),("rank24",dict(feature_count=24)),
    ("svd_1e4",dict(svd_cutoff=1e-4)),("svd_1e6",dict(svd_cutoff=1e-6)),
    ("scale_half",dict(feature_scale=.5)),("scale_double",dict(feature_scale=2.))]
rows=[]
for ref,y in load_windows():
    for variant,kwargs in VARIANTS:
        fits=[];seed_results=[]
        for index in range(3):
            st=ode_fit(y,False,index,Settings())
            f=neural_fit(y,False,index,Settings(),st,**kwargs)
            seed_results.append({"accepted":f["accepted"],"objective":f["objective"],"prediction":f["prediction"].tolist()})
            if f["accepted"]:fits.append(f["prediction"])
        p=np.median(fits,axis=0) if fits else np.repeat(y[-1],3)
        rows.append({"reference_date":ref,"variant":variant,"prediction":p.tolist(),"accepted_starts":len(fits),"fits":seed_results})
(OUT/"feature_sensitivity.json").write_text(json.dumps(rows,indent=2)+"\n")
# Score only this development-only diagnostic after collecting all forecasts.
truth={(r["reference_date"],int(r["horizon"])):float(r["count"]) for r in csv.DictReader((ROOT/"data/flusight_pilot/truth_dev.csv").open())}
for variant,_ in VARIANTS:
    group=[r for r in rows if r["variant"]==variant]
    err=[abs(p-truth[(r["reference_date"],h)]) for r in group for h,p in enumerate(r["prediction"],1)]
    print(variant,float(np.mean(err)),sum(r["accepted_starts"]==0 for r in group),flush=True)
