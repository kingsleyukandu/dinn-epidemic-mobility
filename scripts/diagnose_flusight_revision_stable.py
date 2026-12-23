"""Development identifiability and exact repeatability checks."""
import csv,json,sys,subprocess,tempfile,shutil,hashlib
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.flusight_revision_stable import *
from scripts.run_flusight_revision_stable import load_windows,compute,json_value,SET
OUT=ROOT/"results/flusight_revision_stable"

def profile(job):
    ref,y,D,theta=job
    fits=[]
    for i in range(3):
        try:
            f=ode_fit(y,True,i,SET,profile_D=D,profile_theta=theta)
            if f["accepted"]: fits.append(f)
        except (RuntimeError,ValueError,FloatingPointError): pass
    if not fits: return {"reference_date":ref,"D":D,"theta":theta,"accepted":False}
    f=min(fits,key=lambda x:x["objective"])
    return {"reference_date":ref,"D":D,"theta":theta,"accepted":True,
            "objective":f["objective"],"prediction":f["prediction"].tolist()}

def main():
    cases=[(ref,y,float(D),float(theta)) for ref,y in load_windows()
           for D in np.geomspace(100,1e7,11) for theta in (-.1,-.05,0.,.05,.1)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        profiles=list(pool.map(profile,cases))
    (OUT/"joint_profiles.json").write_text(json.dumps(profiles,indent=2)+"\n")
    # Run a fresh forecast in a sandbox with no truth file, then with a fake
    # future truth file. Compare prediction records (not runtimes).
    origin,y=next(load_windows())
    with tempfile.TemporaryDirectory() as name:
        dest=Path(name)
        for folder in ("src","scripts","data/flusight_pilot"):
            (dest/folder).mkdir(parents=True)
        for f in ("src/flusight_revision.py","src/flusight_revision_stable.py","scripts/run_flusight_revision_stable.py"):
            shutil.copy(ROOT/f,dest/f)
        code=("import json,sys,numpy as np;from scripts.run_flusight_revision_stable import compute,SET,json_value;"
              f"r=compute(({origin!r},'canary',np.array({y.tolist()!r}),False,'primary',SET,False));"
              "print(json.dumps(r['results'],sort_keys=True,default=json_value))")
        a=subprocess.check_output([sys.executable,"-c",code],cwd=dest)
        (dest/"data/flusight_pilot/truth_dev.csv").write_text("reference_date,horizon,count\n2099-01-01,1,999999999\n")
        b=subprocess.check_output([sys.executable,"-c",code],cwd=dest)
        assert a==b
    (OUT/"forecast_canary.json").write_text(json.dumps({"origin":origin,"comparison":"fresh process, truth absent vs fake future truth",
               "identical":True,"sha256":hashlib.sha256(a).hexdigest()},indent=2)+"\n")
    print("Profiles",len(profiles),"; forecast canary passed",flush=True)

if __name__=="__main__": main()
