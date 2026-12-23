"""Fresh-process forecast canary for geographic scaling and MLP."""
import json,sys,tempfile,shutil,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=["src/flusight_geo.py","src/flusight_geo_neural.py","src/lagged_mlp.py",
       "src/flusight_revision.py","src/flusight_revision_stable.py",
       "scripts/run_flusight_evaluation.py","scripts/run_flusight_revision_stable.py"]
# A synthetic larger-state input (not holdout values).
code=("import numpy as np,json;from scripts.run_flusight_evaluation import compute,json_value;"
      "r=compute(('2025-02-01','06','canary',np.array([60,52,50,44,44,53,75,112,159,201,np.nan,320.]),12.,));"
      "print(json.dumps(r['rows'],sort_keys=True,default=json_value))")
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for f in files:
        target=p/f;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy(ROOT/f,target)
    one=subprocess.check_output([sys.executable,"-c",code],cwd=p)
    fake=p/"data/flusight_evaluation";fake.mkdir(parents=True)
    (fake/"holdout_truth.csv").write_text("reference_date,horizon,count\n2025-02-01,1,999999999\n")
    two=subprocess.check_output([sys.executable,"-c",code],cwd=p)
    assert one==two
result={"passed":True,"scope":"synthetic geographic-scale job and lagged MLP; truth absent vs fabricated", "sha256":hashlib.sha256(one).hexdigest()}
(ROOT/"results/flusight_evaluation/geographic_canary.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
