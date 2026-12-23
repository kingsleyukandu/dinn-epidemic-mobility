"""Development gates. Synthetic cases do not load historical scoring truth."""
import hashlib
import json
import sys
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.flusight_revision import *
from src.flusight_revision_stable import neural_fit
from src.flusight_revision import rk_path, observed_window
torch.set_num_threads(1)
OUT=ROOT/"results/flusight_revision_stable"
OUT.mkdir(exist_ok=True)
SET=Settings()

def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checks():
    records=[]
    def record(name,passed,**details):
        records.append({"check":name,"passed":bool(passed),**details})
        print(records[-1],flush=True)
    # Independent daily and weekly equations and forecasting alignment.
    for theta in (0.,.07,-.04):
        D,g=1e4,.25; start=np.log([1.1,28.])
        mu,path,ok=rk_path(start,D,theta,g,np.zeros((12,2)),48)
        def daily(t,y):
            x,z,c=y; b=np.exp(theta*min(t/7,12))
            return [-g/D*b*x*z,(b*x-g)*z,b*x*z]
        sol=solve_ivp(daily,(0,112),[g*np.exp(start[0]),np.exp(start[1])/(7*g),0.],
                      t_eval=np.arange(17)*7,rtol=1e-11,atol=1e-12,max_step=.25)
        expected=np.diff(sol.y[2])
        predicted=np.r_[mu,exact_forecast(path[-1],D,theta,12,g)]
        err=max(np.max(abs(mu-expected[:12])),np.max(abs(predicted[-3:]-expected[13:16])))
        record(f"daily_weekly_{theta}",ok and err<.001,max_count_difference=float(err))
        # Simulated reporting delay: gap propagation from week 10, same target.
        truncated,states,ok=rk_path(start,D,theta,g,np.zeros((10,2)),48)
        def daily10(t,y):
            x,z,c=y; b=np.exp(theta*min(t/7,10))
            return [-g/D*b*x*z,(b*x-g)*z,b*x*z]
        s=solve_ivp(daily10,(0,112),[g*np.exp(start[0]),np.exp(start[1])/(7*g),0.],
                    t_eval=np.arange(17)*7,rtol=1e-11,atol=1e-12,max_step=.25)
        error=np.max(abs(exact_forecast(states[-1],D,theta,10,g)-np.diff(s.y[2])[13:16]))
        record(f"delay_alignment_{theta}",ok and error<.001,error=float(error))
    # A noise-free identifiable-enough numerical example, with independent starts.
    mu,path,ok=rk_path(np.log([1.15,35.]),1e4,0.,.25,np.zeros((12,2)),96)
    truth=exact_forecast(path[-1],1e4,0.,12,.25)
    for name in ("strict","weak","dinn"):
        strict=ode_fit(mu,False,0,SET)
        f=strict if name=="strict" else ode_fit(mu,False,0,SET,True,strict) if name=="weak" else neural_fit(mu,False,0,SET,strict)
        rel=float(np.max(abs(f["prediction"]-truth)/(1+truth)))
        record("exact_forecast_"+name,f["accepted"] and rel<.07,error=rel,diagnostics=f["diagnostics"])
    # An under-optimized fit must not pass based solely on finite predictions.
    strict=ode_fit(mu,False,1,SET)
    bad=neural_fit(mu,False,1,replace(SET,neural_maxiter=1,neural_refine=1),strict,cold=True)
    record("reject_unfinished_neural",not bad["accepted"],diagnostics=bad["diagnostics"])
    bad=ode_fit(mu,False,0,replace(SET,ode_max_nfev=1))
    record("reject_unfinished_ode",not bad["accepted"],diagnostics=bad["diagnostics"])
    # Misspecified/noisy stress: successful forecasts or explicit rejection.
    for name,initial,theta in [("prepeak",[1.08,20.],.04),("waning",[.91,180.],-.02)]:
        true,states,ok=rk_path(np.log(initial),1e4,theta,.25,np.zeros((12,2)),96)
        for stress in ("poisson","gap","reporting_ramp","two_wave"):
            y=np.random.default_rng(612).poisson(true).astype(float)
            if stress=="gap": y[-2:]=np.nan
            if stress=="reporting_ramp": y*=np.linspace(.5,1.4,12)
            if stress=="two_wave": y+=40*np.exp(-.5*((np.arange(12)-8)/1.5)**2)
            f=ode_fit(y,True,2,SET)
            record(f"{name}_{stress}_finite_or_flagged",np.isfinite(f["prediction"]).all(),accepted=f["accepted"])
    return records

if __name__=="__main__":
    gate=OUT/"gate.json"
    gate.unlink(missing_ok=True)
    records=checks()
    assert records
    hashes={str(p.relative_to(ROOT)):hash_file(p) for p in
            [Path(__file__).resolve(),ROOT/"src/flusight_revision.py",ROOT/"src/flusight_revision_stable.py",ROOT/"data/flusight_pilot/inputs.csv",ROOT/"data/flusight_pilot/input_manifest.json"]}
    gate.write_text(json.dumps({"checks":records,"hashes":hashes,"settings":asdict(SET)},indent=2,default=lambda x:x.item())+"\n")
    if not all(r["passed"] for r in records):
        raise SystemExit("Development gate failed")
