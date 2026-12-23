"""Pre-specified synthetic misspecification and depletion-profile diagnostics.

These examples are exploratory model checks, separate from real-data skill.
No parameters or results are used to select the development forecasts.
"""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.flusight_models import integrate, strict_fit, weak_fit, dinn_fit, SEEDS
from scripts.run_flusight_pilot import predict_window, read_inputs

OUT=ROOT/"results/flusight_pilot"


def summarize(preds,truth):
    return {name:{"forecast":values.tolist(),
                  "mae":float(np.mean(np.abs(values-truth)))}
            for name,values in preds.items()}


def main():
    rng=np.random.default_rng(814)
    curve,_=integrate(np.log([1.25,.025]),np.log(.08),16)
    w=np.arange(16)
    scenarios={
        "poisson_noise":rng.poisson(350*curve).astype(float),
        "accelerating_onset":3*np.exp(.025*w*w),
        "two_waves":4+65*np.exp(-.5*((w-4)/1.7)**2)+85*np.exp(-.5*((w-12)/2)**2),
        "reporting_ramp":350*curve*np.clip(.35+.055*w,.35,1),
    }
    diagnostics={}
    for name,values in scenarios.items():
        # Counts only; no knowledge of generator in estimation.
        pred,records=predict_window(values[:12])
        diagnostics[name]={"observations":values[:12].tolist(),
                           "truth":values[13:16].tolist(),
                           "results":summarize(pred,values[13:16]),
                           "fits":records}
        print(name,flush=True)
        (OUT/"synthetic_misspecification.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
    # An early, nearly flat trajectory may support quite different depletion rates.
    profile_cases={"near_flat":np.full(12,10.0)}
    profile_cases.update(dict(read_inputs()))
    profiles={}
    for name,counts in profile_cases.items():
        profiles[name]=[]
        for a in np.geomspace(1e-5,1.0,13):
            fits=strict_fit(counts,profile_alpha=a)
            # Profiles minimize fitting objective across the fixed three starts,
            # not select seeds based on future score.
            fit=min(fits,key=lambda f:f.objective)
            profiles[name].append({"alpha":float(a),"data_loss":float(fit.data_loss),
                                   "objective":fit.objective,"forecast":fit.prediction.tolist()})
    (OUT/"depletion_profiles.json").write_text(json.dumps(profiles,indent=2)+"\n")
    print("profiles done",flush=True)

    # Check whether higher neural physics penalty approaches the strict ODE
    # for a correctly specified example. Optimization need not be monotone.
    counts=350*curve[:12]
    warm=strict_fit(counts)[0]
    checks=[]
    for penalty in (.1,1.,10.,100.):
        fit=dinn_fit(counts,warm,SEEDS[0],penalty=penalty)
        checks.append({"penalty":penalty,"data_loss":float(fit.data_loss),
                       "physics_loss":float(fit.equation_loss),
                       "forecast_gap_from_strict":float(np.max(np.abs(fit.prediction-warm.prediction)))})
    (OUT/"penalty_check.json").write_text(json.dumps(checks,indent=2)+"\n")
    print("penalty diagnostic done",flush=True)
    # Recovery-duration sensitivity on two development examples.
    sensitivity=[]
    for origin,counts in read_inputs():
        if origin not in ("2023-11-04","2024-01-20"): continue
        for gamma in (1/3,1/5):
            pred,records=predict_window(counts,gamma=gamma)
            sensitivity.append({"origin":origin,"gamma_per_day":gamma,
                                "forecast":{k:v.tolist() for k,v in pred.items()},
                                "fits":records})
    (OUT/"gamma_sensitivity.json").write_text(json.dumps(sensitivity,indent=2)+"\n")
    print("gamma sensitivity done",flush=True)

if __name__=="__main__":
    main()
