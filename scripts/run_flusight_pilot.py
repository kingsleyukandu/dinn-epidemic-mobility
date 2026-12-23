"""Fit the five local models, then score against separately frozen truth."""
import csv
import json
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
import sys
import time
from pathlib import Path
from datetime import date, timedelta
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.flusight_models import (SEEDS, GAMMA, strict_fit, weak_fit, dinn_fit,
                                persistence, log_trend, count_scale)

DATA=ROOT/"data/flusight_pilot"
OUT=ROOT/"results/flusight_pilot"
MASKS={"observed":(), "mask_two":(3,9)}
MODELS=("persistence","log_trend","strict_ode","weak_ode","dinn")


def read_inputs():
    rows=list(csv.DictReader((DATA/"inputs.csv").open()))
    origins=sorted(set(row["reference_date"] for row in rows))
    for origin in origins:
        window=[r for r in rows if r["reference_date"]==origin]
        dates=[date.fromisoformat(r["week_end"]) for r in window]
        last=date.fromisoformat(origin)-timedelta(weeks=1)
        assert dates==[last-timedelta(weeks=11-i) for i in range(12)]
        yield origin,np.array([float(r["count"]) if r["count"] else np.nan for r in window])


def predict_window(counts,gamma=GAMMA,penalty=1.0):
    """All models receive exactly the same 12-week masked input."""
    input_hash=hashlib.sha256(np.asarray(counts,dtype="<f8").tobytes()).hexdigest()
    fallback=persistence(counts)
    predictions={"persistence":fallback,"log_trend":log_trend(counts)}
    diagnostics=[]
    fit_lists={"strict_ode":[],"weak_ode":[],"dinn":[]}
    t=time.monotonic()
    try:
        warm_fits=strict_fit(counts,gamma)
    except (RuntimeError,ValueError,FloatingPointError) as error:
        warm_fits=[None]*len(SEEDS)
        strict_error=str(error)
    elapsed=(time.monotonic()-t)/len(SEEDS)
    for i,(seed,warm) in enumerate(zip(SEEDS,warm_fits)):
        for name in fit_lists:
            started=time.monotonic()
            failure=None
            try:
                if warm is None:
                    raise RuntimeError(strict_error)
                if name=="strict_ode":
                    fit=warm
                elif name=="weak_ode":
                    fit=weak_fit(counts,warm,penalty,gamma)
                else:
                    fit=dinn_fit(counts,warm,seed,penalty,gamma)
                if not fit.success or not np.isfinite(fit.prediction).all():
                    raise RuntimeError("Nonconverged or nonfinite forecast")
                prediction=fit.prediction
                details={"fit_data_loss":float(fit.data_loss),"equation_loss":float(fit.equation_loss),
                         "alpha":fit.alpha,"objective":fit.objective,
                         "start_state_forecast":fit.start_prediction.tolist(),
                         "final_log_state":fit.state.tolist(),"optimizer":fit.optimizer}
            except (RuntimeError,ValueError,FloatingPointError) as error:
                prediction=fallback
                failure=str(error)
                details={}
            details.update({"model":name,"run":i+1,"seed":seed if name=="dinn" else None,
                            "prediction":prediction.tolist(),"failure":failure,"input_hash":input_hash,
                            "seconds":elapsed if name=="strict_ode" else time.monotonic()-started})
            diagnostics.append(details)
            fit_lists[name].append(prediction)
    for name,values in fit_lists.items():
        predictions[name]=np.median(values,axis=0)
    return predictions,diagnostics


def score(predictions,truth):
    groups={}
    for row in predictions:
        key=(row["scenario"],row["model"],row["horizon"])
        value=truth[(row["reference_date"],row["horizon"])]
        groups.setdefault(key,[]).append(row["prediction"]-value)
        groups.setdefault((key[0],key[1],"all"),[]).append(row["prediction"]-value)
    output=[]
    for (scenario,model,horizon),errors in groups.items():
        output.append({"scenario":scenario,"model":model,"horizon":horizon,
                       "n":len(errors),"mae":float(np.mean(np.abs(errors))),
                       "rmse":float(np.sqrt(np.mean(np.square(errors))))})
    return output


def save_csv(path,rows):
    with path.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_window(job):
    origin,scenario,source=job
    counts=source.copy()
    counts[list(MASKS[scenario])]=np.nan
    forecast,records=predict_window(counts)
    predictions=[]
    for model,values in forecast.items():
        for h,pred in enumerate(values,1):
            predictions.append({"reference_date":origin,"scenario":scenario,
                                "model":model,"horizon":h,
                                "target_end_date":str(date.fromisoformat(origin)+timedelta(weeks=h)),
                                "prediction":float(pred),"available_weeks":int(np.isfinite(counts).sum())})
    diagnostics=[{"reference_date":origin,"scenario":scenario,
                  "count_scale":count_scale(counts),**r} for r in records]
    return origin,scenario,predictions,diagnostics


def main():
    gate=json.loads((OUT/"synthetic_checks.json").read_text())
    if not all(r["passed"] for r in gate):
        raise RuntimeError("Synthetic checks have not passed")
    predictions=[]; diagnostics=[]
    jobs=[(origin,scenario,source) for origin,source in read_inputs()
          for scenario in MASKS]
    workers=max(1,int(os.environ.get("FLUSIGHT_WORKERS","1")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for origin,scenario,rows,records in pool.map(run_window,jobs):
            predictions.extend(rows)
            diagnostics.extend(records)
            print(origin,scenario,"done",flush=True)
            # Checkpoint raw forecasts and all run diagnostics before scoring.
            save_csv(OUT/"predictions.csv",predictions)
            (OUT/"fit_diagnostics.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
    # Scoring truth enters only here, after all forecasts have been written.
    truth={(r["reference_date"],int(r["horizon"])):float(r["count"])
           for r in csv.DictReader((DATA/"truth_dev.csv").open())}
    metrics=score(predictions,truth)
    save_csv(OUT/"metrics.csv",metrics)
    keys={(r["reference_date"],r["scenario"],r["model"],r["horizon"]) for r in predictions}
    expected={(origin,scenario,model,h) for origin,_ in read_inputs()
              for scenario in MASKS for model in MODELS for h in (1,2,3)}
    assert keys==expected and len(keys)==len(predictions)
    # Scoring canary: changing truth affects errors, never stored predictions.
    snapshot=(OUT/"predictions.csv").read_bytes()
    changed={k:v+10000 for k,v in truth.items()}
    assert score(predictions,changed)!=metrics
    assert snapshot==(OUT/"predictions.csv").read_bytes()
    print("Completed development-only forecast grid and scoring canary.")

if __name__=="__main__":
    main()
