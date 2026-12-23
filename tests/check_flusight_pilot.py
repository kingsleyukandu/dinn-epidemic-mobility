"""Mathematical and numerical checks with known synthetic observations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.integrate import solve_ivp
from src.flusight_models import *
from scripts.prepare_flusight_pilot import window
from datetime import date,timedelta
import json


def check_math():
    # Original SIR equation and reduced model should give the same incidence.
    gamma=.25
    for beta,q,n,s0,i0 in [(0.42,.03,100000,.85,.015),
                            (.65,.02,40000,.71,.04),
                            (.3,.05,90000,.9,.025)]:
        def sir(t,y):
            s,i,r=y
            return [-beta*s*i,beta*s*i-gamma*i,gamma*i]
        days=np.arange(17)*7
        y=solve_ivp(sir,(0,112),[s0,i0,1-s0-i0],t_eval=days,
                    rtol=1e-10,atol=1e-12).y
        assert np.min(y)>-1e-10
        np.testing.assert_allclose(y.sum(0),1,atol=1e-10)
        scale=100.
        z_scale=scale/(7*gamma)
        alpha=7*beta*z_scale/(q*n)
        u0=beta*s0/gamma
        v0=q*n*i0/z_scale
        counts,end=integrate(np.log([u0,v0]),np.log(alpha),16)
        np.testing.assert_allclose(scale*counts,q*n*(-np.diff(y[0])),
                                   rtol=1e-6,atol=1e-5)
        # Quadrature identity: u'=-alpha*u*v.
        np.testing.assert_allclose(counts.sum(),(u0-np.exp(end[0]))/alpha,
                                   rtol=1e-7)
        # Rescaling q, beta and initial fractions leaves reduced coordinates intact.
        c=1.4
        transformed=np.array([c*beta*(s0/c)/gamma,c*q*n*(i0/c)/z_scale,
                              7*c*beta*z_scale/(c*q*n)])
        np.testing.assert_allclose(transformed,[u0,v0,alpha])
        # Autonomy: restart one week later and compare the remaining trajectory.
        _,new_initial=integrate(np.log([u0,v0]),np.log(alpha),1)
        shifted,_=integrate(new_initial,np.log(alpha),15)
        np.testing.assert_allclose(shifted,counts[1:],rtol=2e-6,atol=1e-8)


def check_dates():
    reference=date(2023,12,23)
    dates=[reference-timedelta(weeks=i) for i in range(1,14)]
    data={d:i for i,d in enumerate(dates)}
    _,x=window(data,reference)
    # Future data and data before the fixed calendar window must not change inputs.
    data[reference]=1000000
    data[reference+timedelta(weeks=1)]=1000000
    data[dates[-1]]=1000000
    _,y=window(data,reference)
    np.testing.assert_array_equal(x,y)
    del data[dates[2]]
    _,z=window(data,reference)
    assert np.isnan(z[-3]) and len(z)==12


def median_prediction(fits):
    return np.median([f.prediction for f in fits],axis=0)


def check_estimators():
    output=[]
    # Two known, well-conditioned curves with peaks in or near the training window.
    for name,u,v,a,scale in [("early_peak",1.4,.18,.13,80),
                             ("later_peak",1.25,.025,.08,350)]:
        curve,_=integrate(np.log([u,v]),np.log(a),16)
        counts=scale*curve[:12]
        target=scale*curve[13:16]
        strict=strict_fit(counts)
        neural=[dinn_fit(counts,warm,seed) for warm,seed in zip(strict,SEEDS)]
        weak=[weak_fit(counts,warm) for warm in strict]
        for method,fits,tolerance in [("strict",strict,.01),("weak",weak,.01),
                                      ("dinn",neural,.05)]:
            for index,fit in enumerate(fits):
                assert fit.success and np.isfinite(fit.prediction).all()
                errors=np.abs(fit.prediction-target)
                passed=bool(np.all(errors<=.25+tolerance*target))
                row={"case":name,"model":method,"run":index+1,
                     "truth":target.tolist(),"prediction":fit.prediction.tolist(),
                     "max_absolute_error":float(errors.max()),"passed":passed,
                     "data_loss":float(fit.data_loss),"equation_loss":float(fit.equation_loss)}
                output.append(row)
                print(row,flush=True)
    return output


if __name__=="__main__":
    check_math()
    check_dates()
    rows=check_estimators()
    path=Path(__file__).resolve().parents[1]/"results/flusight_pilot/synthetic_checks.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(rows,indent=2)+"\n")
    assert all(r["passed"] for r in rows), "Synthetic gate failed"
    print("All mathematical, calendar, and synthetic forecast checks passed.")
