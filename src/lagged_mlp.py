"""A deliberately small count-only neural benchmark, fit per observed window.

Inputs are the last two observed log counts, the separation between them,
and the distance to the next observed target. All rows are constructed from
observations available in the fitting window. Recursive predictions bridge
missing recent weeks; the three fixed reference-date targets never change.
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import warnings


def predict(counts):
    counts=np.asarray(counts,dtype=float)
    seen=np.flatnonzero(np.isfinite(counts))
    if len(seen)<5:
        return np.repeat(counts[seen[-1]],3),True
    y=np.log1p(counts[seen])
    center=float(y.mean())
    scale=max(.5,float(y.std()))
    z=(y-center)/scale
    # Gaps in surveillance are represented explicitly, never treated as zeros.
    features=np.array([[z[k-2],z[k-1],(seen[k-1]-seen[k-2])/3,
                        (seen[k]-seen[k-1])/3] for k in range(2,len(seen))])
    target=z[2:]
    estimates=[]
    for seed in (7,19,41):
        model=MLPRegressor(hidden_layer_sizes=(4,),activation="tanh",solver="lbfgs",
                           alpha=1.,max_iter=500,tol=1e-7,random_state=seed)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                model.fit(features,target)
            a,b=z[-2:];gap=(seen[-1]-seen[-2])/3
            predictions={}
            for i in range(seen[-1]+1,16):
                next_z=float(model.predict([[a,b,gap,1/3]])[0])
                if not np.isfinite(next_z) or abs(next_z)>25:
                    raise ValueError("Unstable recursive forecast")
                value=max(0.,float(np.expm1(next_z*scale+center)))
                predictions[i]=value
                a,b,gap=b,(np.log1p(value)-center)/scale,1/3
            estimates.append([predictions[i] for i in (13,14,15)])
        except (ConvergenceWarning,ValueError,FloatingPointError):
            continue
    return (np.median(estimates,axis=0),False) if estimates else (np.repeat(counts[seen[-1]],3),True)
