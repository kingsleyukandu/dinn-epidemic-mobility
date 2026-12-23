"""Numerical revision: condition a tanh feature network and fit its readout.

The first v0.3 full-network run suffered frequent optimizer rejections.
This variant keeps the model and objective, but freezes seeded hidden
features and uses least-squares with an explicit Jacobian. It is a
different neural estimator, not a retroactive reinterpretation of v0.3.
"""
import numpy as np
from scipy.optimize import least_squares
from src.flusight_revision import (Settings, SEEDS, LOG_LOW, LOG_HIGH,
    observed_window, initial_guess, unpack, rk_path, nodes, bounded_path,
    exact_forecast, ode_fit, persistence, log_trend)


def neural_fit(counts,trend,index,settings,warm=None,cold=False,feature_count=16,svd_cutoff=1e-5,feature_scale=1.):
    y,T=observed_window(counts)
    n=feature_count
    seed=SEEDS[index]+(1000 if cold else 0)
    rng=np.random.default_rng(seed)
    slopes=feature_scale*rng.uniform(1.5,3.5,n)
    centers=np.linspace(-1,1,n)+rng.normal(0,.04,n)
    t,w=nodes(T,10)
    fine_t,fine_w=nodes(T,20)
    grid=np.linspace(0,T,4*T+1)

    def raw_features(time):
        f=time*2/T-1
        h=np.tanh((f[:,None]-centers)*slopes)
        X=np.c_[np.ones(len(f)),f,h]
        Xp=np.c_[np.zeros(len(f)),np.full(len(f),2/T),(1-h*h)*slopes*2/T]
        return X,Xp
    A,Ap=raw_features(t)
    # Whiten the feature space (including derivatives). Truncate numerically
    # redundant columns using the same threshold for every window and seed.
    _,s,Vt=np.linalg.svd(np.vstack((A,.2*Ap)),full_matrices=False)
    keep=s>s[0]*svd_cutoff
    transform=Vt[keep].T/s[keep]
    d=int(keep.sum())
    def feature(time):
        a,ap=raw_features(time)
        return a@transform,ap@transform
    X,Xp=feature(t); G,_=feature(grid)
    fX,fXp=feature(fine_t)
    mask=np.isfinite(y); nobs=int(mask.sum())
    p=initial_guess(y,T,index,trend) if warm is None or cold else warm["parameters"][:4 if trend else 3]
    D,theta,_=unpack(p,T,trend,False)
    if cold:
        states=np.tile(p[:2],(T+1,1));states[:,1]+=np.linspace(0,.5,T+1)
    else:
        _,path,valid=rk_path(p[:2],D,theta,settings.gamma,np.zeros((T,2)),settings.steps)
        states=path[::settings.steps] if valid else np.tile(p[:2],(T+1,1))
    W,_=feature(np.arange(T+1))
    coefficients=np.linalg.lstsq(W,states,rcond=1e-6)[0]
    initial=np.r_[p[2],theta,coefficients[:,0],coefficients[:,1]]
    lo=np.r_[LOG_LOW[2],-.1,np.full(2*d,-np.inf)]
    hi=np.r_[LOG_HIGH[2],.1,np.full(2*d,np.inf)]
    free=np.arange(2+2*d) if trend else np.r_[0,np.arange(2,2+2*d)]
    size=2+2*d
    def unpack_free(q):
        a=initial.copy();a[free]=q
        return a
    def values(a,time,weights,B,Bp,barrier=True):
        logD,theta=a[:2]; cu=a[2:2+d]; cv=a[2+d:]
        logs=np.c_[B@cu,B@cv]
        # Numerical guard for rejected trial steps only. Valid solutions
        # must satisfy the bounds on a separately refined trajectory grid.
        u,v=np.exp(np.clip(logs,-45,35)).T
        b=np.exp(theta*time); incidence=b*u*v
        drift_u=Bp@cu+b*v/np.exp(logD)
        drift_v=Bp@cv-7*settings.gamma*(b*u-1)
        mu=(incidence*weights).reshape(T,-1).sum(1)
        r_data=2*(np.sqrt(mu[mask]+.5)-np.sqrt(y[mask]+.5))/np.sqrt(settings.phi)
        rw=np.sqrt(weights)/settings.sigma
        r_u=rw*drift_u; r_v=rw*drift_v
        prior=np.array([(logD-np.log(1e4))/settings.prior_width,theta/.05])
        if not barrier:
            return mu,r_data,r_u,r_v,prior
        # Exact Jacobian in the admissible (unclipped) region.
        jac_data=np.zeros((T,size))
        weighted=incidence*weights
        jac_data[:,1]=(weighted*time).reshape(T,-1).sum(1)
        dmu=(weighted[:,None]*B).reshape(T,-1,d).sum(1)
        jac_data[:,2:2+d]=dmu; jac_data[:,2+d:]=dmu
        jac_data=jac_data[mask]/(np.sqrt(settings.phi)*np.sqrt(mu[mask]+.5))[:,None]
        jac_u=np.zeros((len(time),size));jac_v=jac_u.copy()
        term=b*v/np.exp(logD)
        jac_u[:,0]=-term;jac_u[:,1]=time*term
        jac_u[:,2:2+d]=Bp;jac_u[:,2+d:]=term[:,None]*B
        jac_v[:,1]=-7*settings.gamma*time*b*u
        jac_v[:,2:2+d]=-7*settings.gamma*(b*u)[:,None]*B
        jac_v[:,2+d:]=Bp
        jac_prior=np.zeros((2,size));jac_prior[0,0]=1/settings.prior_width;jac_prior[1,1]=1/.05
        g=np.c_[G@cu,G@cv]
        lower=np.minimum(g-LOG_LOW[:2],0);upper=np.maximum(g-LOG_HIGH[:2],0)
        br=100*(lower+upper)
        bj=np.zeros((2*len(G),size))
        bj[0::2,2:2+d]=100*((lower[:,0]!=0)|(upper[:,0]!=0))[:,None]*G
        bj[1::2,2+d:]=100*((lower[:,1]!=0)|(upper[:,1]!=0))[:,None]*G
        return np.r_[r_data,r_u,r_v,prior,br.ravel()],np.vstack((jac_data,rw[:,None]*jac_u,rw[:,None]*jac_v,jac_prior,bj))
    def residual(q): return values(unpack_free(q),t,w,X,Xp)[0]
    def jac(q): return values(unpack_free(q),t,w,X,Xp)[1][:,free]
    # Least squares now works in an orthogonalized feature coordinate system.
    first=least_squares(residual,initial[free],jac=jac,bounds=(lo[free],hi[free]),
                         max_nfev=max(1,settings.neural_maxiter//4),ftol=1e-10,xtol=1e-9,gtol=1e-7)
    second=least_squares(residual,first.x,jac=jac,bounds=(lo[free],hi[free]),
                          max_nfev=max(1,settings.neural_refine),ftol=1e-10,xtol=1e-9,gtol=1e-7)
    a=unpack_free(second.x)
    mu,data,ru,rv,prior=values(a,t,w,X,Xp,False)
    fine,fdata,fru,frv,fprior=values(a,fine_t,fine_w,fX,fXp,False)
    process=float(ru@ru+rv@rv); p2=float(fru@fru+frv@frv)
    qerr=max(float(np.max(abs(fine-mu)/(1+fine))),abs(p2-process)/(1+p2))
    relgrad=float(second.optimality/(1+2*second.cost))
    stability=float(abs(first.cost-second.cost)/(1+second.cost))
    B,_=feature(np.linspace(0,T,24*T+1))
    path=np.c_[B@a[2:2+d],B@a[2+d:]]
    accepted=bool(second.success and relgrad<=settings.neural_stationarity and
                  stability<=settings.neural_stability and qerr<=settings.quadrature_tolerance and bounded_path(path))
    D,theta=np.exp(a[0]),a[1];final=path[-1]
    forecast=exact_forecast(final,D,theta,T,settings.gamma)
    checks={"solver_terminated":bool(second.success),"stationarity":relgrad,"stability":stability,
            "quadrature_error":qerr,"valid_bounds":bounded_path(path),"nfev":int(first.nfev+second.nfev),
            "solver_status":int(second.status),"effective_feature_rank":d,"seed":seed}
    return {"parameters":a,"D":D,"theta":theta,"final":final,"prediction":forecast,
            "objective":float(fdata@fdata+p2+fprior@fprior),"data_loss":float(fdata@fdata),"process_loss":p2,
            "accepted":accepted,"diagnostics":checks,"train_mu":fine}
