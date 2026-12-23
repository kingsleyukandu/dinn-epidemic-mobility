"""Count-based admission forecasting, protocol v0.3 (development only)."""
from dataclasses import dataclass, asdict
import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize
import torch

LOG_LOW = np.log([.03, 1e-6, 100.])
LOG_HIGH = np.log([6., 1e6, 1e7])
SEEDS = (7, 19, 41)
STARTS = ((.85, 1e5), (1., 1e4), (1.2, 1e3))


@dataclass(frozen=True)
class Settings:
    gamma: float = .25
    phi: float = 4.
    count_offset: float = .5
    sigma: float = .2
    prior_width: float = np.log(10.)
    steps: int = 24
    ode_max_nfev: int = 250
    neural_maxiter: int = 700
    neural_refine: int = 100
    # Relative stationarity and final objective-change gates, fixed before scoring.
    ode_stationarity: float = 0.01
    neural_stationarity: float = 0.015
    neural_stability: float = 0.001
    quadrature_tolerance: float = 0.005


def observed_window(counts):
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (12,) or np.isinf(counts).any():
        raise ValueError("Expected 12 finite or missing weekly observations")
    seen = np.flatnonzero(np.isfinite(counts))
    if not len(seen) or np.any(counts[seen] < 0):
        raise ValueError("No valid observed counts")
    return counts[:seen[-1]+1], int(seen[-1]+1)


@njit(cache=True)
def field(t, state, D, theta, gamma, drift, freeze):
    u, v = np.exp(state[0]), np.exp(state[1])
    b = np.exp(theta * min(t, freeze))
    return np.array([-b*v/D+drift[0], 7*gamma*(b*u-1)+drift[1], b*u*v])


@njit(cache=True)
def rk_path(initial, D, theta, gamma, drifts, steps):
    """Continuous weekly constant forcing; integrate log states and admissions."""
    n = len(drifts)
    states = np.empty((n*steps+1, 2))
    counts = np.zeros(n)
    state = np.array([initial[0], initial[1], 0.])
    states[0] = initial
    h = 1./steps
    for j in range(n):
        state[2] = 0.
        for k in range(steps):
            t = j+k*h
            f = drifts[j]
            k1 = field(t,state,D,theta,gamma,f,n)
            k2 = field(t+h/2,state+h*k1/2,D,theta,gamma,f,n)
            k3 = field(t+h/2,state+h*k2/2,D,theta,gamma,f,n)
            k4 = field(t+h,state+h*k3,D,theta,gamma,f,n)
            state += h*(k1+2*k2+2*k3+k4)/6
            if not np.all(np.isfinite(state)) or np.max(np.abs(state[:2])) > 100.:
                return counts, states, False
            states[j*steps+k+1] = state[:2]
        counts[j] = state[2]
    return counts, states, True


def exact_forecast(final, D, theta, T, gamma):
    """Continue from the last observed week, not from the reference date."""
    end = 16
    b = np.exp(theta*T)
    def rhs(t, y):
        u,v = np.exp(y[:2])
        return [-b*v/D,7*gamma*(b*u-1),b*u*v]
    sol = solve_ivp(rhs,(T,end),[*final,0.],t_eval=np.arange(T,end+1),
                    method="DOP853",rtol=1e-9,atol=1e-10)
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError("Forecast integration failed")
    counts = np.diff(sol.y[2])
    if np.any(counts < -1e-6):
        raise RuntimeError("Negative numerical admissions")
    return np.maximum(counts[13-T:16-T],0)


def initial_guess(counts, T, index, trend):
    u, D = STARTS[index]
    i = np.flatnonzero(np.isfinite(counts))[0]
    v = max(.05,counts[i])/u*np.exp(-7*.25*(u-1)*(i+.5))
    p = np.log([u,np.clip(v,1e-5,1e5),D])
    return np.r_[p,0.] if trend else p


def unpack(p, T, trend, weak):
    k=4 if trend else 3
    theta=p[3] if trend else 0.
    drift=p[k:].reshape(T,2) if weak else np.zeros((T,2))
    return np.exp(p[2]),theta,drift


def boundary_residual(states):
    # Soft barrier during fitting; accepted paths must satisfy the hard bounds.
    below=np.maximum(LOG_LOW[:2]-states,0.)
    above=np.maximum(states-LOG_HIGH[:2],0.)
    return 100*(below+above).ravel()


def objective_residual(mu, counts, D, theta, drift, settings):
    mask=np.isfinite(counts)
    data=2*(np.sqrt(mu[mask]+settings.count_offset)-np.sqrt(counts[mask]+settings.count_offset))/np.sqrt(settings.phi)
    prior=np.array([np.log(D/1e4)/settings.prior_width,theta/.05])
    return np.r_[data,drift.ravel()/settings.sigma,prior]


def bounded_path(states):
    return bool(np.isfinite(states).all() and
                (states>=LOG_LOW[:2]-1e-6).all() and
                (states<=LOG_HIGH[:2]+1e-6).all())


def ode_fit(counts, trend, index, settings, weak=False, warm=None, profile_D=None, profile_theta=None):
    y,T=observed_window(counts)
    p0=initial_guess(y,T,index,trend) if warm is None else warm["parameters"][:4 if trend else 3].copy()
    k=len(p0)
    lo=np.r_[LOG_LOW,-.1] if trend else LOG_LOW.copy()
    hi=np.r_[LOG_HIGH,.1] if trend else LOG_HIGH.copy()
    if weak:
        p0=np.r_[p0,np.zeros(2*T)]
        lo=np.r_[lo,np.full(2*T,-4.)]; hi=np.r_[hi,np.full(2*T,4.)]
    fixed={}
    if profile_D is not None: fixed[2]=np.log(profile_D)
    if profile_theta is not None and trend: fixed[3]=profile_theta
    for i,v in fixed.items(): p0[i]=v
    free=np.array([i for i in range(len(p0)) if i not in fixed])
    def expand(q):
        p=p0.copy(); p[free]=q
        return p
    def evaluate(p, steps):
        D,theta,drift=unpack(p,T,trend,weak)
        mu,path,valid=rk_path(p[:2],D,theta,settings.gamma,drift,steps)
        return D,theta,drift,mu,path,valid
    def residual(q):
        p=expand(q)
        D,theta,drift,mu,path,valid=evaluate(p,settings.steps)
        if not valid or np.any(mu<0):
            return np.full(np.isfinite(y).sum()+2*T+2+2*(T*settings.steps+1),1e6)
        return np.r_[objective_residual(mu,y,D,theta,drift,settings),boundary_residual(path)]
    fit=least_squares(residual,p0[free],bounds=(lo[free],hi[free]),diff_step=1e-4,
                      max_nfev=settings.ode_max_nfev,ftol=1e-9,xtol=1e-8,gtol=1e-7)
    p=expand(fit.x)
    D,theta,drift,mu,path,valid=evaluate(p,settings.steps)
    if not valid or np.any(mu<0):
        raise RuntimeError("Invalid ODE path")
    _,_,_,fine,fine_path,fine_valid=evaluate(p,settings.steps*2)
    stationarity=float(fit.optimality)/(1+2*fit.cost)
    quad_error=float(np.max(np.abs(fine-mu)/(1+fine))) if fine_valid else np.inf
    checks={"solver_terminated":bool(fit.success),"stationarity":stationarity,
            "valid_bounds":bounded_path(path) and fine_valid and bounded_path(fine_path),
            "quadrature_error":quad_error,"bound_hits":int(np.sum(np.isclose(p,lo,atol=1e-5)|np.isclose(p,hi,atol=1e-5))),
            "nfev":int(fit.nfev),"solver_status":int(fit.status)}
    accepted=(checks["solver_terminated"] and stationarity<=settings.ode_stationarity
              and checks["valid_bounds"] and quad_error<=settings.quadrature_tolerance)
    final=fine_path[-1] if fine_valid else path[-1]
    prediction=exact_forecast(final,D,theta,T,settings.gamma)
    parts=objective_residual(fine if fine_valid else mu,y,D,theta,drift,settings)
    return {"parameters":p,"D":D,"theta":theta,"final":final,"prediction":prediction,
            "objective":float(parts@parts),"data_loss":float(parts[:np.isfinite(y).sum()]@parts[:np.isfinite(y).sum()]),
            "process_loss":float(np.sum(drift**2)/settings.sigma**2),"accepted":accepted,
            "diagnostics":checks,"trajectory":path[::settings.steps],"train_mu":mu}


def nodes(T, order):
    x,w=np.polynomial.legendre.leggauss(order)
    times=(np.arange(T)[:,None]+(x+1)/2).ravel()
    weights=np.tile(w/2,T)
    return times,weights


def neural_fit(counts,trend,index,settings,warm=None,cold=False):
    """Smooth tanh neural log-state trajectory with a linear skip connection."""
    y,T=observed_window(counts)
    n=16; rng=np.random.default_rng(SEEDS[index]+(1000 if cold else 0))
    p=initial_guess(y,T,index,trend) if warm is None or cold else warm["parameters"][:4 if trend else 3]
    D,theta,_=unpack(p,T,trend,False)
    if cold:
        path=np.tile(p[:2],(T+1,1)); path[:,1]+=np.linspace(0,.5,T+1)*rng.choice([-1.,1.])
    else:
        _,full,ok=rk_path(p[:2],D,theta,settings.gamma,np.zeros((T,2)),settings.steps)
        path=full[::settings.steps] if ok else np.tile(p[:2],(T+1,1))
    slope=rng.uniform(1.5,3.5,n)
    bias=-slope*np.linspace(-1,1,n)+rng.normal(0,.08,n)
    tt=np.linspace(-1,1,T+1)
    features=np.c_[np.ones(T+1),tt,np.tanh(tt[:,None]*slope+bias)]
    coeff=np.linalg.solve(features.T@features+1e-5*np.eye(n+2),features.T@path)
    raw=np.r_[p[2],theta if trend else 0.,slope,bias,coeff.ravel()]
    bounds=[(LOG_LOW[2],LOG_HIGH[2]),(-.1,.1) if trend else (0.,0.)]+[(.2,8.)]*n+[(-10.,10.)]*n+[(-50.,50.)]*(2*(n+2))
    times,weights=nodes(T,10)
    t=torch.tensor(times,dtype=torch.double); w=torch.tensor(weights,dtype=torch.double)
    grid=torch.linspace(0,T,4*T+1,dtype=torch.double)
    obs=torch.tensor(y[np.isfinite(y)],dtype=torch.double)
    mask=torch.tensor(np.isfinite(y))
    low=torch.tensor(LOG_LOW[:2]); high=torch.tensor(LOG_HIGH[:2])
    def trajectory(q,time):
        a=q[2:2+n]; b=q[2+n:2+2*n]; c=q[2+2*n:].reshape(n+2,2)
        f=time*2/T-1
        h=torch.tanh(f[:,None]*a+b)
        X=torch.cat((torch.ones_like(f[:,None]),f[:,None],h),1)
        dh=(1-h*h)*a*2/T
        Xp=torch.cat((torch.zeros_like(f[:,None]),torch.full_like(f[:,None],2/T),dh),1)
        return X@c,Xp@c
    def components(q,t,w):
        st,derivative=trajectory(q,t)
        u,v=st.exp().unbind(1)
        b=(q[1]*t).exp()
        mu=(b*u*v*w).reshape(T,-1).sum(1)
        F=torch.stack((-b*v/q[0].exp(),7*settings.gamma*(b*u-1)),1)
        data=(2*(torch.sqrt(mu[mask]+settings.count_offset)-torch.sqrt(obs+settings.count_offset))).square().sum()/settings.phi
        process=((derivative-F).square().sum(1)*w).sum()/settings.sigma**2
        prior=((q[0]-np.log(1e4))/settings.prior_width).square()+(q[1]/.05).square()
        return mu,data,process,prior
    def fg(a):
        q=torch.tensor(a,dtype=torch.double,requires_grad=True)
        mu,data,process,prior=components(q,t,w)
        path,_=trajectory(q,grid)
        barrier=1e4*(torch.relu(low-path).square().sum()+torch.relu(path-high).square().sum())
        loss=data+process+prior+barrier
        if not torch.isfinite(loss): return 1e100,np.zeros_like(a)
        loss.backward()
        return float(loss.detach()),q.grad.detach().numpy()
    first=minimize(fg,raw,jac=True,bounds=bounds,method="L-BFGS-B",
                   options={"maxiter":settings.neural_maxiter,"ftol":1e-11,"gtol":1e-6,"maxls":30})
    second=minimize(fg,first.x,jac=True,bounds=bounds,method="L-BFGS-B",
                    options={"maxiter":settings.neural_refine,"ftol":1e-10,"gtol":1e-6,"maxls":30})
    p=second.x
    grad=second.jac.copy()
    for j,(a,b) in enumerate(bounds):
        if (p[j]<=a+1e-7 and grad[j]>0) or (p[j]>=b-1e-7 and grad[j]<0): grad[j]=0.
    relgrad=float(np.max(np.abs(grad))/(1+abs(second.fun)))
    stability=float(abs(first.fun-second.fun)/(1+abs(second.fun)))
    with torch.no_grad():
        q=torch.tensor(p,dtype=torch.double)
        mu,data,proc,prior=components(q,t,w)
        t2,w2=nodes(T,20); t2=torch.tensor(t2); w2=torch.tensor(w2)
        mu2,data2,proc2,prior2=components(q,t2,w2)
        path,_=trajectory(q,torch.linspace(0,T,16*T+1,dtype=torch.double))
        path=path.numpy(); mu=mu.numpy(); mu2=mu2.numpy()
        quad=max(float(np.max(np.abs(mu2-mu)/(1+mu2))),float(abs(proc2-proc)/(1+proc2)))
    checks={"solver_terminated":bool(second.success),"stationarity":relgrad,
            "stability":stability,"quadrature_error":quad,"valid_bounds":bounded_path(path),
            "iterations":int(first.nit+second.nit),"solver_status":int(second.status),
            "bound_hits":sum(abs(p[j]-a)<1e-6 or abs(p[j]-b)<1e-6 for j,(a,b) in enumerate(bounds))}
    accepted=bool(np.isfinite(second.fun) and relgrad<=settings.neural_stationarity
                  and stability<=settings.neural_stability and checks["valid_bounds"] and quad<=settings.quadrature_tolerance
                  and (second.success or second.status==1)) # iteration cap requires both independent gates
    D,theta=np.exp(p[0]),p[1]
    final=path[-1]
    forecast=exact_forecast(final,D,theta,T,settings.gamma)
    return {"parameters":p,"D":D,"theta":theta,"final":final,"prediction":forecast,
            "objective":float(data2+proc2+prior2),"data_loss":float(data2),"process_loss":float(proc2),
            "accepted":accepted,"diagnostics":checks,"train_mu":mu2}


def persistence(counts):
    return np.repeat(counts[np.isfinite(counts)][-1],3)


def log_trend(counts):
    mask=np.isfinite(counts); t=np.arange(-11,1)
    a=np.c_[np.ones(mask.sum()),t[mask]]
    coeff=np.linalg.solve(a.T@a+np.diag([0.,12.]),a.T@np.log1p(counts[mask]))
    return np.maximum(0,np.expm1(coeff[0]+np.clip(coeff[1],-.7,.7)*np.arange(2,5)))
