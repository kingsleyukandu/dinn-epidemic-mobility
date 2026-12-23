"""Local weekly admission forecasting in reduced SIR coordinates.

Time is in weeks. u=x/gamma, v=z/(count_scale/(7*gamma)), and
a=7*kappa*count_scale/(7*gamma). The weekly incidence rate is
count_scale*u*v. These are effective coordinates, not clinical estimates.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import torch
from torch import nn

WEEKS = 12
GAMMA = 0.25
SEEDS = (7, 19, 41)
# Bounds in dimensionless coordinates, chosen before development scores.
LOW = np.log([0.12, 1e-5, 1e-5])
HIGH = np.log([3.2, 1e4, 3.0])
PRIOR_CENTER = np.log(0.05)
PRIOR_WEIGHT = 1e-6


@dataclass
class Fit:
    prediction: np.ndarray
    start_prediction: np.ndarray
    data_loss: float
    equation_loss: float
    alpha: float
    objective: float
    state: np.ndarray
    success: bool
    initial: np.ndarray | None = None
    optimizer: dict | None = None


def count_scale(counts):
    counts = np.asarray(counts, float)
    observed = counts[np.isfinite(counts)]
    if not len(observed) or np.any(observed < 0):
        raise ValueError("At least one nonnegative observation is required")
    return max(1.0, float(np.median(observed)))


def integrate(log_state, log_alpha, weeks, gamma=GAMMA):
    """Integrate log states and cumulative incidence / count_scale."""
    a = np.exp(log_alpha)

    def rhs(t, y):
        u, v = np.exp(np.clip(y[:2], -700, 30))
        return [-a*v, 7*gamma*(u-1), u*v]

    if weeks == 0:
        return np.empty(0), np.asarray(log_state)
    sol = solve_ivp(rhs, (0, weeks), [*log_state, 0.0],
                    t_eval=np.arange(weeks + 1), method="DOP853",
                    rtol=2e-8, atol=1e-9)
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError("Integration failed")
    return np.maximum(np.diff(sol.y[2]), 0), sol.y[:2, -1]


def data_residual(prediction, counts, scale):
    mask = np.isfinite(counts)
    return (np.sqrt(np.maximum(prediction[mask], 0)+0.5)
            - np.sqrt(counts[mask]+0.5))/np.sqrt(scale)


def prior(log_alpha):
    return np.sqrt(PRIOR_WEIGHT)*(log_alpha-PRIOR_CENTER)


def starts(counts, scale):
    observed = counts[np.isfinite(counts)]
    initial_v = np.clip(observed[0]/scale, 0.01, 30)
    return [np.clip(np.log([u, initial_v/u, a]), LOW+1e-5, HIGH-1e-5)
            for u, a in [(0.9, .005), (1.2,.05), (1.5,.15)]]


def strict_fit(counts, gamma=GAMMA, profile_alpha=None):
    """Return all three deterministic initializations of the strict ODE."""
    scale = count_scale(counts)
    fits = []
    for start in starts(counts, scale):
        def residual(p):
            if profile_alpha is not None:
                p = np.r_[p, np.log(profile_alpha)]
            prediction, _ = integrate(p[:2], p[2], WEEKS, gamma)
            return np.r_[data_residual(scale*prediction, counts, scale)/np.sqrt(np.isfinite(counts).sum()),
                         prior(p[2])]

        if profile_alpha is None:
            fit = least_squares(residual, start, bounds=(LOW,HIGH), max_nfev=180)
            p = fit.x
        else:
            fit = least_squares(residual, start[:2], bounds=(LOW[:2],HIGH[:2]),
                                max_nfev=180)
            p = np.r_[fit.x, np.log(profile_alpha)]
        train, final = integrate(p[:2],p[2],WEEKS,gamma)
        forecast, _ = integrate(final,p[2],4,gamma)
        loss = np.mean(data_residual(scale*train,counts,scale)**2)
        fits.append(Fit(scale*forecast[1:],scale*forecast[1:],loss,0.0,
                        float(np.exp(p[2])),float(loss+prior(p[2])**2),
                        final,bool(fit.success),initial=p,
                        optimizer={"nfev":int(fit.nfev),"optimality":float(fit.optimality),
                                   "status":int(fit.status)}))
    return fits


def week_states(p, gamma=GAMMA):
    states = [p[:2]]
    for _ in range(WEEKS):
        _, state = integrate(states[-1],p[2],1,gamma)
        states.append(state)
    return np.asarray(states)


def weak_fit(counts, warm, penalty=1.0, gamma=GAMMA):
    """Multiple shooting with bounded log-state corrections at week ends."""
    scale = count_scale(counts)
    initial = week_states(warm.initial,gamma)
    # Independent start-of-week states, plus final state and one depletion rate.
    # Terminal correction is not identifiable without another observation;
    # the final state is therefore the integrated final week.
    initial = initial[:-1]
    bounds_low = np.r_[np.tile(LOW[:2],WEEKS), LOW[2]]
    bounds_high = np.r_[np.tile(HIGH[:2],WEEKS), HIGH[2]]
    p0 = np.clip(np.r_[initial.ravel(),warm.initial[2]],
                 bounds_low+1e-9,bounds_high-1e-9)
    def evaluate(p):
        states=p[:-1].reshape(WEEKS,2)
        flows=[integrate(s,p[-1],1,gamma) for s in states]
        prediction=scale*np.array([f[0][0] for f in flows])
        ends=np.array([f[1] for f in flows])
        corrections=states[1:]-ends[:-1]
        return prediction,ends[-1],corrections
    n = np.isfinite(counts).sum()
    def residual(p):
        pred, _, corrections=evaluate(p)
        return np.r_[data_residual(pred,counts,scale)/np.sqrt(n),
                     np.sqrt(penalty/corrections.size)*corrections.ravel(),
                     prior(p[-1])]
    fit=least_squares(residual,p0,bounds=(bounds_low,bounds_high),
                      max_nfev=90,ftol=1e-7)
    pred, final, corrections=evaluate(fit.x)
    forecast,_=integrate(final,fit.x[-1],4,gamma)
    start_path,_=integrate(fit.x[:2],fit.x[-1],16,gamma)
    loss=np.mean(data_residual(pred,counts,scale)**2)
    process=np.mean(corrections**2)
    return Fit(scale*forecast[1:],scale*start_path[13:16],loss,process,
               float(np.exp(fit.x[-1])),float(loss+penalty*process+prior(fit.x[-1])**2),
               final,bool(fit.success),
               optimizer={"nfev":int(fit.nfev),"optimality":float(fit.optimality),
                          "status":int(fit.status)})


class AdmissionDINN(nn.Module):
    """Neural log-state trajectory; ODE residuals are soft constraints."""
    def __init__(self, initial_alpha):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(1,24),nn.Tanh(),nn.Linear(24,24),
                               nn.Tanh(),nn.Linear(24,2)).double()
        self.register_buffer("low",torch.tensor(LOW))
        self.register_buffer("high",torch.tensor(HIGH))
        fraction=(initial_alpha-LOW[2])/(HIGH[2]-LOW[2])
        self.raw_alpha=nn.Parameter(torch.tensor(np.log(fraction/(1-fraction)),
                                                 dtype=torch.float64))

    def forward(self,t):
        return self.low[:2]+(self.high[:2]-self.low[:2])*torch.sigmoid(self.net(t))

    def log_alpha(self):
        return self.low[2]+(self.high[2]-self.low[2])*torch.sigmoid(self.raw_alpha)


def dinn_fit(counts,warm,seed,penalty=1.0,gamma=GAMMA,
             warm_steps=350,adam_steps=900,lbfgs_steps=220):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    scale=count_scale(counts)
    model=AdmissionDINN(warm.initial[2])
    model.train()
    # Supervised initialization uses the same fitted ODE, never true latent states.
    states=week_states(warm.initial,gamma)
    t_week=torch.linspace(-1,1,WEEKS+1,dtype=torch.float64).reshape(-1,1)
    state_tensor=torch.tensor(states,dtype=torch.float64)
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    for _ in range(warm_steps):
        opt.zero_grad()
        loss=(model(t_week)-state_tensor).square().mean()
        loss.backward()
        opt.step()

    nodes, weights=np.polynomial.legendre.leggauss(8)
    quadrature=((np.arange(WEEKS)[:,None]+(nodes+1)/2)/WEEKS*2-1).ravel()
    t_quad=torch.tensor(quadrature).reshape(-1,1)
    weights=torch.tensor(weights/2)
    t_coll=torch.linspace(-1,1,97,dtype=torch.float64).reshape(-1,1)
    t_coll.requires_grad_(True)
    mask=torch.tensor(np.isfinite(counts))
    obs=torch.tensor(counts[mask.numpy()],dtype=torch.float64)
    def losses():
        log_states=model(t_quad)
        mu=scale*((log_states.sum(1).exp().reshape(WEEKS,-1))*weights).sum(1)
        data=((torch.sqrt(mu[mask]+.5)-torch.sqrt(obs+.5)).square()).mean()/scale
        log_uv=model(t_coll)
        u,v=log_uv.exp().unbind(1)
        derivatives=torch.stack([
            torch.autograd.grad(log_uv[:,j].sum(),t_coll,create_graph=True)[0][:,0]
            for j in range(2)],1)*(2/WEEKS)
        # Residuals are weekly log-state changes, matching the shooting penalty.
        rhs=torch.stack([-model.log_alpha().exp()*v,7*gamma*(u-1)],1)
        equation=(derivatives-rhs).square().mean()
        regularization=PRIOR_WEIGHT*(model.log_alpha()-PRIOR_CENTER).square()
        return data+penalty*equation+regularization,data,equation

    opt=torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(adam_steps):
        opt.zero_grad()
        loss,_,_=losses()
        loss.backward()
        opt.step()
    opt=torch.optim.LBFGS(model.parameters(),max_iter=lbfgs_steps,
                         line_search_fn="strong_wolfe",tolerance_grad=1e-9)
    def closure():
        opt.zero_grad()
        loss,_,_=losses()
        loss.backward()
        return loss
    opt.step(closure)
    objective,data,equation=losses()
    opt.zero_grad()
    objective.backward()
    gradient=max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None)
    optimizer={"lbfgs_iterations":int(opt.state[opt.param_groups[0]["params"][0]].get("n_iter",0)),
               "gradient_max":gradient, "finite":bool(torch.isfinite(objective))}
    with torch.no_grad():
        initial,final=model(t_week[[0,-1]]).numpy()
        log_alpha=float(model.log_alpha())
    forecast,_=integrate(final,log_alpha,4,gamma)
    start_path,_=integrate(initial,log_alpha,16,gamma)
    return Fit(scale*forecast[1:],scale*start_path[13:16],float(data.detach()),
               float(equation.detach()),float(np.exp(log_alpha)),
               float(objective.detach()),final,bool(torch.isfinite(objective)),optimizer=optimizer)


def persistence(counts):
    return np.repeat(counts[np.isfinite(counts)][-1],3)


def log_trend(counts):
    """Regularized log-count trend using observations at their actual weeks."""
    t=np.arange(-WEEKS+1,1)
    mask=np.isfinite(counts)
    # Fit a constant plus trend; shrink weekly growth towards zero.
    a=np.c_[np.ones(mask.sum()),t[mask]]
    y=np.log1p(counts[mask])
    coefficients=np.linalg.solve(a.T@a+np.diag([0.,12.]),a.T@y)
    predicted=coefficients[0]+np.clip(coefficients[1],-.7,.7)*np.arange(2,5)
    return np.clip(np.expm1(predicted),0,None)
