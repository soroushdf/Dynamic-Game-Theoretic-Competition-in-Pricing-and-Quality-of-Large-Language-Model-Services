"""V2: N-firm LLM API competition with separate input/output prices and usage caps.

Demand in each token segment follows a differentiated logit choice model with an outside option.
Firms choose quality investment first and input/output prices simultaneously second.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar

@dataclass
class V2Parameters:
    market_size: np.ndarray       # total potential workload per segment, shape (2,)
    beta: np.ndarray              # price sensitivity, shape (2,)
    gamma: np.ndarray             # rival-attractiveness / substitution weight, shape (2,)
    theta: np.ndarray             # quality sensitivity, shape (2,)
    cost: np.ndarray              # marginal costs, shape (N,2)
    invest_cost: np.ndarray       # quality investment cost, shape (N,)
    initial_quality: np.ndarray   # initial quality, shape (N,)
    capacity: np.ndarray          # maximum served workload, shape (N,2), inf = no cap
    price_max: float = 100.0
    investment_max: float = 20.0

    @property
    def n(self): return int(self.cost.shape[0])

    def validate(self):
        n=self.n
        specs={"market_size":(self.market_size,(2,)),"beta":(self.beta,(2,)),
               "gamma":(self.gamma,(2,)),"theta":(self.theta,(2,)),
               "cost":(self.cost,(n,2)),"invest_cost":(self.invest_cost,(n,)),
               "initial_quality":(self.initial_quality,(n,)),"capacity":(self.capacity,(n,2))}
        if n not in (2,3): raise ValueError("Only two or three firms are supported.")
        for name,(arr,shape) in specs.items():
            if np.asarray(arr).shape!=shape: raise ValueError(f"{name} must have shape {shape}.")
        if np.any(self.market_size<=0) or np.any(self.beta<=0) or np.any(self.gamma<0) or np.any(self.theta<0):
            raise ValueError("Market size and beta must be positive; gamma/theta nonnegative.")
        if np.any(self.cost<0) or np.any(self.invest_cost<=0) or np.any(self.capacity<=0):
            raise ValueError("Costs must be nonnegative; investment costs and capacities positive.")

def default_parameters(n=2,cap_input=np.inf,cap_output=np.inf):
    if n not in (2,3): raise ValueError("n must be 2 or 3")
    return V2Parameters(np.array([100.,100.]),np.array([.35,.35]),np.array([1.,1.]),
        np.array([.08,.08]),np.full((n,2),2.),np.full(n,8.),np.zeros(n),
        np.tile([cap_input,cap_output],(n,1)))

def utilities(prices,r,p,s):
    return p.theta[s]*(p.initial_quality+r)-p.beta[s]*prices[:,s]

def raw_demand(i,s,prices,r,p):
    u=utilities(prices,r,p,s)
    # Stable logit probabilities, with gamma weighting rival alternatives.
    own=np.exp(np.clip(u[i],-700,700))
    rivals=np.array([np.exp(np.clip(u[j],-700,700)) for j in range(p.n) if j!=i])
    denom=1.0+own+p.gamma[s]*np.sum(rivals)
    return float(p.market_size[s]*own/denom)

def served_quantity(i,s,prices,r,p):
    return min(raw_demand(i,s,prices,r,p),float(p.capacity[i,s]))

def firm_profit(i,prices,r,p):
    revenue=sum((prices[i,s]-p.cost[i,s])*served_quantity(i,s,prices,r,p) for s in range(2))
    return float(revenue-.5*p.invest_cost[i]*r[i]**2)

def solve_price_equilibrium(r,p,initial_prices=None,tol=1e-7,max_iter=1000):
    p.validate()
    prices=np.tile(np.mean(p.cost,axis=1)[:,None]+2.,(1,2)) if initial_prices is None else np.array(initial_prices,dtype=float).copy()
    if prices.shape!=(p.n,2): raise ValueError("initial_prices must have shape (N,2)")
    for iteration in range(1,max_iter+1):
        old=prices.copy(); new=old.copy()
        for i in range(p.n):
            for s in range(2):
                def neg_profit(price):
                    candidate=old.copy(); candidate[i,s]=float(price)
                    return -((price-p.cost[i,s])*served_quantity(i,s,candidate,r,p))
                opt=minimize_scalar(neg_profit,bounds=(0.,p.price_max),method="bounded",
                                    options={"xatol":1e-8,"maxiter":200})
                new[i,s]=float(opt.x)
        prices=new
        if np.max(np.abs(prices-old))<tol: break
    else: raise RuntimeError("Price best-response iteration did not converge.")
    raw=np.array([[raw_demand(i,s,prices,r,p) for s in range(2)] for i in range(p.n)])
    served=np.minimum(raw,p.capacity)
    return prices,served,raw,iteration

def solve_spe(p,investment_tol=2e-3,investment_max_iter=40,price_tol=1e-6):
    """Nested best-response solution of the sequential game; convergence is checked."""
    p.validate(); r=np.zeros(p.n); prices=None
    for outer in range(1,investment_max_iter+1):
        old=r.copy()
        for i in range(p.n):
            def objective(x):
                candidate=r.copy(); candidate[i]=float(x)
                try:
                    pp,_,_,_=solve_price_equilibrium(candidate,p,prices,tol=price_tol)
                    return -firm_profit(i,pp,candidate,p)
                except RuntimeError: return 1e30
            opt=minimize_scalar(objective,bounds=(0.,p.investment_max),method="bounded",
                                options={"xatol":investment_tol/10,"maxiter":80})
            r[i]=float(opt.x)
            prices,_,_,_=solve_price_equilibrium(r,p,prices,tol=price_tol)
        if np.max(np.abs(r-old))<investment_tol: break
    else: raise RuntimeError("Investment best-response iteration did not converge.")
    prices,served,raw,pit=solve_price_equilibrium(r,p,prices,tol=price_tol)
    profit=np.array([firm_profit(i,prices,r,p) for i in range(p.n)])
    revenue=np.sum(prices*served,axis=1)
    return {"investment":r,"quality":p.initial_quality+r,"prices":prices,"served":served,
            "raw_demand":raw,"profit":profit,"revenue":revenue,
            "investment_cost":.5*p.invest_cost*r*r,"price_iterations":pit,
            "investment_iterations":outer,"capacity_binding":np.isfinite(p.capacity)&(served>=p.capacity-1e-6)}

def result_table(result,names=None):
    import pandas as pd
    n=len(result["investment"]); names=names or [f"Firm {i+1}" for i in range(n)]
    rows=[]
    for i,name in enumerate(names):
        rows.append({"Firm":name,"Investment":result["investment"][i],"Quality":result["quality"][i],
          "Input price":result["prices"][i,0],"Output price":result["prices"][i,1],
          "Input served":result["served"][i,0],"Output served":result["served"][i,1],
          "Input raw demand":result["raw_demand"][i,0],"Output raw demand":result["raw_demand"][i,1],
          "Revenue":result["revenue"][i],"Investment cost":result["investment_cost"][i],
          "Net profit":result["profit"][i],"Input cap binding":bool(result["capacity_binding"][i,0]),
          "Output cap binding":bool(result["capacity_binding"][i,1])})
    return pd.DataFrame(rows)
