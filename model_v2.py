"""V2.1: N-firm LLM API competition with common-denominator logit demand.

Firms choose quality investment simultaneously, then input/output prices.
Capacity is a hard provider throughput limit per firm and segment (not a per-user token budget).
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar

@dataclass
class V2Parameters:
    market_size: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray                 # provider-category attractiveness vs outside option
    theta: np.ndarray
    cost: np.ndarray
    invest_cost: np.ndarray
    initial_quality: np.ndarray
    capacity: np.ndarray
    price_max: float = 100.0
    investment_max: float = 20.0

    @property
    def n(self):
        return int(self.cost.shape[0])

    def validate(self):
        n = self.n
        specs = {"market_size": (self.market_size, (2,)), "beta": (self.beta, (2,)),
                 "gamma": (self.gamma, (2,)), "theta": (self.theta, (2,)),
                 "cost": (self.cost, (n, 2)), "invest_cost": (self.invest_cost, (n,)),
                 "initial_quality": (self.initial_quality, (n,)), "capacity": (self.capacity, (n, 2))}
        if n not in (2, 3):
            raise ValueError("Only two or three firms are supported.")
        for name, (arr, shape) in specs.items():
            if np.asarray(arr).shape != shape:
                raise ValueError(f"{name} must have shape {shape}.")
        if np.any(self.market_size <= 0) or np.any(self.beta <= 0) or np.any(self.gamma <= 0) or np.any(self.theta < 0):
            raise ValueError("Market size, beta and gamma must be positive; theta nonnegative.")
        if np.any(self.cost < 0) or np.any(self.invest_cost <= 0) or np.any(self.capacity <= 0):
            raise ValueError("Costs must be nonnegative; investment costs and capacities positive.")
        if self.price_max <= 0 or self.investment_max < 0:
            raise ValueError("Price and investment bounds are invalid.")

def default_parameters(n=2, cap_input=np.inf, cap_output=np.inf):
    if n not in (2, 3):
        raise ValueError("n must be 2 or 3")
    return V2Parameters(np.array([100., 100.]), np.array([.35, .35]), np.array([1., 1.]),
        np.array([.08, .08]), np.full((n, 2), 2.), np.full(n, 8.), np.zeros(n),
        np.tile([cap_input, cap_output], (n, 1)))

def utilities(prices, r, p, s):
    return p.theta[s] * (p.initial_quality + r) - p.beta[s] * prices[:, s]

def raw_demands(prices, r, p, s):
    """Common-denominator multinomial logit; total provider demand cannot exceed M_s."""
    u = utilities(prices, r, p, s)
    weights = p.gamma[s] * np.exp(np.clip(u, -700, 700))
    denom = 1.0 + np.sum(weights)
    return p.market_size[s] * weights / denom

def raw_demand(i, s, prices, r, p):
    return float(raw_demands(prices, r, p, s)[i])

def served_quantities(prices, r, p):
    raw = np.column_stack([raw_demands(prices, r, p, s) for s in range(2)])
    return raw, np.minimum(raw, p.capacity)

def served_quantity(i, s, prices, r, p):
    return float(min(raw_demand(i, s, prices, r, p), p.capacity[i, s]))

def firm_profit(i, prices, r, p):
    raw, served = served_quantities(prices, r, p)
    operating = np.sum((prices[i] - p.cost[i]) * served[i])
    return float(operating - .5 * p.invest_cost[i] * r[i] ** 2)

def _global_bounded_max(fun, lo, hi, grid_size=41):
    """Grid-bracketed scalar maximization is more robust around capacity kinks."""
    grid = np.linspace(lo, hi, grid_size)
    vals = np.array([fun(x) for x in grid])
    k = int(np.argmax(vals))
    candidates = [(float(vals[k]), float(grid[k]))]
    if grid_size > 1:
        left = grid[max(k - 1, 0)]
        right = grid[min(k + 1, grid_size - 1)]
        if right > left:
            opt = minimize_scalar(lambda x: -fun(x), bounds=(left, right),
                                  method="bounded", options={"xatol": 1e-7, "maxiter": 100})
            candidates.append((-float(opt.fun), float(opt.x)))
    candidates.extend([(float(vals[0]), lo), (float(vals[-1]), hi)])
    return max(candidates, key=lambda z: z[0])[1]

def solve_price_equilibrium(r, p, initial_prices=None, tol=1e-7, max_iter=1000):
    p.validate()
    prices = np.tile(p.cost + 2.0, (1, 1)) if initial_prices is None else np.array(initial_prices, dtype=float).copy()
    if prices.shape != (p.n, 2):
        raise ValueError("initial_prices must have shape (N,2)")
    prices = np.clip(prices, 0.0, p.price_max)
    for iteration in range(1, max_iter + 1):
        old = prices.copy()
        new = old.copy()
        for i in range(p.n):
            for s in range(2):
                def objective(price):
                    candidate = old.copy()
                    candidate[i, s] = price
                    q = served_quantity(i, s, candidate, r, p)
                    return (price - p.cost[i, s]) * q
                new[i, s] = _global_bounded_max(objective, 0.0, p.price_max)
        prices = new
        if np.max(np.abs(prices - old)) < tol:
            break
    else:
        raise RuntimeError("Price best-response iteration did not converge.")
    raw, served = served_quantities(prices, r, p)
    return prices, served, raw, iteration

def solve_spe(p, investment_tol=2e-3, investment_max_iter=40, price_tol=1e-6):
    """Nested best responses. A converged candidate is not a global-equilibrium proof."""
    p.validate()
    r = np.zeros(p.n)
    prices = None
    for outer in range(1, investment_max_iter + 1):
        old = r.copy()
        for i in range(p.n):
            def objective(x):
                candidate = r.copy()
                candidate[i] = x
                try:
                    pp, _, _, _ = solve_price_equilibrium(candidate, p, prices, tol=price_tol)
                    return firm_profit(i, pp, candidate, p)
                except RuntimeError:
                    return -1e30
            r[i] = _global_bounded_max(objective, 0.0, p.investment_max, grid_size=25)
            prices, _, _, _ = solve_price_equilibrium(r, p, prices, tol=price_tol)
        if np.max(np.abs(r - old)) < investment_tol:
            break
    else:
        raise RuntimeError("Investment best-response iteration did not converge.")
    prices, served, raw, pit = solve_price_equilibrium(r, p, prices, tol=price_tol)
    profit = np.array([firm_profit(i, prices, r, p) for i in range(p.n)])
    revenue = np.sum(prices * served, axis=1)
    return {"investment": r, "quality": p.initial_quality + r, "prices": prices,
            "served": served, "raw_demand": raw, "profit": profit, "revenue": revenue,
            "investment_cost": .5 * p.invest_cost * r**2, "price_iterations": pit,
            "investment_iterations": outer,
            "capacity_binding": np.isfinite(p.capacity) & (served >= p.capacity - 1e-6),
            "market_share": served / p.market_size[None, :]}

def result_table(result, names=None):
    import pandas as pd
    n = len(result["investment"])
    names = names or [f"Firm {i+1}" for i in range(n)]
    rows = []
    for i, name in enumerate(names):
        rows.append({"Firm": name, "Investment": result["investment"][i], "Quality": result["quality"][i],
          "Input price": result["prices"][i, 0], "Output price": result["prices"][i, 1],
          "Input raw demand": result["raw_demand"][i, 0], "Output raw demand": result["raw_demand"][i, 1],
          "Input served": result["served"][i, 0], "Output served": result["served"][i, 1],
          "Input market share": result["market_share"][i, 0], "Output market share": result["market_share"][i, 1],
          "Revenue": result["revenue"][i], "Investment cost": result["investment_cost"][i],
          "Net profit": result["profit"][i], "Input cap binding": bool(result["capacity_binding"][i, 0]),
          "Output cap binding": bool(result["capacity_binding"][i, 1])})
    return pd.DataFrame(rows)
