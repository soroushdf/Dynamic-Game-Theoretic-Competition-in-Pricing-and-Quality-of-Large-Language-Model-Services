"""Two-firm sequential game: quality investment followed by API price competition.

All default parameters are illustrative. This is not an empirical estimate of any provider.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any
import numpy as np
from scipy.optimize import root

@dataclass(frozen=True)
class Parameters:
    a: float = 10.0
    beta: float = 2.0
    gamma: float = 1.0
    theta: float = 2.0
    cA: float = 2.0
    cB: float = 2.0
    kA: float = 4.0
    kB: float = 4.0
    qA0: float = 0.0
    qB0: float = 0.0

    def validate(self) -> None:
        if self.a <= 0:
            raise ValueError("a must be positive.")
        if self.beta <= 0 or self.gamma < 0 or self.gamma >= 2*self.beta:
            raise ValueError("Require beta > 0 and 0 <= gamma < 2*beta.")
        if self.theta < 0:
            raise ValueError("theta must be nonnegative.")
        if min(self.kA, self.kB) <= 0:
            raise ValueError("kA and kB must be positive.")
        if min(self.cA, self.cB) < 0:
            raise ValueError("Costs must be nonnegative.")

def prices_given_investment(rA: float, rB: float, p: Parameters) -> tuple[float, float]:
    """Unique interior price Nash equilibrium conditional on investments."""
    p.validate()
    b, g = p.beta, p.gamma
    mat = np.array([[2*b, -g], [-g, 2*b]], dtype=float)
    rhs = np.array([
        p.a + p.theta*(p.qA0+rA) + b*p.cA,
        p.a + p.theta*(p.qB0+rB) + b*p.cB
    ], dtype=float)
    PA, PB = np.linalg.solve(mat, rhs)
    return float(PA), float(PB)

def outcome(rA: float, rB: float, p: Parameters) -> Dict[str, float]:
    PA, PB = prices_given_investment(rA, rB, p)
    qA, qB = p.qA0+rA, p.qB0+rB
    DA = p.a + p.theta*qA - p.beta*PA + p.gamma*PB
    DB = p.a + p.theta*qB - p.beta*PB + p.gamma*PA
    KA, KB = 0.5*p.kA*rA*rA, 0.5*p.kB*rB*rB
    revA, revB = PA*DA, PB*DB
    opA, opB = (PA-p.cA)*DA, (PB-p.cB)*DB
    return {
        "P_A": PA, "P_B": PB, "q_A": qA, "q_B": qB,
        "D_A": float(DA), "D_B": float(DB),
        "revenue_A": float(revA), "revenue_B": float(revB),
        "operating_profit_A": float(opA), "operating_profit_B": float(opB),
        "investment_cost_A": float(KA), "investment_cost_B": float(KB),
        "profit_A": float(opA-KA), "profit_B": float(opB-KB),
        "r_A": float(rA), "r_B": float(rB)
    }

def investment_focs(r: np.ndarray, p: Parameters) -> np.ndarray:
    rA, rB = map(float, r)
    PA, PB = prices_given_investment(rA, rB, p)
    den = 4*p.beta**2-p.gamma**2
    dP_dr = 2*p.beta*p.theta/den
    return np.array([
        2*p.beta*(PA-p.cA)*dP_dr-p.kA*rA,
        2*p.beta*(PB-p.cB)*dP_dr-p.kB*rB
    ])

def solve_equilibrium(p: Parameters = Parameters()) -> Dict[str, float]:
    """Solve the interior SPE by backward induction.

    Raises ValueError if the computed root is outside the interior feasible region.
    """
    p.validate()
    sol = root(lambda x: investment_focs(x, p), x0=np.array([1.0, 1.0]))
    if not sol.success or np.linalg.norm(investment_focs(sol.x, p), ord=np.inf) > 1e-7:
        raise RuntimeError(f"Investment solver failed: {sol.message}")
    rA, rB = map(float, sol.x)
    if rA < -1e-8 or rB < -1e-8:
        raise ValueError("Interior solution implies negative investment; solve a boundary equilibrium.")
    res = outcome(max(0.0, rA), max(0.0, rB), p)
    if res["D_A"] <= 0 or res["D_B"] <= 0:
        raise ValueError("Interior solution implies non-positive demand; solve a constrained-demand case.")
    # Local second-order checks for own investment after substituting price equilibrium.
    den = 4*p.beta**2-p.gamma**2
    dPA = 2*p.beta*p.theta/den
    second_A = 2*p.beta*dPA*dPA-p.kA
    second_B = 2*p.beta*dPA*dPA-p.kB
    if second_A >= 0 or second_B >= 0:
        raise ValueError("Investment objective is not locally strictly concave under these parameters.")
    res.update({"second_order_A": float(second_A), "second_order_B": float(second_B)})
    return res

def no_investment_outcome(p: Parameters = Parameters()) -> Dict[str, float]:
    """Conditional price equilibrium at rA=rB=0."""
    return outcome(0.0, 0.0, p)

def standardized_basket_price(input_price: float, output_price: float, output_input_ratio: float = 0.25) -> float:
    """Price of one standardized basket per million input tokens plus ratio*million output tokens."""
    if min(input_price, output_price, output_input_ratio) < 0:
        raise ValueError("Prices and output/input ratio must be nonnegative.")
    return input_price + output_input_ratio*output_price

def symmetric_investment_cost_sensitivity(k_values, p: Parameters = Parameters()):
    rows=[]
    for kval in k_values:
        pp = Parameters(**{**asdict(p), "kA": float(kval), "kB": float(kval)})
        eq = solve_equilibrium(pp)
        rows.append({"k": float(kval), "investment": eq["r_A"], "price": eq["P_A"],
                     "demand": eq["D_A"], "profit": eq["profit_A"]})
    return rows

if __name__ == "__main__":
    from pprint import pprint
    print("Illustrative two-firm interior SPE:")
    pprint(solve_equilibrium())
    print("\nNo-investment price-stage outcome:")
    pprint(no_investment_outcome())
