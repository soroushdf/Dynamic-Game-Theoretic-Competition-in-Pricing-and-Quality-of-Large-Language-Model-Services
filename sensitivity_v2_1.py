"""Generate a sensitivity grid for firm count, price sensitivity and capacity.

Price sensitivity is used as a transparent proxy for competitive pressure in this
differentiated Logit setting. Provider attractiveness gamma is held fixed at 1.
"""
import itertools
import numpy as np
import pandas as pd
from model_v2 import default_parameters, solve_spe

def run_grid():
    rows = []
    for n, beta, cap in itertools.product((2, 3), (0.20, 0.35, 0.50), (np.inf, 12.0, 7.0)):
        p = default_parameters(n, cap, cap)
        p.beta[:] = beta
        p.gamma[:] = 1.0
        try:
            e = solve_spe(p)
            rows.append({"firms": n, "price_sensitivity_beta": beta,
                "capacity_per_segment": "unlimited" if np.isinf(cap) else cap,
                "mean_price": float(np.mean(e["prices"])),
                "mean_served_per_firm_segment": float(np.mean(e["served"])),
                "mean_profit_per_firm": float(np.mean(e["profit"])),
                "total_served_market_share": float(np.mean(np.sum(e["served"], axis=0) / p.market_size)),
                "mean_quality_investment": float(np.mean(e["investment"])),
                "converged": True})
        except RuntimeError as exc:
            rows.append({"firms": n, "price_sensitivity_beta": beta,
                "capacity_per_segment": "unlimited" if np.isinf(cap) else cap,
                "converged": False, "error": str(exc)})
    df = pd.DataFrame(rows)
    df.to_csv("sensitivity_v2_1.csv", index=False)
    print(df.to_string(index=False))
    return df

if __name__ == "__main__":
    run_grid()
