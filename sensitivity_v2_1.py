"""Generate a sensitivity grid for firm count, provider attractiveness and capacity."""
import itertools
import numpy as np
import pandas as pd
from model_v2 import default_parameters, solve_spe

def run_grid():
    rows = []
    for n, gamma, cap in itertools.product((2, 3), (0.5, 1.0, 1.5), (np.inf, 12.0, 7.0)):
        p = default_parameters(n, cap, cap)
        p.gamma[:] = gamma
        try:
            e = solve_spe(p)
            rows.append({"firms": n, "provider_attractiveness": gamma,
                "capacity_per_segment": "unlimited" if np.isinf(cap) else cap,
                "mean_price": float(np.mean(e["prices"])),
                "mean_served_per_firm_segment": float(np.mean(e["served"])),
                "mean_profit_per_firm": float(np.mean(e["profit"])),
                "total_served_market_share": float(np.mean(np.sum(e["served"], axis=0) / p.market_size)),
                "mean_quality_investment": float(np.mean(e["investment"])),
                "converged": True})
        except RuntimeError as exc:
            rows.append({"firms": n, "provider_attractiveness": gamma,
                "capacity_per_segment": "unlimited" if np.isinf(cap) else cap,
                "converged": False, "error": str(exc)})
    df = pd.DataFrame(rows)
    df.to_csv("sensitivity_v2_1.csv", index=False)
    print(df.to_string(index=False))
    return df

if __name__ == "__main__":
    run_grid()
