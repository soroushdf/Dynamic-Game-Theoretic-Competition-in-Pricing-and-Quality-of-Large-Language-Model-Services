# Dynamic Game-Theoretic Competition in Pricing and Quality of Large Language Model Services

An educational, reproducible model of two-firm competition in LLM API services. Firms choose quality investment first and API-equivalent prices second. A Streamlit dashboard lets users change economic parameters and inspect equilibrium prices, demand, quality investment, and profits.

> **Research integrity:** default parameter values are illustrative teaching assumptions, not estimates of OpenAI, Anthropic, or any provider's confidential costs, demand, or profits. Public API prices are not marginal production costs.

## Model

For firms A and B:

- Quality: $q_i=q_{i0}+r_i$
- Demand: $D_A=a+\theta q_A-\beta P_A+\gamma P_B$ and analogously for B
- Profit: $\pi_i=(P_i-c_i)D_i-\frac{k_i}{2}r_i^2$

Here $P_i$ is an **effective standardized-basket price**, not necessarily either input or output token price separately. For a basket with output/input token ratio $\rho$:

$P_i=p_i^{in}+\rho p_i^{out}$

The game has two stages: firms choose investments simultaneously; after observing investments, they choose prices simultaneously. We solve by backward induction.

### Stage 2: price equilibrium

For given investments, the first-order conditions are:

$2\beta P_A-\gamma P_B=a+\theta(q_{A0}+r_A)+\beta c_A$

$2\beta P_B-\gamma P_A=a+\theta(q_{B0}+r_B)+\beta c_B$

The price system is uniquely solvable when $2\beta>\gamma\geq0$.

### Stage 1: investment equilibrium

Using the price-stage envelope condition:

$\frac{\partial\pi_i}{\partial r_i}=2\beta(P_i-c_i)\frac{\partial P_i}{\partial r_i}-k_i r_i=0$

The code solves the simultaneous investment first-order conditions numerically and checks feasibility and local concavity assumptions. It is an interior-equilibrium solver; it reports infeasible/boundary cases instead of silently treating them as valid interior solutions.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

For the command-line run:

```bash
python model.py
pytest -q
```

## Interactive dashboard

The dashboard exposes:
- market scale $a$
- own-price sensitivity $\beta$
- cross-price substitution $\gamma$
- quality sensitivity $\theta$
- marginal service costs $c_A,c_B$
- quality investment cost coefficients $k_A,k_B$
- initial qualities $q_{A0},q_{B0}$

It reports equilibrium decisions, quantities, revenues, operating profits, investment costs, net profits, a no-investment comparison, and sensitivity plots.

## Scope and limitations

1. Linear demand is a tractable teaching specification, not an estimated demand system.
2. The model uses a standardized API basket to combine input and output token prices. A later extension should let firms choose input and output prices separately and account for different user workloads.
3. Marginal inference cost and quality-investment cost are generally not directly observable from list prices.
4. The interior solution assumes positive demand and nonnegative investment; corner cases require a constrained equilibrium treatment.
5. The current model is two-firm. Entry by a third provider is a planned extension and should be solved as a separate N-firm model.
6. Subscription plans, usage caps, caching, batching, latency, context limits, and model-specific user segments are not yet represented.

## Repository layout

- `model.py`: analytical/numerical equilibrium model
- `app.py`: interactive Streamlit dashboard
- `tests/test_model.py`: reproducibility and economic sanity checks
- `requirements.txt`: dependencies

## Citation and reproducibility

Please cite this repository when reusing the code. Record the exact parameter set and date for every reported scenario. Never label illustrative model outputs as actual company profits or costs.
