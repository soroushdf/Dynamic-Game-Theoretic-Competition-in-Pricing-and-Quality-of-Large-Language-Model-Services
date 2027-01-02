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


## Version 2: separate input/output token prices, usage caps, and third-firm entry

V2 is implemented in separate files so the original model remains intact:
- \`model_v2.py\`: numerical two- or three-firm sequential game
- \`app_v2.py\`: interactive Streamlit dashboard
- \`tests/test_model_v2.py\`: model checks

Run the new dashboard and tests:

\`\`\`bash
streamlit run app_v2.py
pytest -q
\`\`\`

### Demand and market shares

For firm i and token segment s (input or output), define utility:

\`u_is = theta_s(q_i0+r_i) - beta_s*p_is\`

Demand follows a differentiated logit model with an outside option:

\`D_is = M_s * exp(u_is) / [1 + exp(u_is) + gamma_s*sum_{j != i} exp(u_js)]\`

Served demand is subject to a hard capacity limit:

\`Q_is = min(D_is, L_is)\`

Profit is:

\`profit_i = sum_s((p_is-c_is)*Q_is) - (k_i/2)*r_i^2\`

The input and output token classes are separate demand segments. This permits independent input/output prices and separate capacity limits. The logit denominator redistributes a fixed market size across firms and an outside option; entry by a third provider therefore changes market shares rather than mechanically creating a new market for each firm. The parameter gamma weights rival alternatives.

### Numerical method and limitations

V2 solves the price stage using iterated best responses and the investment stage using nested best responses. Convergence is checked, but iterative best responses are not guaranteed to converge for all parameter combinations. The result is a converged numerical candidate, not a formal global-equilibrium proof. For research use, test multiple starting points and parameter perturbations.

The capacity limit is applied to served standardized workload units separately for input and output segments. It is not yet a user-level token budget, queueing model, or a full subscription-menu mechanism. The third firm is generic; provider-like labels do not imply provider-specific parameter estimates.

All defaults are illustrative. Public API list prices do not reveal marginal inference costs or confidential quality-investment costs.


## Version 2.1 corrections and sensitivity analysis

V2.1 supersedes the V2 demand and capacity description above:

- **Common-denominator Logit:** for each segment, D_is = M_s * gamma_s * exp(u_is) / (1 + gamma_s * sum_j exp(u_js)). The same denominator is used for every firm, so total raw provider demand cannot exceed the potential market size. gamma_s now means provider-category attractiveness relative to the outside option; it is not a firm-specific rival multiplier.
- **Capacity semantics:** L_is is a hard provider throughput limit for firm i and segment s. Raw demand and served workload are reported separately. It is not a per-user token budget or an API rate limit.
- **Capacity-aware numerical optimization:** scalar best responses use a grid-bracketed search to better handle the kinks created by hard capacity constraints. Iterative convergence is checked, but a converged candidate is not a proof of global equilibrium.
- **Dashboard correction:** the market-size slider updates market_size directly; the invalid legacy p.a assignment is removed.

Run the V2.1 dashboard, tests, and sensitivity grid:

```bash
streamlit run app_v2.py
pytest -q
python sensitivity_v2_1.py
```

The sensitivity grid varies firm count (2/3), provider-category attractiveness (0.5/1.0/1.5), and per-segment throughput capacity (unlimited/12/7). It writes sensitivity_v2_1.csv. The values remain illustrative model outputs, not provider-specific empirical estimates.
