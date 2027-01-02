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
- \`app_v2.py\`: Streamlit dashboard
- \`tests/test_model_v2.py\`: model checks

Run:
\`\`\`bash
streamlit run app_v2.py
pytest -q
\`\`\`

For firm i and token segment s (input or output):
\`\`\`
D_is = a_is + theta_s(q_i0+r_i) - beta_s*p_is
       + gamma_s*mean(p_js, j != i)
Q_is = min(max(D_is, 0), L_is)
profit_i = sum_s((p_is-c_is)*Q_is) - (k_i/2)*r_i^2
\`\`\`

The two token classes are separate demand segments. This permits independent input/output prices. The capacity cap applies to served standardized workload units in each segment; it is not yet a user-level token budget or a complete subscription-menu model.

V2 solves the price stage using iterated best responses and the investment stage using nested best responses. Convergence is checked, but iterative best responses are not guaranteed to converge for all parameter combinations. Verify results from alternative starting prices and parameter perturbations before treating them as research findings. The third firm is generic; provider-like labels do not imply provider-specific parameter estimates.


### V2 demand specification (logit market shares)

For firm i and token segment s:

\`u_is = theta_s(q_i0+r_i) - beta_s*p_is\`

\`D_is = M_s * exp(u_is) / [1 + exp(u_is) + gamma_s*sum_{j != i} exp(u_js)]\`

\`Q_is = min(D_is, L_is)\`

The outside option is represented by the 1 in the denominator. The gamma parameter weights rival alternatives. With gamma=1 this is the standard symmetric logit denominator; adding a firm adds another alternative and redistributes a fixed segment market size rather than creating a new market for every entrant. Input and output token workloads are separate segments with independent prices and capacity limits.

The numerical solver uses nested iterated best responses. The reported equilibrium is a converged numerical candidate, not a formal global-equilibrium proof. Check convergence from multiple starting prices and investment levels for serious empirical work.
