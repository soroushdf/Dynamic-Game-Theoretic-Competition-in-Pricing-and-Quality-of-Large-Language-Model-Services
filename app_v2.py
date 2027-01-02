import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from model_v2 import default_parameters, solve_spe, result_table

st.set_page_config(page_title="LLM Competition V2.1", page_icon="📈", layout="wide")
st.title("LLM API Competition — Version 2.1")
st.caption("Common-denominator Logit • separate input/output prices • provider throughput caps • 2/3 firms")
st.warning("Illustrative model only: outputs are not estimates of actual provider costs, profits, or market shares.")

with st.sidebar:
    st.header("Market structure")
    n = st.radio("Number of firms", [2, 3], horizontal=True)
    st.header("Demand")
    a = st.slider("Potential market size per segment", 20., 300., 100., 5.)
    bi = st.slider("Input price sensitivity", .05, 1.5, .35, .01)
    bo = st.slider("Output price sensitivity", .05, 1.5, .35, .01)
    gi = st.slider("Input provider attractiveness vs outside option", .1, 3., 1., .05)
    go = st.slider("Output provider attractiveness vs outside option", .1, 3., 1., .05)
    ti = st.slider("Input quality sensitivity", .01, .5, .08, .01)
    to = st.slider("Output quality sensitivity", .01, .5, .08, .01)
    st.header("Provider throughput limits")
    caps = st.checkbox("Enable provider capacity limits", False)
    ci = st.number_input("Input capacity per firm", min_value=.1, value=12., step=.5) if caps else float("inf")
    co = st.number_input("Output capacity per firm", min_value=.1, value=12., step=.5) if caps else float("inf")

p = default_parameters(n, ci, co)
p.market_size[:] = a
p.beta = np.array([bi, bo])
p.gamma = np.array([gi, go])
p.theta = np.array([ti, to])
labels = ["Firm A", "Firm B", "Third entrant"][:n]
with st.sidebar:
    st.header("Firm-specific assumptions")
    for i, label in enumerate(labels):
        with st.expander(label, expanded=(i == 0)):
            p.cost[i, 0] = st.number_input("Input marginal cost", 0., 20., 2., .1, key=f"ci{i}")
            p.cost[i, 1] = st.number_input("Output marginal cost", 0., 20., 2., .1, key=f"co{i}")
            p.invest_cost[i] = st.number_input("Quality investment coefficient", .1, 30., 8., .1, key=f"k{i}")
            p.initial_quality[i] = st.number_input("Initial quality", 0., 10., 0., .1, key=f"q{i}")

try:
    e = solve_spe(p)
    df = result_table(e, labels)
    st.subheader("Numerical sequential-game equilibrium candidate")
    cols = st.columns(n)
    for i in range(n):
        cols[i].metric(labels[i] + " net profit", f"{e['profit'][i]:.3f}")
        cols[i].caption(f"Input {e['prices'][i,0]:.3f} | Output {e['prices'][i,1]:.3f}")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(f"Investment iterations: {e['investment_iterations']} | Price iterations: {e['price_iterations']}")
    x = np.arange(n); w = .35
    st.subheader("Equilibrium prices")
    fig, ax = plt.subplots()
    ax.bar(x-w/2, e["prices"][:,0], w, label="Input")
    ax.bar(x+w/2, e["prices"][:,1], w, label="Output")
    ax.set_xticks(x, labels); ax.set_ylabel("Model price units"); ax.legend(); ax.grid(axis="y", alpha=.25)
    st.pyplot(fig); plt.close(fig)
    st.subheader("Raw demand, served demand and capacity")
    fig, ax = plt.subplots()
    ax.bar(x-w/2, e["raw_demand"][:,0], w, label="Input raw")
    ax.bar(x+w/2, e["raw_demand"][:,1], w, label="Output raw")
    ax.set_xticks(x, labels); ax.set_ylabel("Workload units"); ax.legend(); ax.grid(axis="y", alpha=.25)
    st.pyplot(fig); plt.close(fig)
    st.download_button("Download equilibrium CSV", df.to_csv(index=False).encode(), "llm_v2_1_equilibrium.csv", "text/csv")
    if np.any(e["capacity_binding"]):
        st.info("At least one provider capacity constraint is binding. Served demand is capped; raw demand remains separately reported.")
    else:
        st.success("No provider capacity constraint is binding.")
except Exception as exc:
    st.error(f"Could not compute equilibrium candidate: {exc}")
    st.info("Try a less extreme parameter combination. Iterated best responses may fail to converge for some configurations.")

with st.expander("Model equations and interpretation"):
    st.markdown(r"""
    For firm i and segment s (input/output):
    - Utility: $u_{is}=\theta_s(q_{i0}+r_i)-\beta_s p_{is}$
    - Common-denominator Logit: $D_{is}=M_s\frac{\gamma_s e^{u_{is}}}{1+\gamma_s\sum_j e^{u_{js}}}$
    - Served workload: $Q_{is}=\min(D_{is},L_{is})$
    - Profit: $\pi_i=\sum_s(p_{is}-c_{is})Q_{is}-\frac{k_i}{2}r_i^2$
    
    Here $\gamma_s$ is the attractiveness of the provider category relative to the outside option, not a firm-specific rival multiplier.
    $L_{is}$ is provider throughput capacity per segment. It is not a per-user token allowance or API rate limit.
    """)
