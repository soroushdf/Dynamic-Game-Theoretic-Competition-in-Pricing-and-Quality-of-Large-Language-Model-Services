import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from model import Parameters, solve_equilibrium, no_investment_outcome, outcome, symmetric_investment_cost_sensitivity

st.set_page_config(page_title="LLM API Competition | Game Theory Lab", page_icon="📊", layout="wide")
st.title("LLM API Competition — Interactive Game Theory Lab")
st.caption("Two firms • sequential quality investment and API price competition • illustrative model, not company financial estimates")

with st.sidebar:
    st.header("Economic parameters")
    st.caption("Change a parameter and the equilibrium recalculates automatically.")
    a = st.slider("Base market size (a)", 1.0, 30.0, 10.0, 0.5)
    beta = st.slider("Own-price sensitivity (β)", 0.5, 6.0, 2.0, 0.1)
    gamma = st.slider("Cross-price substitution (γ)", 0.0, 8.0, 1.0, 0.1)
    theta = st.slider("Quality sensitivity (θ)", 0.0, 6.0, 2.0, 0.1)
    st.divider()
    cA = st.number_input("Firm A marginal service cost (cA)", min_value=0.0, value=2.0, step=0.1)
    cB = st.number_input("Firm B marginal service cost (cB)", min_value=0.0, value=2.0, step=0.1)
    kA = st.number_input("Firm A quality investment cost (kA)", min_value=0.1, value=4.0, step=0.1)
    kB = st.number_input("Firm B quality investment cost (kB)", min_value=0.1, value=4.0, step=0.1)
    qA0 = st.number_input("Firm A initial quality (qA0)", min_value=0.0, value=0.0, step=0.1)
    qB0 = st.number_input("Firm B initial quality (qB0)", min_value=0.0, value=0.0, step=0.1)

p = Parameters(a=a, beta=beta, gamma=gamma, theta=theta, cA=cA, cB=cB, kA=kA, kB=kB, qA0=qA0, qB0=qB0)
try:
    eq = solve_equilibrium(p)
    no = no_investment_outcome(p)
    st.subheader("Subgame-perfect equilibrium")
    cols = st.columns(4)
    cols[0].metric("Firm A effective price", f"{eq['P_A']:.3f}")
    cols[1].metric("Firm B effective price", f"{eq['P_B']:.3f}")
    cols[2].metric("Firm A net profit", f"{eq['profit_A']:.3f}")
    cols[3].metric("Firm B net profit", f"{eq['profit_B']:.3f}")

    st.subheader("Equilibrium detail")
    frame = pd.DataFrame([
        {"Metric":"Quality investment","Firm A":eq["r_A"],"Firm B":eq["r_B"]},
        {"Metric":"Final quality","Firm A":eq["q_A"],"Firm B":eq["q_B"]},
        {"Metric":"Effective API price","Firm A":eq["P_A"],"Firm B":eq["P_B"]},
        {"Metric":"Demand / standardized baskets","Firm A":eq["D_A"],"Firm B":eq["D_B"]},
        {"Metric":"Revenue","Firm A":eq["revenue_A"],"Firm B":eq["revenue_B"]},
        {"Metric":"Operating profit before quality cost","Firm A":eq["operating_profit_A"],"Firm B":eq["operating_profit_B"]},
        {"Metric":"Quality investment cost","Firm A":eq["investment_cost_A"],"Firm B":eq["investment_cost_B"]},
        {"Metric":"Net profit","Firm A":eq["profit_A"],"Firm B":eq["profit_B"]},
    ])
    st.dataframe(frame.style.format({"Firm A":"{:.3f}","Firm B":"{:.3f}"}), use_container_width=True, hide_index=True)

    st.subheader("Comparison: no quality investment vs endogenous investment")
    comp = pd.DataFrame([
        {"Scenario":"No investment","Firm A price":no["P_A"],"Firm B price":no["P_B"],"Firm A demand":no["D_A"],"Firm B demand":no["D_B"],"Firm A profit":no["profit_A"],"Firm B profit":no["profit_B"]},
        {"Scenario":"Endogenous investment","Firm A price":eq["P_A"],"Firm B price":eq["P_B"],"Firm A demand":eq["D_A"],"Firm B demand":eq["D_B"],"Firm A profit":eq["profit_A"],"Firm B profit":eq["profit_B"]}
    ])
    st.dataframe(comp.style.format({c:"{:.3f}" for c in comp.columns if c!="Scenario"}), use_container_width=True, hide_index=True)

    st.subheader("Profit as own quality investment changes")
    grid = np.linspace(0, max(5.0, 2*eq["r_A"]+1), 150)
    prof=[]
    for r in grid:
        val=outcome(float(r), eq["r_B"], p)
        prof.append(val["profit_A"])
    fig, ax = plt.subplots()
    ax.plot(grid, prof, label="Firm A profit")
    ax.axvline(eq["r_A"], linestyle="--", label=f"Equilibrium rA={eq['r_A']:.2f}")
    ax.set_xlabel("Firm A quality investment rA")
    ax.set_ylabel("Firm A net profit")
    ax.set_title("Firm A: profit vs quality investment (Firm B held at equilibrium)")
    ax.grid(True); ax.legend()
    st.pyplot(fig); plt.close(fig)

    st.subheader("Sensitivity to investment-cost parameter")
    k_grid = np.linspace(max(0.5, min(kA,kB)*0.5), max(kA,kB)*2.0, 25)
    k_mid = float((kA+kB)/2)
    sens = pd.DataFrame(symmetric_investment_cost_sensitivity(k_grid, p))
    fig2, ax = plt.subplots()
    ax.plot(sens["k"], sens["price"], marker=".", label="Equilibrium price")
    ax.set_xlabel("Symmetric investment cost k")
    ax.set_ylabel("Equilibrium effective price")
    ax2 = ax.twinx()
    ax2.plot(sens["k"], sens["profit"], marker=".", linestyle="--", label="Net profit")
    ax2.set_ylabel("Equilibrium net profit")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines+lines2, labels+labels2, loc="best")
    ax.set_title("Price and profit under investment-cost sensitivity")
    ax.grid(True)
    st.pyplot(fig2); plt.close(fig2)
    st.download_button("Download equilibrium table (CSV)", frame.to_csv(index=False).encode("utf-8"), "equilibrium.csv", "text/csv")
    st.download_button("Download sensitivity data (CSV)", sens.to_csv(index=False).encode("utf-8"), "sensitivity.csv", "text/csv")
    st.success("Interior equilibrium computed. All displayed quantities are model units.")
except Exception as exc:
    st.error(f"No valid interior equilibrium for this parameter combination: {exc}")
    st.info("Try increasing β, reducing γ or θ, or changing the investment-cost coefficients. Boundary equilibria are not yet implemented.")

with st.expander("Model equations and interpretation"):
    st.markdown(r"""
    **Demand**
    $$D_A=a+\theta(q_{A0}+r_A)-\beta P_A+\gamma P_B$$
    $$D_B=a+\theta(q_{B0}+r_B)-\beta P_B+\gamma P_A$$
    **Profit**
    $$\pi_i=(P_i-c_i)D_i-\frac{k_i}{2}r_i^2$$
    **Price-stage first-order conditions**
    $$2\beta P_A-\gamma P_B=a+\theta(q_{A0}+r_A)+\beta c_A$$
    $$2\beta P_B-\gamma P_A=a+\theta(q_{B0}+r_B)+\beta c_B$$
    
    Solve the price subgame first, then solve the investment first-order conditions (backward induction).
    """)
st.caption("Academic prototype. Do not interpret illustrative model units as real provider prices, costs, or profits.")
