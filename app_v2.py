import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from model_v2 import default_parameters, solve_spe, result_table

st.set_page_config(page_title="LLM Competition V2",page_icon="📈",layout="wide")
st.title("LLM API Competition — Version 2")
st.caption("Separate input/output token prices • usage caps • two- or three-firm competition")
st.warning("Illustrative model only: outputs are not estimates of actual provider costs, profits, or market shares.")

with st.sidebar:
    st.header("Market structure")
    n=st.radio("Number of firms",[2,3],horizontal=True)
    st.header("Demand")
    a=st.slider("Base demand per segment",2.,30.,10.,.5)
    bi=st.slider("Input own-price sensitivity",.2,6.,2.,.1)
    bo=st.slider("Output own-price sensitivity",.2,6.,2.,.1)
    gi=st.slider("Input rival-attractiveness weight",0.,2.,1.,.05)
    go=st.slider("Output rival-attractiveness weight",0.,2.,1.,.05)
    ti=st.slider("Input quality sensitivity",.01,.5,.08,.01)
    to=st.slider("Output quality sensitivity",.01,.5,.08,.01)
    st.header("Usage caps")
    caps=st.checkbox("Enable usage caps",True)
    ci=st.number_input("Input cap per firm",min_value=.1,value=7.,step=.5) if caps else float("inf")
    co=st.number_input("Output cap per firm",min_value=.1,value=5.,step=.5) if caps else float("inf")

p=default_parameters(n,ci,co)
p.a[:,:]=a; p.beta=np.array([bi,bo]); p.gamma=np.array([gi,go]); p.theta=np.array([ti,to])
labels=["Firm A","Firm B","Third entrant"][:n]
with st.sidebar:
    st.header("Firm-specific assumptions")
    for i,label in enumerate(labels):
        with st.expander(label,expanded=(i==0)):
            p.cost[i,0]=st.number_input("Input marginal cost",0.,20.,2.,.1,key=f"ci{i}")
            p.cost[i,1]=st.number_input("Output marginal cost",0.,20.,2.,.1,key=f"co{i}")
            p.invest_cost[i]=st.number_input("Quality investment coefficient",.1,30.,8.,.1,key=f"k{i}")
            p.initial_quality[i]=st.number_input("Initial quality",0.,10.,0.,.1,key=f"q{i}")

try:
    e=solve_spe(p); df=result_table(e,labels)
    st.subheader("Numerical subgame-perfect equilibrium")
    cols=st.columns(n)
    for i in range(n):
        cols[i].metric(labels[i]+" net profit",f"{e['profit'][i]:.3f}")
        cols[i].caption(f"Input price {e['prices'][i,0]:.3f} | Output price {e['prices'][i,1]:.3f}")
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.caption(f"Investment iterations: {e['investment_iterations']} | Price iterations: {e['price_iterations']}")
    st.subheader("Input/output prices")
    fig,ax=plt.subplots(); x=np.arange(n); w=.35
    ax.bar(x-w/2,e["prices"][:,0],w,label="Input")
    ax.bar(x+w/2,e["prices"][:,1],w,label="Output")
    ax.set_xticks(x,labels); ax.set_ylabel("Model price units"); ax.legend(); ax.grid(axis="y",alpha=.25)
    st.pyplot(fig); plt.close(fig)
    st.subheader("Served demand and capacity")
    fig,ax=plt.subplots()
    ax.bar(x-w/2,e["served"][:,0],w,label="Input served")
    ax.bar(x+w/2,e["served"][:,1],w,label="Output served")
    ax.set_xticks(x,labels); ax.set_ylabel("Served workload units"); ax.legend(); ax.grid(axis="y",alpha=.25)
    st.pyplot(fig); plt.close(fig)
    st.download_button("Download equilibrium CSV",df.to_csv(index=False).encode(),"llm_v2_equilibrium.csv","text/csv")
    st.success("Numerical equilibrium found for this parameter configuration.")
except Exception as exc:
    st.error(f"Could not compute equilibrium: {exc}")
    st.info("Try reducing cross-price substitution, increasing investment costs, or relaxing usage caps. Iterated best responses do not converge for every parameter set.")

with st.expander("Model equations"):
    st.markdown(r"""
    For firm i and segment s (input/output):
    $u_{is}=\\theta_s(q_{i0}+r_i)-\\beta_s p_{is}$
    $D_{is}=M_s\\frac{e^{u_{is}}}{1+e^{u_{is}}+\\gamma_s\\sum_{j\\ne i}e^{u_{js}}}$
    $Q_{is}=\\min\\{D_{is},L_{is}\\}$
    $$\\pi_i=\\sum_s(p_{is}-c_{is})Q_{is}-\\frac{k_i}{2}r_i^2$$
    Firms choose investment first, then input/output prices simultaneously.
    """)
st.caption("The capacity cap applies to served standardized workload units separately in each token segment.")
