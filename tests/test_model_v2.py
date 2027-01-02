import numpy as np
from model_v2 import default_parameters, solve_price_equilibrium, solve_spe

def test_two_firm_price_equilibrium():
    p=default_parameters(2)
    prices,served,raw,it=solve_price_equilibrium(np.zeros(2),p)
    assert prices.shape==(2,2) and served.shape==(2,2)
    assert np.all(prices>=0)

def test_hard_usage_caps():
    p=default_parameters(2,3.0,2.0)
    prices,served,raw,it=solve_price_equilibrium(np.zeros(2),p)
    assert np.all(served[:,0]<=3.0+1e-8)
    assert np.all(served[:,1]<=2.0+1e-8)

def test_three_firm_price_equilibrium():
    p=default_parameters(3)
    prices,served,raw,it=solve_price_equilibrium(np.zeros(3),p)
    assert prices.shape==(3,2) and np.all(np.isfinite(prices))

def test_two_firm_sequential_game():
    e=solve_spe(default_parameters(2))
    assert e["prices"].shape==(2,2)
    assert np.all(e["investment"]>=0)

def test_three_firm_sequential_game():
    e=solve_spe(default_parameters(3))
    assert e["prices"].shape==(3,2)
    assert e["served"].shape==(3,2)
