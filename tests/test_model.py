import pytest
from model import Parameters, solve_equilibrium, no_investment_outcome, standardized_basket_price

def test_baseline_equilibrium_matches_analytic_result():
    e = solve_equilibrium(Parameters())
    assert e["P_A"] == pytest.approx(178/29, rel=1e-6)
    assert e["P_B"] == pytest.approx(178/29, rel=1e-6)
    assert e["r_A"] == pytest.approx(64/29, rel=1e-6)
    assert e["r_B"] == pytest.approx(64/29, rel=1e-6)
    assert e["D_A"] == pytest.approx(240/29, rel=1e-6)
    assert e["profit_A"] == pytest.approx(24.5041617, rel=1e-5)

def test_no_investment_price_equilibrium():
    e = no_investment_outcome(Parameters())
    assert e["P_A"] == pytest.approx(14/3)
    assert e["D_A"] == pytest.approx(16/3)

def test_asymmetric_costs_are_supported():
    p = Parameters(cA=1.5, cB=2.5, kA=4.0, kB=5.0)
    e = solve_equilibrium(p)
    assert e["P_A"] != pytest.approx(e["P_B"])
    assert e["r_A"] != pytest.approx(e["r_B"])

def test_standardized_basket():
    assert standardized_basket_price(2, 10, 0.25) == pytest.approx(4.5)

def test_invalid_price_substitution_parameter():
    with pytest.raises(ValueError):
        solve_equilibrium(Parameters(beta=1.0, gamma=2.0))
