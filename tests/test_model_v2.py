import numpy as np
from model_v2 import default_parameters, raw_demands, solve_price_equilibrium, solve_spe

def test_common_logit_market_conservation():
    p = default_parameters(3)
    prices = np.full((3, 2), 5.0)
    r = np.zeros(3)
    for s in range(2):
        d = raw_demands(prices, r, p, s)
        assert np.all(d >= 0)
        assert d.sum() <= p.market_size[s] + 1e-9

def test_gamma_scales_provider_category_vs_outside_option():
    p1 = default_parameters(2)
    p2 = default_parameters(2)
    p2.gamma[:] = 2.0
    prices = np.full((2, 2), 5.0)
    d1 = raw_demands(prices, np.zeros(2), p1, 0)
    d2 = raw_demands(prices, np.zeros(2), p2, 0)
    assert d2.sum() > d1.sum()

def test_capacity_is_hard_provider_throughput_limit():
    p = default_parameters(3, 4.0, 3.0)
    prices, served, raw, _ = solve_price_equilibrium(np.zeros(3), p)
    assert np.all(served <= p.capacity + 1e-8)
    assert np.all(raw >= served - 1e-8)

def test_two_and_three_firm_price_equilibria():
    for n in (2, 3):
        p = default_parameters(n)
        prices, served, raw, _ = solve_price_equilibrium(np.zeros(n), p)
        assert prices.shape == (n, 2)
        assert np.all(np.isfinite(prices))
        assert np.all(served <= raw + 1e-8)

def test_sequential_game_candidate():
    result = solve_spe(default_parameters(2))
    assert result["prices"].shape == (2, 2)
    assert np.all(result["investment"] >= 0)
