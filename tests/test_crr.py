import math
import random
import pytest

from src.binomial_pricing import binomial_option_pricing

# Helper functions: tiny Black-Scholes closed form for convergence tests
def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2)))

def bs_price(S0, K, T, r, sigma, kind = "call"):
    if T <= 0 or sigma <= 0:
        intrinsic = max(0.0, S0 - K) if kind == "call" else max(0.0, K - S0)
        return instrinsic
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "call":
        return S0 * _phi(d1) - K * math.exp(-r * T) * _phi(d2)
    else:
        return K * math.exp(-r * T) * _phi(-d2) - S0 * _phi(-d1)
    
#1) Test to check that put-call parity holds for European options
@pytest.mark.parametrize("N", [10, 50, 200])
def test_pu_call_parity(N):
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    c = binomial_option_pricing(S0, K, T, N, sigma, r, "call", compute_replication = False)
    p = binomial_option_pricing(S0, K, T, N, sigma, r, "put", compute_replication = False)
    #Put-call parity states that: C - P = S0 - K*e^{-rT}
    lhs = c - p
    rhs = S0 - K * math.exp(-r * T)
    assert abs(lhs - rhs) < 1e-2 #tolerance level of 1%
    
#2) Test to check monotonicity: call price increases with S0
def test_call_monotone_in_S0():
    K, T, r, sigma, N = 100.0, 1.0, 0.05, 0.2, 150
    c1 = binomial_option_pricing(90.0, K, T, N, sigma, r, "call", compute_replication = False)
    c2 = binomial_option_pricing(110.0, K, T, N, sigma, r, "call", compute_replication = False)
    assert c2 > c1
    
#3) Test to check convergence of the CRR binomial pricing algorithm to Black-Scholes as N increases
def test_converges_to_black_scholes():
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.25
    target = bs_price(S0, K, T, r, sigma, "call")
    prev_err = float("inf")
    #As N doubles, error should generally decrease
    for N in [25, 50, 100, 200, 400]:
        crr = binomial_option_pricing(S0, K, T, N, sigma, r, "call", compute_replication = False)
        err = abs(crr - target)
        assert err < 0.8   #Loose absolute bound to catch major mistakes
        assert err <= prev_err + 1e-12 #non-increasing trend (allow tiny jitter)
        prev_err = err
                
#4) Replication: check delta and B satisfy one-step equations at a few nodes
def test_replication_equations_hold():
    S0, K, T, r, sigma, N = 100.0, 100.0, 1.0, 0.05, 0.2, 6
    price, res = binomial_option_pricing(S0, K, T, N, sigma, r, "call", compute_replication = True)
    S, V, delta, bond, R = res["S"], res["V"], res["delta"], res["bond"], res["R"]
    
    #Sample a few nodes across time to verify:
    samples = [(0,0), (1,0), (1,1), (3,1), (4,3)]
    for (i,j) in samples:
        V_up, V_dn = V[i + 1][j + 1], V[i + 1][j]
        S_up, S_dn = S[i + 1][j + 1], S[i + 1][j]
        dlt = delta[i][j]
        B = bond[i][j]
        
        #Check the replication equations for next steps:
        #delta*S_up + R*B = V_up and delta*S_dn + R*B = V_dn
        lhs_up = dlt * S_up + R * B
        lhs_dn = dlt * S_dn + R * B
        assert abs(lhs_up - V_up) < 1e-8
        assert abs(lhs_dn - V_dn) < 1e-8
                
#5) Test to check for invalid parameters
def test_no_arbitrage_violation_raises():
    #Choose small stock volatility and big bid risk-free return
    S0, K, T, r, sigma, N = 100.0, 100.0, 1.0, 0.50, 1e-6, 10
    with pytest.raises(ValueError):
        binomial_option_pricing(S0, K, T, N, sigma, r, "call", compute_replication = False)
        
#6) Test to check for invalid probability measures
def test_q_bounds_violation_raises():
    #Choose negative r, so that R <= d
    S0, K, T, r, sigma, N = 100.0, 100.0, 1.0, -5.0, 0.2, 5
    with pytest.raises(ValueError):
        binomial_option_pricing(S0, K, T, N, sigma, r, "call", compute_replication = False)
        
#7) Test to check shapes and return types are as expected
def test_return_types_and_shapes():
    S0, K, T, r, sigma, N = 100.0, 100.0, 1.0, 0.05, 0.2, 4
    
    #Price only
    price = binomial_option_pricing(S0, K, T, N, sigma, r, "call", compute_replication = False)
    assert isinstance(price, float)
    
    #Price and trees
    price2, res = binomial_option_pricing(S0, K, T, N, sigma, r, "call", compute_replication = True)
    assert isinstance(price, float)
    #Triangular tree sizes
    assert len(res["S"]) == N + 1 and all(len(res["S"][i]) == i + 1 for i in range(N + 1))
    assert len(res["V"]) == N + 1 and all(len(res["V"][i]) == i + 1 for i in range(N + 1))
    assert len(res["delta"]) == N and all(len(res["delta"][i]) == i + 1 for i in range(N))
    assert len(res["bond"]) == N and all(len(res["bond"][i]) == i + 1 for i in range(N))
    #Scalars present
    for k in ["u", "d", "R", "q"]:
        assert k in res
    
    