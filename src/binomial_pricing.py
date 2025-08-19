import math

def payoff(S, K, kind = "call"):
    return max(0.0, S-K) if kind == "call" else max(0.0, K-S)

def binomial_option_pricing(S0, K, T, N, sigma, r, option_type = "call", compute_replication = False):
    #1) step size and tree parameters (CRR)
    dt = T / N
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    R = math.exp(r * dt)      #continuously compounded risk-free growth
    q = (R - d) / (u - d)     #risk-neutral probability of going up
    
    #quick safety check of no-arbitrage condition and probability
    if not (d < R < u):
        raise ValueError("No-arbitrage condition violated: need d < R < u")
    if not (0.0 < q < 1.0):
        raise ValueError("Risk-neutral probability must be in (0,1)")
    
    #2) build stock price tree S[i][j]
    S = [[0.0] * (1 + i) for i in range(N + 1)]
    S[0][0] = S0
    for i in range(N):
        for j in range(i + 1):
            S[i + 1][j] = S[i][j] * d   #down child
            S[i + 1][j + 1] = S[i][j] * u   #up child
            
    #3) terminal payoffs at maturity
    V = [[0.0] * (1 + i) for i in range(N + 1)]
    for j in range(N + 1):
        V[N][j] = payoff(S[N][j], K, option_type)
        
    
    #4) if requested, prepare Delta/B trees for replication portfolio
    if compute_replication:
        delta = [[None] * (i + 1) for i in range(N)]
        bond = [[None] * (i + 1) for i in range(N)]
    else:
        delta = bond = None
    
  
    #5) backward induction (discounted expected value)
    for i in range(N - 1, -1, -1):
        for j in range(i + 1):
            V[i][j] = (q * V[i + 1][j + 1] + (1 - q) * V[i + 1][j]) / R
            
            if compute_replication:
                dlt = (V[i + 1][j + 1] - V[i + 1][j]) / (S[i + 1][j + 1] - S[i + 1][j])
                B_now = (V[i + 1][j + 1] - dlt * S[i + 1][j + 1]) / R
                delta[i][j] = dlt
                bond[i][j] = B_now
            
    #6) price at the root    
    price =  V[0][0]  
    
    if not compute_replication:
        return price
    
    result = {
        "S":S, "V":V,
        "delta":delta, "bond":bond,
        "u":u, "d":d, "R":R, "q":q
    }
    return price, result
    
