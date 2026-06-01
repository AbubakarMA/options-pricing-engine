# Options Pricing Engine

> **Module 04** of the [Quantitative Finance Learning Track](https://github.com/AbubakarMA)
> Part of a 12-project GitHub portfolio in quantitative finance, data science, and AgriTech.

Three option pricing methods — Black-Scholes (analytical), Binomial Tree (discrete), and Monte Carlo (simulation) — with the full Greeks suite, implied volatility solver, exotic options, and 3D visualisations.

---

## Models

| Model | Type | Options handled |
|---|---|---|
| Black-Scholes | Analytical | European vanilla |
| Binomial Tree (CRR) | Discrete backward induction | European + American |
| Monte Carlo | Simulation | Vanilla + Asian + Barrier |

---

## Key results (S=100, K=100, T=0.25yr, r=5%, σ=20%)

```
Black-Scholes call = $4.6150  put = $3.3728
Binomial (N=200)   = $4.6100  (BS error < $0.01)
Monte Carlo        = $4.6156  ±$0.0209  (95% CI: [4.5747, 4.6566])
Put-Call Parity error: 7.1e-15  (machine precision)
Implied vol round-trip: 0.2000 (exact recovery)
Control variate: 5x variance reduction over naive MC
Early exercise premium (American put): $0.1095
```

**Exotic option discounts vs vanilla ($4.62):**
- Asian (arithmetic avg): $2.60  (−44% — averaging kills variance)
- Down-and-out barrier (K×0.85): $4.59  (−1% — rarely triggered)
- Up-and-out barrier (K×1.30): $4.31  (−7% — caps the upside)

---

## Project structure

```
options-pricing-engine/
├── src/
│   ├── models/
│   │   ├── black_scholes.py   # BS formula, all Greeks, implied vol (Newton-Raphson)
│   │   ├── binomial_tree.py   # CRR tree, American options, early exercise premium
│   │   └── monte_carlo.py     # Vanilla, Asian, Barrier; antithetic + control variates
│   ├── data/
│   │   └── surfaces.py        # Vol surface (smile/skew) and Greeks surface builders
│   └── visualization/
│       └── plots.py           # 6 publication-quality figures incl. 3D surfaces
├── tests/
│   └── test_pricing.py        # 30 unit tests
├── data/outputs/              # Generated plots
├── main.py
├── requirements.txt
└── setup.py
```

---

## Quickstart

```bash
git clone https://github.com/AbubakarMA/options-pricing-engine
cd options-pricing-engine
pip install -r requirements.txt

python main.py
python main.py --S 150 --K 140 --T 0.5 --r 0.05 --sigma 0.25

pytest tests/ -v    # 30 tests
```

---

## Usage in Python

```python
from src.models import BlackScholes, BinomialTree, MonteCarlo

# Black-Scholes + Greeks
bs = BlackScholes(S=100, K=100, T=0.25, r=0.05, sigma=0.20)
print(bs.all_greeks("call"))
# {'price': 4.615, 'delta': 0.569, 'gamma': 0.039, 'vega': 0.196, ...}

# American put (Binomial tree only)
am_put = BinomialTree(100, 100, 0.25, 0.05, 0.20, N=200,
                      option_type="put", exercise="american").price()

# Asian option (MC)
mc = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=100_000)
asian = mc.asian_option("call")
print(f"Asian call: ${asian['price']:.4f} ± {asian['std_error']:.4f}")

# Implied volatility
iv = bs.implied_vol(market_price=5.00, option_type="call")
```

---

## Mathematical notes

### Why the Binomial tree converges to BS

As N→∞ and Δt→0:
```
u = e^{σ√Δt} → 1 + σ√Δt   (Taylor expansion)
p → 0.5 + (r/2σ)√Δt        (risk-neutral prob → ½)
```
The discrete random walk converges to Brownian motion (Donsker's theorem),
so the binomial price → BS price. Convergence is O(1/N).

### Variance reduction in Monte Carlo

Naive MC has standard error O(1/√N) — doubling precision requires 4× more paths.
Two techniques implemented:

**Antithetic variates:** for each Z ~ N(0,1), also simulate -Z.
Since Cov(f(Z), f(-Z)) < 0, the average has lower variance. Free speedup.

**Control variates:** use a known quantity (here: E[S_T] = S·e^{rT}) to
correct the estimate. Achieved **5x variance reduction** in this run.

### American vs European options

For a non-dividend-paying stock:
- American **call** = European call (never optimal to exercise early)
- American **put** > European put (early exercise has value when deep ITM)

The early exercise premium here = $0.11, meaning the American put is worth
$0.11 more than the European equivalent.

---

## Tests

```
30 passed in 7.46s

TestBlackScholes (15) — positive prices, lower bounds, put-call parity,
  deep ITM/OTM limits, vol sensitivity, Greeks signs, IV round-trip, expiry payoffs
TestBinomialTree (5)  — BS convergence, American≥European, call parity, convergence list, EEP≥0
TestMonteCarlo (10)   — BS closeness, CI contains BS, CI ordering, antithetic, Asian cheaper,
  barrier positive, barrier cheaper, control variate keys, var reduction >1, convergence list
```

---

## Related modules

- **Module 03**: [Financial Forecaster](../financial-forecaster) — GARCH volatility as σ input
- **Module 02**: [Portfolio Optimiser](../portfolio-optimiser) — options as hedging instruments for portfolio VaR
- **Module 01**: [Stochastic Processes](../stochastic-processes-sim) — GBM is the foundation of BS

---

## Author

**Abubakar Mamudu Alutiba**
MSc Financial Engineering, WorldQuant University
Data Analyst, Broad Spectrum Limited, Ghana
[github.com/AbubakarMA](https://github.com/AbubakarMA) · [linkedin.com/in/abubakarma](https://linkedin.com/in/abubakarma)
