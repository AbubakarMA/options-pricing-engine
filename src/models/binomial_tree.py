"""
Binomial Tree Option Pricing (Cox-Ross-Rubinstein, 1979)
=========================================================

Discretises time into N steps. At each step, the stock price either:
    - Goes up:   S·u  with risk-neutral probability p
    - Goes down: S·d  with risk-neutral probability 1-p

CRR parameters (match GBM in the limit N→∞):
    u = e^{σ√Δt}
    d = 1/u = e^{-σ√Δt}
    p = (e^{(r-q)Δt} - d) / (u - d)   (risk-neutral prob)

Key advantage over Black-Scholes:
  - Handles AMERICAN options (early exercise)
  - Naturally accommodates discrete dividends
  - Intuitive — can visualise the full price tree

As N → ∞, binomial price → Black-Scholes price.
"""

import numpy as np
from dataclasses import dataclass
from typing import Literal

OptionType  = Literal["call", "put"]
ExerciseType = Literal["european", "american"]


@dataclass
class BinomialTree:
    """
    CRR Binomial Tree pricer.

    Parameters
    ----------
    S            : current stock price
    K            : strike price
    T            : time to expiry (years)
    r            : risk-free rate
    sigma        : volatility
    N            : number of time steps (more = more accurate)
    option_type  : "call" | "put"
    exercise     : "european" | "american"
    q            : dividend yield
    """
    S:            float
    K:            float
    T:            float
    r:            float
    sigma:        float
    N:            int   = 200
    option_type:  OptionType   = "call"
    exercise:     ExerciseType = "european"
    q:            float = 0.0

    def price(self) -> float:
        """
        Price option using backward induction on the binomial tree.

        1. Build terminal stock price nodes
        2. Compute payoffs at expiry
        3. Discount backwards — at each node, take max(hold, exercise) for American
        """
        dt  = self.T / self.N
        u   = np.exp(self.sigma * np.sqrt(dt))
        d   = 1.0 / u
        p   = (np.exp((self.r - self.q) * dt) - d) / (u - d)   # risk-neutral prob
        df  = np.exp(-self.r * dt)   # one-step discount factor

        # Terminal stock prices (vectorised — all 2^N nodes at once)
        j        = np.arange(self.N + 1)
        S_T      = self.S * (u ** (self.N - j)) * (d ** j)

        # Terminal payoffs
        if self.option_type == "call":
            V = np.maximum(S_T - self.K, 0.0)
        else:
            V = np.maximum(self.K - S_T, 0.0)

        # Backward induction
        for i in range(self.N - 1, -1, -1):
            V   = df * (p * V[:-1] + (1 - p) * V[1:])   # hold value
            if self.exercise == "american":
                j_i = np.arange(i + 1)
                S_i = self.S * (u ** (i - j_i)) * (d ** j_i)
                if self.option_type == "call":
                    V = np.maximum(V, S_i - self.K)
                else:
                    V = np.maximum(V, self.K - S_i)

        return float(V[0])

    def early_exercise_premium(self) -> float:
        """
        Early exercise premium = American price - European price.
        Always ≥ 0. Significant for deep ITM puts.
        """
        american = BinomialTree(self.S, self.K, self.T, self.r,
                                self.sigma, self.N, self.option_type, "american", self.q)
        european = BinomialTree(self.S, self.K, self.T, self.r,
                                self.sigma, self.N, self.option_type, "european", self.q)
        return american.price() - european.price()

    def convergence(self, n_values: list = None) -> list:
        """
        Show how binomial price converges to BS as N increases.
        Returns list of (N, price) tuples.
        """
        if n_values is None:
            n_values = [5, 10, 25, 50, 100, 200, 500]
        results = []
        for n in n_values:
            bt = BinomialTree(self.S, self.K, self.T, self.r,
                              self.sigma, n, self.option_type, self.exercise, self.q)
            results.append((n, bt.price()))
        return results
