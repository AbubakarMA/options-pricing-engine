"""
Black-Scholes Option Pricing Model
====================================

Closed-form solution (Black & Scholes, 1973) for European options on a
non-dividend-paying stock.

Assumptions:
  - Stock follows GBM:  dS = μS dt + σS dW
  - Constant volatility σ and risk-free rate r
  - No dividends, no transaction costs
  - Continuous trading possible

Under risk-neutral measure Q, the option price is the discounted
expected payoff:

    C = e^{-rT} E^Q[max(S_T - K, 0)]
    P = e^{-rT} E^Q[max(K - S_T, 0)]

Solved analytically via Itô's lemma + no-arbitrage:

    C = S·N(d1) - K·e^{-rT}·N(d2)
    P = K·e^{-rT}·N(-d2) - S·N(-d1)

where:
    d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T)
    d2 = d1 - σ√T

THE GREEKS measure sensitivity of option price to model parameters.
"""

import numpy as np
from scipy.stats import norm
from dataclasses import dataclass
from typing import Literal


OptionType = Literal["call", "put"]


@dataclass
class BlackScholes:
    """
    Black-Scholes pricer for European vanilla options.

    Parameters
    ----------
    S : float  — current stock price
    K : float  — strike price
    T : float  — time to expiry (years)
    r : float  — risk-free rate (annualised, continuously compounded)
    sigma : float — implied volatility (annualised)
    q : float  — continuous dividend yield (default 0)
    """
    S:     float
    K:     float
    T:     float
    r:     float
    sigma: float
    q:     float = 0.0

    def _d1_d2(self):
        d1 = (np.log(self.S / self.K) + (self.r - self.q + 0.5 * self.sigma**2) * self.T) \
             / (self.sigma * np.sqrt(self.T))
        d2 = d1 - self.sigma * np.sqrt(self.T)
        return d1, d2

    # ── Prices ────────────────────────────────────────────────────────────────

    def price(self, option_type: OptionType = "call") -> float:
        """Analytical Black-Scholes price."""
        if self.T <= 0:
            if option_type == "call":
                return max(self.S - self.K, 0.0)
            return max(self.K - self.S, 0.0)

        d1, d2 = self._d1_d2()
        df = np.exp(-self.r * self.T)   # discount factor
        fwd = self.S * np.exp(-self.q * self.T)  # forward price

        if option_type == "call":
            return fwd * norm.cdf(d1) - self.K * df * norm.cdf(d2)
        else:
            return self.K * df * norm.cdf(-d2) - fwd * norm.cdf(-d1)

    def call(self) -> float: return self.price("call")
    def put(self)  -> float: return self.price("put")

    # ── Put-Call Parity ───────────────────────────────────────────────────────

    def put_call_parity_check(self) -> dict:
        """
        Verify: C - P = S·e^{-qT} - K·e^{-rT}
        Should hold exactly (no-arbitrage condition).
        """
        C   = self.call()
        P   = self.put()
        lhs = C - P
        rhs = self.S * np.exp(-self.q * self.T) - self.K * np.exp(-self.r * self.T)
        return {"call": C, "put": P, "LHS (C-P)": lhs,
                "RHS (S-Ke^-rT)": rhs, "error": abs(lhs - rhs)}

    # ── THE GREEKS ────────────────────────────────────────────────────────────

    def delta(self, option_type: OptionType = "call") -> float:
        """
        Delta = dV/dS — price sensitivity to underlying.
        Call delta ∈ (0,1); Put delta ∈ (-1,0).
        Interpretation: delta=0.6 means $0.60 price move per $1 stock move.
        Also ≈ probability option expires in-the-money (risk-neutral).
        """
        d1, _ = self._d1_d2()
        fwd_factor = np.exp(-self.q * self.T)
        if option_type == "call":
            return fwd_factor * norm.cdf(d1)
        return fwd_factor * (norm.cdf(d1) - 1)

    def gamma(self) -> float:
        """
        Gamma = d²V/dS² — rate of change of delta.
        Same for calls and puts (put-call parity).
        Highest ATM, near expiry. Expensive to hedge.
        """
        d1, _ = self._d1_d2()
        return (np.exp(-self.q * self.T) * norm.pdf(d1)) \
               / (self.S * self.sigma * np.sqrt(self.T))

    def vega(self) -> float:
        """
        Vega = dV/dσ — sensitivity to volatility.
        Reported per 1% change in vol (÷100).
        Same for calls and puts.
        """
        d1, _ = self._d1_d2()
        return self.S * np.exp(-self.q * self.T) * norm.pdf(d1) * np.sqrt(self.T) / 100

    def theta(self, option_type: OptionType = "call") -> float:
        """
        Theta = dV/dT — time decay (per calendar day).
        Almost always negative (option loses value as time passes).
        """
        d1, d2 = self._d1_d2()
        fwd = self.S * np.exp(-self.q * self.T)
        term1 = -(fwd * norm.pdf(d1) * self.sigma) / (2 * np.sqrt(self.T))
        if option_type == "call":
            term2 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
            term3 =  self.q * fwd * norm.cdf(d1)
        else:
            term2 =  self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-d2)
            term3 = -self.q * fwd * norm.cdf(-d1)
        return (term1 + term2 + term3) / 365   # per calendar day

    def rho(self, option_type: OptionType = "call") -> float:
        """
        Rho = dV/dr — sensitivity to risk-free rate.
        Reported per 1% change in rate (÷100).
        """
        _, d2 = self._d1_d2()
        df = np.exp(-self.r * self.T)
        if option_type == "call":
            return  self.K * self.T * df * norm.cdf(d2)  / 100
        return -self.K * self.T * df * norm.cdf(-d2) / 100

    def all_greeks(self, option_type: OptionType = "call") -> dict:
        return {
            "price": self.price(option_type),
            "delta": self.delta(option_type),
            "gamma": self.gamma(),
            "vega":  self.vega(),
            "theta": self.theta(option_type),
            "rho":   self.rho(option_type),
        }

    # ── Implied Volatility ────────────────────────────────────────────────────

    def implied_vol(self, market_price: float,
                    option_type: OptionType = "call",
                    tol: float = 1e-6, max_iter: int = 200) -> float:
        """
        Newton-Raphson inversion to find σ such that BS(σ) = market_price.
        Returns NaN if no solution found (deep ITM/OTM or bad inputs).
        """
        sigma = 0.20   # initial guess
        for _ in range(max_iter):
            bs = BlackScholes(self.S, self.K, self.T, self.r, sigma, self.q)
            price = bs.price(option_type)
            vega  = bs.vega() * 100   # undo the /100 scaling
            if abs(vega) < 1e-10:
                return float("nan")
            sigma -= (price - market_price) / vega
            if sigma <= 0:
                return float("nan")
            if abs(price - market_price) < tol:
                return sigma
        return float("nan")
