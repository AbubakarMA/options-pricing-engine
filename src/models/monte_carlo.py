"""
Monte Carlo Option Pricing
===========================

Simulates thousands of risk-neutral GBM paths, computes the payoff
on each, and discounts the average:

    V = e^{-rT} · E^Q[Payoff(S_T)]

Under risk-neutral measure Q, the drift becomes r (not μ):
    S_T = S · exp( (r - σ²/2)T + σ·√T·Z ),  Z ~ N(0,1)

Advantages over closed-form:
  - Handles path-dependent payoffs (Asian, barrier, lookback)
  - Handles multiple underlyings (basket options)
  - Straightforward to extend

Key techniques implemented:
  - Antithetic variates   — halves variance at no extra computation
  - Control variates      — uses known BS price to reduce MC error
  - Confidence intervals  — always report uncertainty

Variance reduction is critical: naive MC converges at O(1/√N),
but antithetic + control variates can achieve ~10x speedup.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Literal

OptionType = Literal["call", "put"]


@dataclass
class MonteCarlo:
    """
    Monte Carlo engine for vanilla and exotic European options.

    Parameters
    ----------
    S       : current stock price
    K       : strike price
    T       : time to expiry (years)
    r       : risk-free rate
    sigma   : volatility
    n_paths : number of simulated paths
    n_steps : time steps per path (for path-dependent options)
    seed    : random seed
    q       : dividend yield
    """
    S:       float
    K:       float
    T:       float
    r:       float
    sigma:   float
    n_paths: int   = 100_000
    n_steps: int   = 252
    seed:    int   = 42
    q:       float = 0.0

    def _simulate_terminal(self, n: int = None) -> np.ndarray:
        """Simulate terminal stock prices (single-step, exact)."""
        n = n or self.n_paths
        np.random.seed(self.seed)
        Z   = np.random.standard_normal(n)
        S_T = self.S * np.exp((self.r - self.q - 0.5 * self.sigma**2) * self.T
                              + self.sigma * np.sqrt(self.T) * Z)
        return S_T

    def _simulate_paths(self) -> np.ndarray:
        """Simulate full price paths (for path-dependent options)."""
        np.random.seed(self.seed)
        dt  = self.T / self.n_steps
        Z   = np.random.standard_normal((self.n_paths, self.n_steps))
        log_returns = (self.r - self.q - 0.5 * self.sigma**2) * dt \
                    + self.sigma * np.sqrt(dt) * Z
        S = np.zeros((self.n_paths, self.n_steps + 1))
        S[:, 0] = self.S
        S[:, 1:] = self.S * np.exp(np.cumsum(log_returns, axis=1))
        return S

    # ── Vanilla pricing ───────────────────────────────────────────────────────

    def price(self, option_type: OptionType = "call",
              antithetic: bool = True) -> dict:
        """
        Price European vanilla option with antithetic variates.

        Returns
        -------
        dict with keys: price, std_error, ci_lower, ci_upper, n_paths
        """
        np.random.seed(self.seed)
        n = self.n_paths // 2 if antithetic else self.n_paths
        Z = np.random.standard_normal(n)

        def terminal(z):
            return self.S * np.exp(
                (self.r - self.q - 0.5*self.sigma**2)*self.T
                + self.sigma*np.sqrt(self.T)*z)

        S_T = terminal(Z)
        if antithetic:
            S_T_anti = terminal(-Z)
            S_T = np.concatenate([S_T, S_T_anti])

        if option_type == "call":
            payoffs = np.maximum(S_T - self.K, 0)
        else:
            payoffs = np.maximum(self.K - S_T, 0)

        discounted = np.exp(-self.r * self.T) * payoffs
        price    = discounted.mean()
        std_err  = discounted.std() / np.sqrt(len(discounted))
        z95      = 1.96

        return {
            "price":    price,
            "std_error": std_err,
            "ci_lower": price - z95 * std_err,
            "ci_upper": price + z95 * std_err,
            "n_paths":  len(discounted),
        }

    def price_with_control_variate(self, option_type: OptionType = "call") -> dict:
        """
        Control variate using the known BS price.
        Reduces variance by exploiting the correlation between
        MC estimate and BS analytical price.
        """
        from .black_scholes import BlackScholes

        bs_price = BlackScholes(self.S, self.K, self.T, self.r,
                                self.sigma, self.q).price(option_type)

        np.random.seed(self.seed)
        Z   = np.random.standard_normal(self.n_paths)
        S_T = self.S * np.exp(
            (self.r - self.q - 0.5*self.sigma**2)*self.T
            + self.sigma*np.sqrt(self.T)*Z)

        if option_type == "call":
            payoffs = np.maximum(S_T - self.K, 0)
        else:
            payoffs = np.maximum(self.K - S_T, 0)

        discounted = np.exp(-self.r * self.T) * payoffs

        # E[S_T] under Q = S*e^{(r-q)T}
        S_T_theoretical = self.S * np.exp((self.r - self.q) * self.T)
        beta = -np.cov(discounted, S_T)[0,1] / np.var(S_T)
        adjusted = discounted + beta * (S_T - S_T_theoretical)

        price   = adjusted.mean()
        std_err = adjusted.std() / np.sqrt(self.n_paths)
        return {
            "price":         price,
            "std_error":     std_err,
            "ci_lower":      price - 1.96 * std_err,
            "ci_upper":      price + 1.96 * std_err,
            "bs_reference":  bs_price,
            "variance_reduction": (discounted.std() / adjusted.std())**2,
        }

    # ── Exotic options ────────────────────────────────────────────────────────

    def asian_option(self, option_type: OptionType = "call",
                     averaging: str = "arithmetic") -> dict:
        """
        Asian option — payoff based on average price over life of option.
        Naturally cheaper than vanilla (averaging reduces variance).
        """
        S = self._simulate_paths()

        if averaging == "arithmetic":
            S_avg = S[:, 1:].mean(axis=1)
        else:   # geometric
            S_avg = np.exp(np.log(S[:, 1:]).mean(axis=1))

        if option_type == "call":
            payoffs = np.maximum(S_avg - self.K, 0)
        else:
            payoffs = np.maximum(self.K - S_avg, 0)

        discounted = np.exp(-self.r * self.T) * payoffs
        price   = discounted.mean()
        std_err = discounted.std() / np.sqrt(self.n_paths)
        return {"price": price, "std_error": std_err,
                "ci_lower": price - 1.96*std_err,
                "ci_upper": price + 1.96*std_err}

    def barrier_option(self, barrier: float,
                       barrier_type: Literal["up-and-out","down-and-out",
                                             "up-and-in","down-and-in"] = "down-and-out",
                       option_type: OptionType = "call") -> dict:
        """
        Barrier option — knocked out or in if price crosses barrier.
        """
        S = self._simulate_paths()
        S_max = S[:, 1:].max(axis=1)
        S_min = S[:, 1:].min(axis=1)
        S_T   = S[:, -1]

        if barrier_type == "down-and-out":
            alive = S_min > barrier
        elif barrier_type == "up-and-out":
            alive = S_max < barrier
        elif barrier_type == "down-and-in":
            alive = S_min <= barrier
        else:   # up-and-in
            alive = S_max >= barrier

        if option_type == "call":
            payoffs = np.where(alive, np.maximum(S_T - self.K, 0), 0)
        else:
            payoffs = np.where(alive, np.maximum(self.K - S_T, 0), 0)

        discounted = np.exp(-self.r * self.T) * payoffs
        price   = discounted.mean()
        std_err = discounted.std() / np.sqrt(self.n_paths)
        return {"price": price, "std_error": std_err,
                "barrier": barrier, "barrier_type": barrier_type,
                "pct_alive": alive.mean()}

    def convergence(self, path_counts: list = None,
                    option_type: OptionType = "call") -> list:
        """Show MC price convergence as n_paths increases."""
        if path_counts is None:
            path_counts = [100, 500, 1000, 5000, 10000, 50000, 100000]
        results = []
        for n in path_counts:
            mc = MonteCarlo(self.S, self.K, self.T, self.r,
                            self.sigma, n, self.n_steps, self.seed, self.q)
            r = mc.price(option_type)
            results.append((n, r["price"], r["std_error"]))
        return results
