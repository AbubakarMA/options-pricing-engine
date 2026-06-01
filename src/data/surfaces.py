"""
Generate option pricing surfaces across strikes and maturities.
Used for visualisation — the vol surface, P&L surface, and Greeks surface.
"""
import numpy as np
import pandas as pd
from ..models.black_scholes import BlackScholes


def build_vol_surface(S: float, r: float, sigma_atm: float,
                      strikes_pct: np.ndarray = None,
                      maturities: np.ndarray = None) -> dict:
    """
    Build a volatility surface with a simple smile/skew model.
    Real vol surfaces have a skew (puts more expensive than calls)
    due to crash risk. We model this as:
        sigma(K, T) = sigma_atm * (1 + skew*(K/S - 1) + smile*(K/S - 1)^2)
    """
    if strikes_pct is None:
        strikes_pct = np.linspace(0.70, 1.30, 30)   # 70%–130% of spot
    if maturities is None:
        maturities = np.array([1/12, 2/12, 3/12, 6/12, 1.0])  # 1m to 1yr

    skew  = -0.15   # negative skew: lower strikes have higher vol
    smile =  0.10   # convexity: wings have higher vol

    strikes = S * strikes_pct
    K_grid, T_grid = np.meshgrid(strikes, maturities)
    moneyness = K_grid / S
    vol_grid  = sigma_atm * (1 + skew*(moneyness - 1) + smile*(moneyness - 1)**2)

    # Compute prices across the surface
    call_prices = np.zeros_like(vol_grid)
    put_prices  = np.zeros_like(vol_grid)
    for i, T in enumerate(maturities):
        for j, (K, sigma) in enumerate(zip(strikes, vol_grid[i])):
            bs = BlackScholes(S, K, T, r, sigma)
            call_prices[i, j] = bs.call()
            put_prices[i, j]  = bs.put()

    return {
        "strikes": strikes, "maturities": maturities,
        "K_grid": K_grid,   "T_grid": T_grid,
        "vol_grid": vol_grid,
        "call_prices": call_prices, "put_prices": put_prices,
        "strikes_pct": strikes_pct,
    }


def build_greeks_surface(S: float, r: float, sigma: float,
                         T: float = 0.25) -> dict:
    """Greeks across a range of stock prices and strikes."""
    spot_range   = np.linspace(S * 0.6, S * 1.4, 80)
    strike_range = np.linspace(S * 0.7, S * 1.3, 80)

    deltas_call = np.array([BlackScholes(s, S, T, r, sigma).delta("call")
                            for s in spot_range])
    gammas      = np.array([BlackScholes(s, S, T, r, sigma).gamma()
                            for s in spot_range])
    vegas       = np.array([BlackScholes(s, S, T, r, sigma).vega()
                            for s in spot_range])
    thetas_call = np.array([BlackScholes(s, S, T, r, sigma).theta("call")
                            for s in spot_range])

    # Theta term structure: theta vs days-to-expiry
    days       = np.linspace(1, 365, 100)
    theta_term = np.array([BlackScholes(S, S, d/365, r, sigma).theta("call")
                           for d in days])

    return {
        "spot_range": spot_range, "strike_range": strike_range,
        "deltas_call": deltas_call, "gammas": gammas,
        "vegas": vegas, "thetas_call": thetas_call,
        "days": days, "theta_term": theta_term,
    }
