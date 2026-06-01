"""
main.py — Full options pricing pipeline.
Usage: python main.py [--S 100] [--K 100] [--T 0.25] [--r 0.05] [--sigma 0.20]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from src.models      import BlackScholes, BinomialTree, MonteCarlo
from src.data        import build_vol_surface, build_greeks_surface
from src.visualization import (plot_payoff_diagrams, plot_greeks, plot_vol_surface,
                                plot_convergence, plot_exotic_comparison, plot_pnl_surface)

OUT = "data/outputs"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--S",     type=float, default=100.0)
    parser.add_argument("--K",     type=float, default=100.0)
    parser.add_argument("--T",     type=float, default=0.25)
    parser.add_argument("--r",     type=float, default=0.05)
    parser.add_argument("--sigma", type=float, default=0.20)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    S, K, T, r, sigma = args.S, args.K, args.T, args.r, args.sigma

    # ── 1. Black-Scholes ──────────────────────────────────────────────────────
    print(f"\n── Black-Scholes  S={S} K={K} T={T}yr r={r:.0%} σ={sigma:.0%} ────────")
    bs = BlackScholes(S, K, T, r, sigma)
    for opt in ["call", "put"]:
        g = bs.all_greeks(opt)
        print(f"\n  {opt.upper()}:")
        for name, val in g.items():
            print(f"    {name:6s} = {val:10.6f}")

    pcp = bs.put_call_parity_check()
    print(f"\n  Put-Call Parity error: {pcp['error']:.2e}  (should be ~0)")

    # Implied vol round-trip
    call_price = bs.call()
    iv = bs.implied_vol(call_price, "call")
    print(f"\n  Implied vol (from BS call price): {iv:.4f}  (input σ={sigma:.4f})")

    # ── 2. Binomial Tree ──────────────────────────────────────────────────────
    print(f"\n── Binomial Tree ────────────────────────────────────────────────────")
    for N in [10, 50, 200]:
        bt_eu = BinomialTree(S, K, T, r, sigma, N=N, option_type="call", exercise="european")
        bt_am = BinomialTree(S, K, T, r, sigma, N=N, option_type="put",  exercise="american")
        print(f"  N={N:3d} | European call={bt_eu.price():.4f}  American put={bt_am.price():.4f}")

    eep = BinomialTree(S, K, T, r, sigma, N=200, option_type="put", exercise="american").early_exercise_premium()
    print(f"  Early exercise premium (American put): {eep:.4f}")

    # ── 3. Monte Carlo ────────────────────────────────────────────────────────
    print(f"\n── Monte Carlo  (100,000 paths) ─────────────────────────────────────")
    mc = MonteCarlo(S, K, T, r, sigma, n_paths=100_000, seed=42)
    for opt in ["call", "put"]:
        res = mc.price(opt, antithetic=True)
        bs_p = bs.price(opt)
        print(f"  {opt.upper()}: MC={res['price']:.4f}  BS={bs_p:.4f}  "
              f"SE=±{res['std_error']:.4f}  "
              f"95% CI=[{res['ci_lower']:.4f}, {res['ci_upper']:.4f}]")

    cv = mc.price_with_control_variate("call")
    print(f"\n  Control variate: variance reduction = {cv['variance_reduction']:.1f}x")

    # Exotics
    vanilla  = mc.price("call", antithetic=True)
    asian    = mc.asian_option("call")
    do_bar   = mc.barrier_option(K*0.85, "down-and-out", "call")
    uo_bar   = mc.barrier_option(K*1.30, "up-and-out",  "call")
    barriers = {"down_out": do_bar, "up_out": uo_bar}
    print(f"\n  Exotic prices: vanilla={vanilla['price']:.4f}  "
          f"asian={asian['price']:.4f}  "
          f"down-out={do_bar['price']:.4f}  up-out={uo_bar['price']:.4f}")

    # ── 4. Plots ──────────────────────────────────────────────────────────────
    print(f"\n── Generating plots ─────────────────────────────────────────────────")
    plot_payoff_diagrams(S, K, r, sigma, T, save_path=f"{OUT}/payoff_diagrams.png")

    gd = build_greeks_surface(S, r, sigma, T)
    plot_greeks(gd, S, K, save_path=f"{OUT}/greeks_dashboard.png")

    surf = build_vol_surface(S, r, sigma)
    plot_vol_surface(surf, save_path=f"{OUT}/vol_surface.png")

    bs_price  = bs.call()
    conv_bin  = BinomialTree(S, K, T, r, sigma).convergence()
    conv_mc   = mc.convergence(option_type="call")
    plot_convergence(conv_bin, bs_price, conv_mc, save_path=f"{OUT}/convergence.png")

    plot_exotic_comparison(S, K, r, sigma, T, vanilla, asian, barriers,
                           save_path=f"{OUT}/exotic_comparison.png")
    plot_pnl_surface(S, K, r, sigma, save_path=f"{OUT}/pnl_surface.png")

    print(f"\nAll outputs saved to ./{OUT}/\nDone.")

if __name__ == "__main__":
    main()
