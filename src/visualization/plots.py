"""
Options pricing visualisation — 6 publication-quality figures.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d import Axes3D

C = {"call":"#185FA5","put":"#D85A30","mc":"#1D9E75",
     "binomial":"#BA7517","actual":"#2D2D2D","band":"#B5D4F4"}

def _style():
    plt.rcParams.update({
        "figure.facecolor":"white","axes.facecolor":"white",
        "axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":True,"grid.alpha":0.25,"grid.linestyle":"--",
        "font.family":"sans-serif","font.size":11,
    })

# ── 1. Payoff Diagrams ────────────────────────────────────────────────────────
def plot_payoff_diagrams(S, K, r, sigma, T, save_path=None):
    from ..models.black_scholes import BlackScholes
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Option Payoff & P&L Diagrams  |  S={S}  K={K}  σ={sigma:.0%}  T={T}yr",
                 fontsize=13, fontweight="normal", y=1.01)

    spots = np.linspace(S*0.5, S*1.5, 300)
    for ax, (opt_type, position, color, label) in zip(axes.flatten(), [
        ("call","long",  C["call"], "Long Call"),
        ("call","short", C["call"], "Short Call"),
        ("put", "long",  C["put"],  "Long Put"),
        ("put", "short", C["put"],  "Short Put"),
    ]):
        premium = BlackScholes(S, K, T, r, sigma).price(opt_type)
        if opt_type == "call":
            payoff = np.maximum(spots - K, 0)
        else:
            payoff = np.maximum(K - spots, 0)

        pnl = payoff - premium
        if position == "short":
            pnl = -pnl; payoff = -payoff

        ax.plot(spots, payoff, color=color, linewidth=1.5, linestyle="--",
                alpha=0.6, label="Payoff at expiry")
        ax.plot(spots, pnl, color=color, linewidth=2.5, label=f"P&L (premium={premium:.2f})")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(K, color="gray", linewidth=0.8, linestyle=":", alpha=0.7)
        ax.fill_between(spots, pnl, 0,
                        where=(pnl > 0), color=color, alpha=0.15, label="Profit zone")
        ax.fill_between(spots, pnl, 0,
                        where=(pnl < 0), color="red", alpha=0.10, label="Loss zone")
        ax.set_title(f"{label}  |  Premium=${premium:.2f}", fontsize=10)
        ax.set_xlabel("Stock Price at Expiry")
        ax.set_ylabel("P&L ($)")
        ax.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


# ── 2. Greeks Dashboard ───────────────────────────────────────────────────────
def plot_greeks(greeks_data, S, K, save_path=None):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"The Greeks — Sensitivity Analysis  |  S={S}  K={K}",
                 fontsize=13, fontweight="normal", y=1.01)

    spots        = greeks_data["spot_range"]
    days         = greeks_data["days"]

    # Delta
    ax = axes[0,0]
    ax.plot(spots, greeks_data["deltas_call"], color=C["call"], linewidth=2, label="Call Δ")
    ax.axvline(K, color="gray", linestyle=":", linewidth=1)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("Delta (Δ) — price sensitivity to S", fontsize=10)
    ax.set_xlabel("Stock Price"); ax.set_ylabel("Delta")
    ax.legend(fontsize=9)

    # Gamma
    ax2 = axes[0,1]
    ax2.plot(spots, greeks_data["gammas"], color=C["mc"], linewidth=2, label="Gamma Γ")
    ax2.axvline(K, color="gray", linestyle=":", linewidth=1)
    ax2.set_title("Gamma (Γ) — rate of change of delta\nPeaks ATM, highest near expiry", fontsize=10)
    ax2.set_xlabel("Stock Price"); ax2.set_ylabel("Gamma")
    ax2.legend(fontsize=9)

    # Vega
    ax3 = axes[1,0]
    ax3.plot(spots, greeks_data["vegas"], color=C["binomial"], linewidth=2, label="Vega ν (per 1%)")
    ax3.axvline(K, color="gray", linestyle=":", linewidth=1)
    ax3.set_title("Vega (ν) — sensitivity to volatility\nPer 1% change in σ", fontsize=10)
    ax3.set_xlabel("Stock Price"); ax3.set_ylabel("Vega ($)")
    ax3.legend(fontsize=9)

    # Theta term structure
    ax4 = axes[1,1]
    ax4.plot(days, greeks_data["theta_term"], color=C["put"], linewidth=2, label="Theta Θ (ATM call)")
    ax4.axhline(0, color="black", linewidth=0.8)
    ax4.fill_between(days, greeks_data["theta_term"], 0, alpha=0.15, color=C["put"])
    ax4.set_title("Theta (Θ) — daily time decay\nAccelerates approaching expiry", fontsize=10)
    ax4.set_xlabel("Days to Expiry"); ax4.set_ylabel("Theta ($/day)")
    ax4.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


# ── 3. Volatility Surface (3D) ────────────────────────────────────────────────
def plot_vol_surface(surf, save_path=None):
    _style()
    fig = plt.figure(figsize=(13, 5))
    fig.suptitle("Implied Volatility Surface  |  Smile + Skew Model",
                 fontsize=13, fontweight="normal")

    ax1 = fig.add_subplot(121, projection="3d")
    K_g = surf["K_grid"]
    T_g = surf["T_grid"]
    V_g = surf["vol_grid"] * 100

    surf3d = ax1.plot_surface(K_g, T_g, V_g, cmap="RdYlBu_r", alpha=0.85, linewidth=0)
    fig.colorbar(surf3d, ax=ax1, shrink=0.5, label="Vol (%)")
    ax1.set_xlabel("Strike K"); ax1.set_ylabel("Maturity T (yr)")
    ax1.set_zlabel("Impl. Vol (%)")
    ax1.set_title("3D Vol Surface", fontsize=10)

    # 2D smile slices
    ax2 = fig.add_subplot(122)
    colors = ["#003f7f","#185FA5","#4A90D9","#85B7EB","#B5D4F4"]
    for i, (T, color) in enumerate(zip(surf["maturities"], colors)):
        label = f"T={T*12:.0f}m"
        ax2.plot(surf["strikes_pct"]*100, surf["vol_grid"][i]*100,
                 color=color, linewidth=2, label=label)
    ax2.axvline(100, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax2.set_xlabel("Moneyness K/S (%)")
    ax2.set_ylabel("Implied Vol (%)")
    ax2.set_title("Vol Smile by Maturity\n(negative skew: OTM puts expensive)", fontsize=10)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


# ── 4. Binomial Convergence ───────────────────────────────────────────────────
def plot_convergence(conv_data, bs_price, mc_result, save_path=None):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Model Convergence — Binomial Tree vs Monte Carlo",
                 fontsize=13, fontweight="normal", y=1.01)

    # Binomial convergence
    ax = axes[0]
    ns     = [x[0] for x in conv_data]
    prices = [x[1] for x in conv_data]
    ax.semilogx(ns, prices, color=C["binomial"], linewidth=2,
                marker="o", markersize=5, label="Binomial price")
    ax.axhline(bs_price, color=C["call"], linewidth=2,
               linestyle="--", label=f"BS analytical = {bs_price:.4f}")
    ax.fill_between(ns,
                    [bs_price*0.995]*len(ns), [bs_price*1.005]*len(ns),
                    color=C["band"], alpha=0.4, label="±0.5% band")
    ax.set_xlabel("N (tree steps, log scale)")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Binomial tree converges to BS as N→∞", fontsize=10)
    ax.legend(fontsize=9)

    # MC confidence interval
    ax2 = axes[1]
    path_counts = [x[0] for x in mc_result]
    mc_prices   = [x[1] for x in mc_result]
    mc_stderrs  = [x[2] for x in mc_result]
    lo = [p - 1.96*s for p, s in zip(mc_prices, mc_stderrs)]
    hi = [p + 1.96*s for p, s in zip(mc_prices, mc_stderrs)]

    ax2.semilogx(path_counts, mc_prices, color=C["mc"], linewidth=2,
                 marker="o", markersize=5, label="MC price")
    ax2.fill_between(path_counts, lo, hi, color=C["mc"], alpha=0.25,
                     label="95% CI")
    ax2.axhline(bs_price, color=C["call"], linewidth=2,
                linestyle="--", label=f"BS = {bs_price:.4f}")
    ax2.set_xlabel("N paths (log scale)")
    ax2.set_ylabel("Option Price ($)")
    ax2.set_title("MC converges at O(1/√N)\nCI narrows with more paths", fontsize=10)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


# ── 5. Exotic Options Comparison ─────────────────────────────────────────────
def plot_exotic_comparison(S, K, r, sigma, T, vanilla, asian, barriers, save_path=None):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Exotic Options Comparison — Asian & Barrier",
                 fontsize=13, fontweight="normal", y=1.01)

    # Price comparison bar chart
    ax = axes[0]
    names  = ["Vanilla\nCall", "Asian\n(Arith.)", "Barrier\nDown&Out", "Barrier\nUp&Out"]
    prices = [vanilla["price"], asian["price"],
              barriers["down_out"]["price"], barriers["up_out"]["price"]]
    colors = [C["call"], C["mc"], C["binomial"], C["put"]]
    bars   = ax.bar(names, prices, color=colors, alpha=0.85, width=0.5)
    for bar, price in zip(bars, prices):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                f"${price:.2f}", ha="center", fontsize=10, fontweight="500")
    ax.set_ylabel("Option Price ($)")
    ax.set_title(f"Price comparison  |  S={S}, K={K}, σ={sigma:.0%}, T={T}yr", fontsize=10)

    # Explanation of discounts
    ax2 = axes[1]
    ax2.axis("off")
    text = (
        f"Why exotics are cheaper than vanilla:\n\n"
        f"Vanilla Call:            ${vanilla['price']:.2f}\n"
        f"Asian (arithmetic avg):  ${asian['price']:.2f}  "
        f"({(asian['price']/vanilla['price']-1):.1%})\n"
        f"  → Averaging S reduces variance → cheaper\n\n"
        f"Down-and-Out (K×0.85): ${barriers['down_out']['price']:.2f}  "
        f"({(barriers['down_out']['price']/vanilla['price']-1):.1%})\n"
        f"  → Knocked out if S falls >15% → cheaper\n"
        f"  → {barriers['down_out']['pct_alive']:.1%} paths survive\n\n"
        f"Up-and-Out (K×1.30):   ${barriers['up_out']['price']:.2f}  "
        f"({(barriers['up_out']['price']/vanilla['price']-1):.1%})\n"
        f"  → Knocked out if S rises >30% → loses upside\n"
        f"  → {barriers['up_out']['pct_alive']:.1%} paths survive\n\n"
        f"MC std errors:\n"
        f"  Vanilla:   ±${vanilla['std_error']:.4f}\n"
        f"  Asian:     ±${asian['std_error']:.4f}\n"
        f"  D&O:       ±${barriers['down_out']['std_error']:.4f}"
    )
    ax2.text(0.05, 0.95, text, transform=ax2.transAxes,
             fontsize=10, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="whitesmoke", alpha=0.6))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig


# ── 6. P&L Surface (3D) ──────────────────────────────────────────────────────
def plot_pnl_surface(S, K, r, sigma, save_path=None):
    from ..models.black_scholes import BlackScholes
    _style()
    fig = plt.figure(figsize=(13, 5))
    fig.suptitle("P&L Surface — Long Call  |  Price vs Spot & Time",
                 fontsize=13, fontweight="normal")

    T_range = np.linspace(0.01, 1.0, 40)
    S_range = np.linspace(S*0.6, S*1.4, 40)
    T_grid, S_grid = np.meshgrid(T_range, S_range)

    premium = BlackScholes(S, K, 1.0, r, sigma).call()
    prices  = np.vectorize(lambda s, t: BlackScholes(s, K, t, r, sigma).call())(S_grid, T_grid)
    pnl     = prices - premium

    ax1 = fig.add_subplot(121, projection="3d")
    surf = ax1.plot_surface(S_grid, T_grid, pnl, cmap="RdYlGn",
                            alpha=0.88, linewidth=0)
    fig.colorbar(surf, ax=ax1, shrink=0.5, label="P&L ($)")
    ax1.set_xlabel("Stock Price S"); ax1.set_ylabel("Time to Expiry T")
    ax1.set_zlabel("P&L ($)")
    ax1.set_title(f"3D P&L Surface\n(bought call at ${premium:.2f})", fontsize=10)

    ax2 = fig.add_subplot(122)
    T_slices = [1.0, 0.5, 0.25, 0.10, 0.01]
    colors2  = ["#003f7f","#185FA5","#4A90D9","#D85A30","#E24B4A"]
    for t, color in zip(T_slices, colors2):
        pnl_slice = [BlackScholes(s, K, t, r, sigma).call() - premium for s in S_range]
        ax2.plot(S_range, pnl_slice, color=color, linewidth=2,
                 label=f"T={t:.2f}yr")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.axvline(K, color="gray", linewidth=0.8, linestyle=":", alpha=0.7)
    ax2.fill_between(S_range, 0, -premium, color="red", alpha=0.08)
    ax2.set_xlabel("Stock Price S"); ax2.set_ylabel("P&L ($)")
    ax2.set_title("P&L slices at different T\n(time decay visible)", fontsize=10)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    return fig
