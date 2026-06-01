"""
Tests for all option pricing models.
Run: pytest tests/ -v
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.models import BlackScholes, BinomialTree, MonteCarlo


# ── Black-Scholes ─────────────────────────────────────────────────────────────
class TestBlackScholes:

    def test_call_positive(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20)
        assert bs.call() > 0

    def test_put_positive(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20)
        assert bs.put() > 0

    def test_call_intrinsic_lower_bound(self):
        """Call >= max(S - K*e^{-rT}, 0)"""
        bs  = BlackScholes(110, 100, 0.25, 0.05, 0.20)
        lb  = max(110 - 100*np.exp(-0.05*0.25), 0)
        assert bs.call() >= lb - 1e-8

    def test_put_call_parity(self):
        bs  = BlackScholes(100, 105, 0.5, 0.05, 0.25)
        pcp = bs.put_call_parity_check()
        assert pcp["error"] < 1e-10

    def test_deep_itm_call_approaches_intrinsic(self):
        """Very deep ITM call ~ S - K*e^{-rT}"""
        bs  = BlackScholes(200, 50, 0.25, 0.05, 0.20)
        intrinsic = 200 - 50*np.exp(-0.05*0.25)
        assert abs(bs.call() - intrinsic) < 1.0

    def test_deep_otm_call_near_zero(self):
        bs = BlackScholes(50, 200, 0.25, 0.05, 0.20)
        assert bs.call() < 0.01

    def test_call_increases_with_vol(self):
        c1 = BlackScholes(100, 100, 0.25, 0.05, 0.20).call()
        c2 = BlackScholes(100, 100, 0.25, 0.05, 0.40).call()
        assert c2 > c1

    def test_delta_call_in_range(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20)
        d  = bs.delta("call")
        assert 0.0 <= d <= 1.0

    def test_delta_put_in_range(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20)
        d  = bs.delta("put")
        assert -1.0 <= d <= 0.0

    def test_gamma_positive(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20)
        assert bs.gamma() > 0

    def test_vega_positive(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20)
        assert bs.vega() > 0

    def test_theta_negative_call(self):
        """Theta should be negative for long options (time decay)."""
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20)
        assert bs.theta("call") < 0

    def test_implied_vol_roundtrip(self):
        """Compute price then recover σ — should match original."""
        sigma = 0.30
        bs    = BlackScholes(100, 100, 0.25, 0.05, sigma)
        price = bs.call()
        iv    = bs.implied_vol(price, "call")
        assert abs(iv - sigma) < 1e-4

    def test_expiry_payoff_call(self):
        """At T=0, option value = intrinsic."""
        bs = BlackScholes(110, 100, 0.0, 0.05, 0.20)
        assert abs(bs.call() - 10.0) < 1e-8

    def test_expiry_payoff_put_otm(self):
        bs = BlackScholes(110, 100, 0.0, 0.05, 0.20)
        assert abs(bs.put() - 0.0) < 1e-8


# ── Binomial Tree ─────────────────────────────────────────────────────────────
class TestBinomialTree:

    def test_converges_to_bs(self):
        """Binomial N=500 should match BS within 1 cent."""
        bs  = BlackScholes(100, 100, 0.25, 0.05, 0.20).call()
        bt  = BinomialTree(100, 100, 0.25, 0.05, 0.20, N=500, option_type="call").price()
        assert abs(bt - bs) < 0.01

    def test_american_put_ge_european(self):
        """American put >= European put (early exercise has value)."""
        eu = BinomialTree(100, 110, 0.25, 0.05, 0.20, N=200, option_type="put", exercise="european").price()
        am = BinomialTree(100, 110, 0.25, 0.05, 0.20, N=200, option_type="put", exercise="american").price()
        assert am >= eu - 1e-8

    def test_american_call_equals_european_no_dividend(self):
        """For no-dividend stock, early exercise never optimal for calls."""
        eu = BinomialTree(100, 100, 0.25, 0.05, 0.20, N=200, option_type="call", exercise="european").price()
        am = BinomialTree(100, 100, 0.25, 0.05, 0.20, N=200, option_type="call", exercise="american").price()
        assert abs(am - eu) < 0.02   # small N-discretisation tolerance

    def test_convergence_list_length(self):
        bt   = BinomialTree(100, 100, 0.25, 0.05, 0.20)
        conv = bt.convergence([10, 50, 100])
        assert len(conv) == 3

    def test_early_exercise_premium_nonneg(self):
        eep = BinomialTree(100, 110, 0.25, 0.05, 0.20, N=200, option_type="put").early_exercise_premium()
        assert eep >= 0


# ── Monte Carlo ───────────────────────────────────────────────────────────────
class TestMonteCarlo:

    def test_vanilla_call_close_to_bs(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20).call()
        mc = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=200_000, seed=0).price("call")
        assert abs(mc["price"] - bs) < 0.10   # within 10 cents at 200k paths

    def test_ci_contains_bs_price(self):
        bs = BlackScholes(100, 100, 0.25, 0.05, 0.20).call()
        mc = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=200_000, seed=42).price("call")
        assert mc["ci_lower"] <= bs <= mc["ci_upper"]

    def test_ci_lower_lt_upper(self):
        mc = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=1000).price("call")
        assert mc["ci_lower"] < mc["ci_upper"]

    def test_antithetic_reduces_std_error(self):
        mc = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=10000, seed=0)
        se_plain     = mc.price("call", antithetic=False)["std_error"]
        se_antithetic = mc.price("call", antithetic=True)["std_error"]
        assert se_antithetic <= se_plain * 1.05   # antithetic should not be worse

    def test_asian_cheaper_than_vanilla(self):
        mc      = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=50_000, seed=42)
        vanilla = mc.price("call")["price"]
        asian   = mc.asian_option("call")["price"]
        assert asian < vanilla + 0.5   # averaging reduces vol => cheaper (with some MC noise tolerance)

    def test_barrier_price_positive(self):
        mc = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=10_000, seed=42)
        b  = mc.barrier_option(85, "down-and-out", "call")
        assert b["price"] >= 0

    def test_barrier_cheaper_than_vanilla(self):
        mc      = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=50_000, seed=42)
        vanilla = mc.price("call")["price"]
        barrier = mc.barrier_option(85, "down-and-out", "call")["price"]
        assert barrier <= vanilla + 0.5

    def test_control_variate_keys(self):
        mc  = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=10_000)
        res = mc.price_with_control_variate("call")
        for k in ["price","std_error","ci_lower","ci_upper","variance_reduction"]:
            assert k in res

    def test_variance_reduction_gt_1(self):
        mc  = MonteCarlo(100, 100, 0.25, 0.05, 0.20, n_paths=50_000, seed=0)
        res = mc.price_with_control_variate("call")
        assert res["variance_reduction"] > 1.0

    def test_convergence_list(self):
        mc   = MonteCarlo(100, 100, 0.25, 0.05, 0.20)
        conv = mc.convergence([100, 1000, 10000])
        assert len(conv) == 3
        for n, price, se in conv:
            assert price > 0 and se > 0
