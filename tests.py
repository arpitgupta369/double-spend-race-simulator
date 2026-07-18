"""
tests.py -- correctness checks for the double-spend race simulator.

Run:  python tests.py

Verifies that:
  * the gambler's-ruin formulas reproduce the published Bitcoin-whitepaper
    numbers to 1e-6,
  * closed-form probabilities are monotone in q and z and behave at the edges,
  * the Monte-Carlo simulators converge to the exact/theoretical formulas,
  * the safe-confirmation threshold logic is self-consistent.
"""

import math

from double_spend import (
    catch_up_probability,
    nakamoto_success_probability,
    rosenfeld_success_probability,
    safe_confirmations,
    simulate_nconf_attack,
    simulate_race_attack,
    simulate_finney_attack,
    simulate_vector76_attack,
)

_passed = 0
_failed = 0


def check(name, condition, detail=""):
    global _passed, _failed
    if condition:
        _passed += 1
        print(f"  [PASS] {name}")
    else:
        _failed += 1
        print(f"  [FAIL] {name}  {detail}")


def approx(a, b, tol):
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# 1. Whitepaper reference values (Satoshi Nakamoto, 2008, q = 0.1).
#    These are the exact numbers printed in the Bitcoin whitepaper.
# ---------------------------------------------------------------------------
print("Whitepaper reference values (q=0.1):")
WHITEPAPER_Q01 = {
    0: 1.0,
    1: 0.2045873,
    2: 0.0509779,
    3: 0.0131722,
    4: 0.0034552,
    5: 0.0009137,
    6: 0.0002428,
    8: 0.0000173,
    10: 0.0000012,
}
for z, expected in WHITEPAPER_Q01.items():
    got = nakamoto_success_probability(0.1, z)
    check(f"nakamoto(0.1, {z}) == {expected}",
          approx(got, expected, 1e-6), f"got {got:.7f}")

# A second point from the paper (q = 0.3, z = 5 -> 0.1773523).
check("nakamoto(0.3, 5) == 0.1773523",
      approx(nakamoto_success_probability(0.3, 5), 0.1773523, 1e-6),
      f"got {nakamoto_success_probability(0.3, 5):.7f}")


# ---------------------------------------------------------------------------
# 2. Edge cases and structural properties.
# ---------------------------------------------------------------------------
print("\nStructural properties:")
check("0-conf is always reversible: nakamoto(q,0) == 1",
      approx(nakamoto_success_probability(0.25, 0), 1.0, 1e-12))
check("0-conf is always reversible: rosenfeld(q,0) == 1",
      approx(rosenfeld_success_probability(0.25, 0), 1.0, 1e-12))
check("51% attacker always wins: nakamoto(0.5, 6) == 1",
      approx(nakamoto_success_probability(0.5, 6), 1.0, 1e-12))
check("51% attacker always wins: rosenfeld(0.6, 6) == 1",
      approx(rosenfeld_success_probability(0.6, 6), 1.0, 1e-12))
check("zero hash power never wins: nakamoto(0, 3) == 0",
      approx(nakamoto_success_probability(0.0, 3), 0.0, 1e-12))

check("catch_up(q, 0) == 1", approx(catch_up_probability(0.2, 0), 1.0, 1e-12))
check("catch_up(0.1, 1) == q/p", approx(catch_up_probability(0.1, 1), 0.1 / 0.9, 1e-12))
check("catch_up(0.5, 4) == 1 (>=50%)", approx(catch_up_probability(0.5, 4), 1.0, 1e-12))

# Monotone decreasing in z (more confirmations -> safer).
mono_z = all(nakamoto_success_probability(0.3, z) > nakamoto_success_probability(0.3, z + 1)
             for z in range(0, 20))
check("reversal probability strictly decreases with z", mono_z)

# Monotone increasing in q (more hash power -> more dangerous).
mono_q = all(nakamoto_success_probability(q, 6) < nakamoto_success_probability(q + 0.05, 6)
             for q in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
check("reversal probability strictly increases with q", mono_q)


# ---------------------------------------------------------------------------
# 3. Nakamoto (Poisson) vs Rosenfeld (exact): close but not identical.
# ---------------------------------------------------------------------------
print("\nNakamoto (Poisson) vs Rosenfeld (exact):")
for q, z in [(0.1, 1), (0.1, 3), (0.2, 4), (0.3, 6)]:
    n = nakamoto_success_probability(q, z)
    r = rosenfeld_success_probability(q, z)
    check(f"|nakamoto-rosenfeld| small at q={q}, z={z}",
          approx(n, r, 0.05), f"nakamoto={n:.5f} rosenfeld={r:.5f}")
# Exact identity we can pin: rosenfeld(0.1, 1) == p - q flipped == 0.2
check("rosenfeld(0.1, 1) == 0.2 exactly",
      approx(rosenfeld_success_probability(0.1, 1), 0.2, 1e-12),
      f"got {rosenfeld_success_probability(0.1, 1):.7f}")


# ---------------------------------------------------------------------------
# 4. Monte-Carlo simulators converge to the closed forms.
# ---------------------------------------------------------------------------
print("\nMonte-Carlo convergence (n=60000):")
N = 60000

for q, z in [(0.1, 1), (0.2, 2), (0.3, 3), (0.4, 3)]:
    emp = simulate_nconf_attack(q, z, trials=N, seed=7)
    exact = rosenfeld_success_probability(q, z)
    check(f"MC N-conf ~ Rosenfeld at q={q}, z={z}",
          approx(emp, exact, 0.02), f"emp={emp:.4f} exact={exact:.4f}")

alpha = 0.35
emp = simulate_race_attack(alpha, trials=N, seed=7)
check("MC race ~ alpha", approx(emp, alpha, 0.02), f"emp={emp:.4f}")

q_f, window = 0.2, 0.5
emp = simulate_finney_attack(q_f, window, trials=N, seed=7)
theo = math.exp(-(1 - q_f) * window)
check("MC Finney ~ exp(-p*window)", approx(emp, theo, 0.02),
      f"emp={emp:.4f} theory={theo:.4f}")

q_v, beta = 0.2, 0.6
emp = simulate_vector76_attack(q_v, beta, trials=N, seed=7)
check("MC Vector76 ~ q*beta", approx(emp, q_v * beta, 0.02),
      f"emp={emp:.4f} theory={q_v * beta:.4f}")


# ---------------------------------------------------------------------------
# 5. Safe-confirmation threshold logic.
# ---------------------------------------------------------------------------
print("\nSafe-confirmation thresholds:")
target = 0.001
z_prev = -1
for q in [0.05, 0.10, 0.20, 0.30, 0.40]:
    z_safe = safe_confirmations(q, target=target)
    # Self-consistency: risk at z_safe is below target, at z_safe-1 it is not.
    ok = (z_safe is not None
          and nakamoto_success_probability(q, z_safe) < target
          and (z_safe == 0 or nakamoto_success_probability(q, z_safe - 1) >= target))
    check(f"safe_confirmations self-consistent at q={q} (z={z_safe})", ok)
    # More hash power should never need fewer confirmations.
    check(f"safe z non-decreasing in q at q={q}", z_safe >= z_prev,
          f"z_safe={z_safe} z_prev={z_prev}")
    z_prev = z_safe

check("safe_confirmations returns None for a 50% attacker",
      safe_confirmations(0.5, target=target) is None)


# ---------------------------------------------------------------------------
print("\n" + "=" * 50)
print(f"  {_passed} passed, {_failed} failed")
print("=" * 50)
raise SystemExit(1 if _failed else 0)
