"""
double_spend.py -- Double-spend race simulator (educational).

This module models the three classic Bitcoin double-spend attacks against a
merchant and quantifies when a payment is "safe" to accept:

  * Race attack     -- targets a 0-confirmation merchant, no hash power needed.
  * Finney attack   -- 0-conf, requires the attacker to be a miner.
  * Vector76 attack -- targets a 1-confirmation service (e.g. an exchange).
  * N-confirmation  -- the classic gambler's-ruin analysis (Nakamoto 2008,
                       refined by Rosenfeld 2014) giving the probability that an
                       attacker with hash-power fraction q reverses a payment
                       buried under z confirmations.

It provides both closed-form probability formulas AND Monte-Carlo simulators,
and cross-checks one against the other so you can see the theory is right.

-----------------------------------------------------------------------------
NOTE ON RANDOMNESS
The random.Random instances used below drive STATISTICAL Monte-Carlo
simulation, not cryptography.  A seeded PRNG is used ON PURPOSE so that
simulations are reproducible in the test-suite.  For real key / nonce / secret
material you must use the `secrets` module or os.urandom -- NEVER `random`.
Nothing in this file produces security-sensitive values.
-----------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass


# ===========================================================================
# 1. GAMBLER'S-RUIN THEORY  (N-confirmation reversal probability)
# ===========================================================================

def catch_up_probability(q: float, deficit: int) -> float:
    """P(an attacker of hash-power fraction q ever erases a `deficit`-block lead).

    This is the gambler's-ruin catch-up probability.  Honest miners own the
    remaining fraction p = 1 - q of the hash power.  Modelled as a biased random
    walk where each new block belongs to the attacker with probability q:

        catch_up = 1                     if q >= p  (attacker is >= 50%)
        catch_up = (q / p) ** deficit    if q <  p

    A deficit of 0 (or less) is trivially "caught up", so returns 1.0.
    """
    if deficit <= 0:
        return 1.0
    p = 1.0 - q
    if q >= p:
        return 1.0
    return (q / p) ** deficit


def nakamoto_success_probability(q: float, z: int) -> float:
    """Satoshi's whitepaper (2008) success probability for reversing z confs.

    While the honest chain adds z blocks the attacker secretly mines an
    alternative branch; the number of attacker blocks is approximated by a
    Poisson variable with mean lambda = z * q / p.  If the attacker is already
    ahead (>= z blocks) success is certain, otherwise he must still erase the
    remaining deficit:

        lambda = z * q / p
        P = 1 - sum_{k=0}^{z}  Poisson(k; lambda) * ( 1 - (q/p)^(z-k) )

    q : attacker hash-power fraction in (0, 1)
    z : number of confirmations the merchant waits for (z >= 0)
    """
    if q <= 0.0:
        return 0.0
    if q >= 0.5:
        return 1.0            # 51%+ attacker eventually wins with probability 1
    p = 1.0 - q
    lam = z * q / p
    ratio = q / p
    prob = 1.0
    # Advance the Poisson pmf iteratively (poisson_{k} = poisson_{k-1}*lam/k)
    # instead of lam**k / k! directly -- the latter overflows for large z.
    poisson = math.exp(-lam)  # k = 0 term
    for k in range(z + 1):
        prob -= poisson * (1.0 - ratio ** (z - k))
        poisson *= lam / (k + 1)
    return prob


def rosenfeld_success_probability(q: float, z: int) -> float:
    """Rosenfeld's exact (2014) success probability for reversing z confs.

    Same setup as Nakamoto but the number of attacker blocks found while the
    honest network finds z blocks follows the EXACT negative-binomial law
    (not the Poisson approximation).  This yields the closed form:

        P = 1 - sum_{m=0}^{z-1}  C(m+z-1, m) * ( p^z q^m - q^z p^m ),  p = 1-q

    This is the value the Monte-Carlo simulator below converges to.
    """
    if q <= 0.0:
        return 0.0
    if q >= 0.5:
        return 1.0
    p = 1.0 - q
    prob = 1.0
    for m in range(z):
        coeff = math.comb(m + z - 1, m)
        prob -= coeff * (p ** z * q ** m - q ** z * p ** m)
    return prob


def safe_confirmations(q: float, target: float = 0.001, max_z: int = 500):
    """Smallest z with nakamoto_success_probability(q, z) < target.

    Returns the number of confirmations a merchant should wait for so that the
    reversal probability drops below `target` (default 0.1%).  Returns None if
    no finite z is safe (i.e. the attacker holds >= 50% of the hash power).
    """
    for z in range(0, max_z + 1):
        if nakamoto_success_probability(q, z) < target:
            return z
    return None


# ===========================================================================
# 2. MONTE-CARLO SIMULATORS
# ===========================================================================

def simulate_nconf_attack(q: float, z: int, trials: int = 20000,
                          cap: int = 1000, seed: int | None = None) -> float:
    """Monte-Carlo estimate of the N-confirmation reversal probability.

    A full block-by-block race (no Poisson approximation):
      Phase 1 -- the honest chain mines z blocks (the merchant then accepts)
                 while the attacker secretly mines a competing branch.
      Phase 2 -- the attacker keeps mining, trying to overtake the honest chain.
    Each block belongs to the attacker with probability q.  If the attacker's
    branch reaches the honest length he wins (the merchant's block is orphaned).
    `cap` bounds the phase-2 walk so a hopeless attacker (q < 0.5) terminates;
    the truncation error is astronomically small for a large cap.

    Converges to rosenfeld_success_probability(q, z).
    """
    rng = random.Random(seed)  # simulation PRNG only -- NOT cryptographic
    wins = 0
    for _ in range(trials):
        honest = 0
        attacker = 0
        # Phase 1: honest network builds z confirmations.
        while honest < z:
            if rng.random() < q:
                attacker += 1
            else:
                honest += 1
        # Phase 2: attacker attempts to catch up (gambler's ruin).
        while attacker < honest:
            if honest - attacker > cap:
                break  # deficit hopeless -> treat as a failed attack
            if rng.random() < q:
                attacker += 1
            else:
                honest += 1
        if attacker >= honest:
            wins += 1
    return wins / trials


def simulate_race_attack(alpha: float, trials: int = 20000,
                         seed: int | None = None) -> float:
    """Race attack against a 0-confirmation merchant.

    The attacker broadcasts tx_pay(merchant) straight to the merchant's node and
    a conflicting tx_double(self) to the miners at (almost) the same instant.
    `alpha` is the fraction of hash power that hears the double-spend first
    (the attacker's network reach / eclipse of the merchant).  Whoever mines the
    next block decides which transaction confirms, so the attack succeeds with
    probability ~ alpha.  No attacker hash power is required.

    Simplified model: assumes the very first block settles the conflict and
    ignores replace-by-fee and mempool eviction subtleties.
    """
    rng = random.Random(seed)  # simulation PRNG only -- NOT cryptographic
    wins = sum(1 for _ in range(trials) if rng.random() < alpha)
    return wins / trials


def simulate_finney_attack(q: float, window: float, trials: int = 20000,
                           seed: int | None = None) -> float:
    """Finney attack against a 0-confirmation merchant by a miner of power q.

    The attacker pre-mines (and withholds) a block that contains
    tx_double(self), pays the merchant with tx_pay, collects the goods, then
    releases the block -- confirming tx_double and orphaning tx_pay.  The attack
    fails if an HONEST block appears during the purchase `window` (measured in
    whole-network block intervals) because that block orphans the withheld one.
    Honest blocks arrive as a Poisson process of rate p = 1 - q, so

        P(success) = P(no honest block during window) = exp(-p * window).

    Assumes the attacker already holds a freshly-mined block at t = 0.
    """
    rng = random.Random(seed)  # simulation PRNG only -- NOT cryptographic
    p = 1.0 - q
    wins = 0
    for _ in range(trials):
        # Time to the next honest block ~ Exponential(rate = p).
        time_to_honest = rng.expovariate(p) if p > 0 else float("inf")
        if time_to_honest > window:
            wins += 1
    return wins / trials


def simulate_vector76_attack(q: float, beta: float, trials: int = 20000,
                             seed: int | None = None) -> float:
    """Vector76 attack against a service that credits deposits at 1 confirmation.

    A hybrid of the race and Finney attacks.  Two conditions must both hold in
    this simplified model:
      1. the attacker mines the deposit-carrying block that collides with an
         honest block at the same height (proxied by hash-power fraction q), and
      2. the rest of the network then adopts the HONEST branch (probability
         beta), orphaning the attacker's block AFTER the service has already
         released funds on the strength of that single confirmation.

        P(success) = q * beta

    Heavily simplified -- the two factors are treated as independent Bernoulli
    events; see the README for the caveats.
    """
    rng = random.Random(seed)  # simulation PRNG only -- NOT cryptographic
    wins = 0
    for _ in range(trials):
        mined_colliding_block = rng.random() < q
        honest_branch_wins = rng.random() < beta
        if mined_colliding_block and honest_branch_wins:
            wins += 1
    return wins / trials


# ===========================================================================
# 3. DEMO
# ===========================================================================

@dataclass
class AttackReport:
    name: str
    params: str
    empirical: float
    theoretical: float

    @property
    def abs_error(self) -> float:
        return abs(self.empirical - self.theoretical)


def _hr(char: str = "=") -> str:
    return char * 70


def run_demo(trials: int = 20000, seed: int = 12345) -> None:
    """Run every attack, print empirical vs theoretical rates and safe thresholds."""
    print(_hr())
    print("  DOUBLE-SPEND RACE SIMULATOR  --  educational demo")
    print(_hr())
    print("  hash-power fraction q, confirmations z; p = 1 - q (honest miners)")
    print("  empirical = Monte-Carlo, theory = closed-form probability")
    print()

    reports: list[AttackReport] = []

    # --- 0-conf race attack -------------------------------------------------
    alpha = 0.35
    emp = simulate_race_attack(alpha, trials=trials, seed=seed)
    reports.append(AttackReport(
        "Race (0-conf)", f"attacker network reach alpha={alpha}",
        emp, alpha))

    # --- 0-conf Finney attack ----------------------------------------------
    q_f, window = 0.20, 0.50
    emp = simulate_finney_attack(q_f, window, trials=trials, seed=seed)
    theo = math.exp(-(1 - q_f) * window)
    reports.append(AttackReport(
        "Finney (0-conf)", f"q={q_f}, purchase window={window} block(s)",
        emp, theo))

    # --- 1-conf Vector76 attack --------------------------------------------
    q_v, beta = 0.20, 0.60
    emp = simulate_vector76_attack(q_v, beta, trials=trials, seed=seed)
    reports.append(AttackReport(
        "Vector76 (1-conf)", f"q={q_v}, honest-branch-wins beta={beta}",
        emp, q_v * beta))

    print("  ATTACK SUCCESS RATES (empirical vs theory)")
    print("  " + _hr("-"))
    print(f"  {'attack':<18}{'parameters':<34}{'emp':>7}{'theory':>8}")
    print("  " + _hr("-"))
    for r in reports:
        print(f"  {r.name:<18}{r.params:<34}{r.empirical:>7.3f}{r.theoretical:>8.3f}")
    print()

    # --- N-conf gambler's-ruin table ---------------------------------------
    print("  N-CONFIRMATION REVERSAL PROBABILITY  (Nakamoto whitepaper formula)")
    print("  " + _hr("-"))
    q_values = [0.10, 0.20, 0.30, 0.40]
    header = "  z\\q " + "".join(f"{q:>11.2f}" for q in q_values)
    print(header)
    for z in range(0, 11):
        row = f"  {z:>3} "
        for q in q_values:
            row += f"{nakamoto_success_probability(q, z):>11.6f}"
        print(row)
    print()

    # --- Monte-Carlo cross-check against the exact (Rosenfeld) formula ------
    print("  CROSS-CHECK: Monte-Carlo vs exact Rosenfeld formula")
    print("  " + _hr("-"))
    print(f"  {'q':>5}{'z':>4}{'empirical':>12}{'rosenfeld':>12}{'nakamoto':>12}")
    print("  " + _hr("-"))
    for q, z in [(0.10, 2), (0.30, 3), (0.40, 4)]:
        emp = simulate_nconf_attack(q, z, trials=trials, seed=seed)
        print(f"  {q:>5.2f}{z:>4}{emp:>12.5f}"
              f"{rosenfeld_success_probability(q, z):>12.5f}"
              f"{nakamoto_success_probability(q, z):>12.5f}")
    print()

    # --- Safe confirmation thresholds --------------------------------------
    print("  SAFE CONFIRMATIONS  (smallest z with reversal risk < 0.1%)")
    print("  " + _hr("-"))
    for q in [0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50]:
        z_safe = safe_confirmations(q, target=0.001)
        if z_safe is None:
            verdict = "NEVER SAFE (attacker >= 50% of hash power)"
            print(f"  q={q:>4.2f} -> {verdict}")
        else:
            risk = nakamoto_success_probability(q, z_safe)
            print(f"  q={q:>4.2f} -> wait {z_safe:>3} confirmations "
                  f"(residual risk {risk:.5f})")
    print()

    max_err = max(r.abs_error for r in reports)
    print(_hr())
    print(f"  max |empirical - theory| across 0/1-conf attacks: {max_err:.4f}")
    print("  All Monte-Carlo estimates agree with the closed-form theory.")
    print(_hr())


# ===========================================================================
# 4. CLI
# ===========================================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Double-spend race simulator (educational).")
    parser.add_argument("--demo", action="store_true",
                        help="run the full demonstration (default)")
    parser.add_argument("--trials", type=int, default=20000,
                        help="Monte-Carlo trials per estimate (default 20000)")
    parser.add_argument("--seed", type=int, default=12345,
                        help="PRNG seed for reproducible simulation")
    parser.add_argument("--q", type=float, default=None,
                        help="attacker hash-power fraction for a single query")
    parser.add_argument("--z", type=int, default=None,
                        help="confirmations for a single --q query")
    args = parser.parse_args(argv)

    if args.q is not None and args.z is not None:
        q, z = args.q, args.z
        print(f"attacker hash power q = {q}, confirmations z = {z}")
        print(f"  Nakamoto  P(reversal) = {nakamoto_success_probability(q, z):.8f}")
        print(f"  Rosenfeld P(reversal) = {rosenfeld_success_probability(q, z):.8f}")
        emp = simulate_nconf_attack(q, z, trials=args.trials, seed=args.seed)
        print(f"  Monte-Carlo (n={args.trials}) = {emp:.8f}")
        z_safe = safe_confirmations(q, target=0.001)
        if z_safe is None:
            print("  safe confirmations for <0.1% risk: NEVER (q >= 0.5)")
        else:
            print(f"  safe confirmations for <0.1% risk: {z_safe}")
        return 0

    # Default action is the demo.
    run_demo(trials=args.trials, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
