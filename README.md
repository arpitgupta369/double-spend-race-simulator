# Double-Spend Race Simulator

**Simulate race, Finney, and Vector76 double-spend attacks against 0-conf and N-conf merchants, and compute how many confirmations make a payment safe.**

## What this is

A double-spend is the core failure a blockchain is built to prevent: an attacker
spends the same coin twice by getting the network to accept one transaction
while quietly replacing it with a conflicting one. This project reproduces the
three textbook attacks a merchant faces (the **race**, **Finney**, and
**Vector76** attacks) plus the classic **N-confirmation** analysis, and answers
the practical question every merchant asks: *how many confirmations should I
wait for before I hand over the goods?* It sits at the intersection of
Nakamoto consensus, the longest-chain rule, and payment-acceptance policy.

## How it works

The safety of accepting a payment is governed by a biased random walk between
the honest chain (hash-power fraction `p`) and the attacker (`q = 1 - p`).

- **Race attack (0-conf).** The attacker sends `tx_pay(merchant)` to the
  merchant and a conflicting `tx_double(self)` to the miners at almost the same
  moment. Whichever transaction the next block includes wins. Success ~ `alpha`,
  the fraction of hash power that heard the double-spend first. No mining
  needed.
- **Finney attack (0-conf).** A *mining* attacker pre-mines and withholds a
  block containing `tx_double`, pays the merchant, takes the goods, then
  releases the block to orphan the payment. It fails only if an honest block
  appears during the purchase window, which happens with probability
  `1 - exp(-p * window)`. So `P(success) = exp(-p * window)`.
- **Vector76 attack (1-conf).** A hybrid aimed at services that credit deposits
  at one confirmation. The attacker mines a block carrying the deposit and, when
  an honest block collides at the same height, ships his block straight to the
  target so it sees 1 confirmation, while betting the wider network adopts the
  honest branch and orphans his block after withdrawal. Modelled as
  `P(success) = q * beta`.
- **N-confirmation (gambler's ruin).** The merchant waits for `z` confirmations.
  While the honest chain builds those `z` blocks the attacker secretly mines a
  competing branch, then keeps trying to overtake it. Satoshi's whitepaper
  approximates the attacker's head start with a Poisson variable of mean
  `lambda = z * q / p`:

  ```
  P = 1 - sum_{k=0}^{z}  Poisson(k; lambda) * ( 1 - (q/p)^(z-k) )
  ```

  Rosenfeld (2014) replaces the Poisson approximation with the exact
  negative-binomial law:

  ```
  P = 1 - sum_{m=0}^{z-1}  C(m+z-1, m) * ( p^z q^m - q^z p^m )
  ```

  The Monte-Carlo simulator races the two chains block-by-block (each block is
  the attacker's with probability `q`) and converges to the **exact Rosenfeld**
  value, confirming both formulas. An attacker with `q >= 0.5` catches up with
  probability 1, so no number of confirmations is ever safe against a majority.

## Features

- Three attack simulators (race, Finney, Vector76) with documented models and
  closed-form expectations to check against.
- Nakamoto (Poisson) **and** Rosenfeld (exact) N-confirmation formulas.
- Full block-by-block Monte-Carlo N-confirmation race that converges to the
  exact formula.
- `safe_confirmations(q, target)` -- smallest `z` that drops reversal risk below
  a threshold (default 0.1%).
- Reproduces the Bitcoin whitepaper probability table to `1e-6` (verified in
  the test suite).
- `--demo` prints empirical-vs-theory tables; `--q/--z` answers a single query.
- Pure Python standard library -- no third-party dependencies.

## Tech stack

- Python 3.9+ (standard library only: `math`, `random`, `argparse`,
  `dataclasses`).
- Monte-Carlo randomness uses a seeded `random.Random` **for reproducibility of
  the statistics only** -- see the security note below.

## Installation

```bash
git clone https://github.com/arpitgupta369/double-spend-race-simulator.git
cd double-spend-race-simulator
python --version   # need 3.9 or newer; no pip install required
```

## Usage

Run the full demonstration:

```bash
python double_spend.py --demo
```

Expected output (truncated):

```
======================================================================
  DOUBLE-SPEND RACE SIMULATOR  --  educational demo
======================================================================
  ATTACK SUCCESS RATES (empirical vs theory)
  ----------------------------------------------------------------------
  attack            parameters                            emp  theory
  ----------------------------------------------------------------------
  Race (0-conf)     attacker network reach alpha=0.35   0.358   0.350
  Finney (0-conf)   q=0.2, purchase window=0.5 block(s)  0.664   0.670
  Vector76 (1-conf) q=0.2, honest-branch-wins beta=0.6  0.124   0.120

  N-CONFIRMATION REVERSAL PROBABILITY  (Nakamoto whitepaper formula)
  ----------------------------------------------------------------------
  z\q        0.10       0.20       0.30       0.40
    0    1.000000   1.000000   1.000000   1.000000
    1    0.204587   0.415899   0.627749   0.828861
    ...
   10    0.000001   0.001067   0.041660   0.359976

  SAFE CONFIRMATIONS  (smallest z with reversal risk < 0.1%)
  ----------------------------------------------------------------------
  q=0.10 -> wait   5 confirmations (residual risk 0.00091)
  q=0.30 -> wait  24 confirmations (residual risk 0.00081)
  q=0.45 -> wait 340 confirmations (residual risk 0.00099)
  q=0.50 -> NEVER SAFE (attacker >= 50% of hash power)
```

Query a single scenario:

```bash
python double_spend.py --q 0.25 --z 6
```

```
attacker hash power q = 0.25, confirmations z = 6
  Nakamoto  P(reversal) = 0.04994260
  Rosenfeld P(reversal) = 0.06865501
  Monte-Carlo (n=20000) = 0.06890000
  safe confirmations for <0.1% risk: 15
```

Run the verification suite:

```bash
python tests.py
```

```
==================================================
  43 passed, 0 failed
==================================================
```

## Project structure

```
double-spend-race-simulator/
├── double_spend.py     # formulas, Monte-Carlo simulators, demo, CLI
├── tests.py            # 43 checks incl. whitepaper reference values
├── requirements.txt    # (stdlib only -- no external dependencies)
├── README.md
├── LICENSE
└── .gitignore
```

## Security / Educational disclaimer

**This is an educational and reference implementation for authorized security
research and education ONLY.** It exists to teach how double-spend attacks and
confirmation policy work. It is **not audited**, is **not constant-time**, and
must **not** be used to attack real systems or to secure real funds.

The attack simulators are deliberately **simplified probabilistic models**: the
race model assumes the first block settles the conflict; the Finney model
assumes the attacker already holds a fresh block and ignores mempool eviction;
the Vector76 model treats the "mined a colliding block" and "network adopts the
honest branch" events as independent Bernoulli trials. Real-world outcomes
depend on network topology, relay policy, replace-by-fee, and miner behaviour
not modelled here. The N-confirmation math is standard (Nakamoto 2008,
Rosenfeld 2014) but assumes constant hash power and instantaneous propagation.

The Monte-Carlo randomness uses Python's `random` module **on purpose**, seeded
for reproducible statistics -- it is *simulation* randomness, not cryptography.
For any real key, nonce, or secret material you must use `secrets` or
`os.urandom`, never `random`.

---

Built by **Arpit Gupta** - [GitHub](https://github.com/arpitgupta369) . [LinkedIn](https://linkedin.com/in/arpit-gupta-060b302a7/)
