"""Reproduce the TinyMind headline number from the dumped reasoning chains.

Each run file runs/{heldout,selection}/seed{0,1,2}/chains.npz holds, for 1,000 test
puzzles, the final grid of all 64 recursion chains plus per-chain features. No Sudoku
solver is used here: the selector below never checks the rules. It only groups identical
final grids and weights them by the model's own confidence.

  python3 reproduce.py            # held-out puzzles (1000-1999): the reported 81.6%
  python3 reproduce.py --selection  # selection puzzles (0-999): how T=4 was chosen

Fields in each .npz:
  fk     (n, K, 81) int8   final grid of each of the K=64 chains
  y      (n, 81)    int8   reference solution
  conf   (n, K)     float  per-chain confidence = sum of log max-prob over open cells
Features NOT read by the selector: `found` (the rule check). The selector uses fk + conf only.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T_FIXED = 4.0  # chosen on the selection set, then applied unchanged to held-out


def wvote_conf(fk_i, conf_i, T):
    """Confidence-weighted majority vote over distinct final grids. No rule check."""
    keys, inv = np.unique(fk_i, axis=0, return_inverse=True)
    inv = inv.ravel()
    c = conf_i / T
    w = np.exp(c - c.max())
    tot = np.zeros(len(keys))
    np.add.at(tot, inv, w)
    winner = tot.argmax()
    j = np.flatnonzero(inv == winner)[0]  # a representative chain of the winning grid
    return j


def solve_rate(d, T):
    fk, y, conf = d["fk"], d["y"], d["conf"]
    n = fk.shape[0]
    hit = 0
    for i in range(n):
        j = wvote_conf(fk[i], conf[i], T)
        hit += bool((fk[i, j] == y[i]).all())
    return hit / n


def single_chain_rate(d):
    fk, y = d["fk"], d["y"]
    return float((fk[:, 0, :] == y).all(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", action="store_true",
                    help="use the selection split (puzzles 0-999) and sweep T")
    args = ap.parse_args()

    split = "selection" if args.selection else "heldout"
    print(f"TinyMind -- 5,649 parameters -- Sudoku-Extreme -- {split} split")
    print("selector: confidence-weighted majority vote, NO rule check\n")

    rates, singles = [], []
    for s in (0, 1, 2):
        d = np.load(os.path.join(HERE, "runs", split, f"seed{s}", "chains.npz"))
        r = solve_rate(d, T_FIXED)
        sc = single_chain_rate(d)
        rates.append(r)
        singles.append(sc)
        print(f"  seed {s}:  single chain {sc:5.1%}   ->   vote (T={T_FIXED:g}) {r:5.1%}")

    mean = sum(rates) / len(rates)
    print(f"\n  mean over 3 seeds: single {sum(singles)/3:5.1%}   ->   vote {mean:5.1%}")
    print("  published TRMP baseline at ~6k params: 53.9% +/- 6.5%")

    if args.selection:
        print("\n  T sweep on the selection split (why T=4 was fixed):")
        for T in (0.5, 1, 2, 4, 8, 16, 32):
            rs = []
            for s in (0, 1, 2):
                d = np.load(os.path.join(HERE, "runs", split, f"seed{s}", "chains.npz"))
                rs.append(solve_rate(d, T))
            print(f"    T={T:>4g}:  " + "  ".join(f"{x:5.1%}" for x in rs)
                  + f"   mean {sum(rs)/3:5.1%}")
        print("\n  T is flat from 2 to 8; T=4 fixed here, then applied unchanged to held-out.")


if __name__ == "__main__":
    main()
