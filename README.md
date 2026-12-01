# TinyMind

A 5,649-parameter recursive reasoner that solves hard Sudoku, trained and evaluated on a free CPU.

On the Sudoku-Extreme benchmark it reaches **81.6% held-out** (mean over 3 seeds), versus the
published small-model baseline of **53.9% +/- 6.5% at about 6,000 parameters**. The gain does not
come from a bigger model. It comes from running 64 short reasoning chains and picking one with a
confidence-weighted vote that never checks the Sudoku rules.

This repository ships the trained weights and the raw per-chain dumps, so the headline number
reproduces in a few seconds with no GPU and no training:

```
python3 reproduce.py
```

```
  seed 0:  single chain 47.5%   ->   vote (T=4) 90.9%
  seed 1:  single chain 49.4%   ->   vote (T=4) 85.4%
  seed 2:  single chain 42.9%   ->   vote (T=4) 68.6%

  mean over 3 seeds: single 46.6%   ->   vote 81.6%
```

## What the result is, and what it is not

- **It is** a parameter- and compute-efficiency result. A single reasoning chain solves only 43 to 49%
  of the puzzles. The jump to 81.6% is test-time compute: 64 chains plus selection.
- **The selector is deliberately weak.** It groups the identical final grids produced by the 64 chains
  and weights each group by the model's own confidence (sum of log max-probability over the open cells).
  It never checks a single Sudoku constraint. That is a weaker assumption than the baseline's own
  answer-selection step, so the comparison is not inflated by a built-in solver. A verifier that does
  check the rules scores higher (around 88% mean), but that number is not the claim.
- **It is not a record.** Larger recursive models reach around 98% at 12,000 parameters on the same
  benchmark. TinyMind lives in the tiny regime: how much reasoning you can buy with recursion and
  selection instead of parameters.
- **It uses about 8 times fewer recursion steps** than the baseline's reported protocol (64 chains at
  128 steps, versus 64 chains at 1,000 steps).

## The model

`train.py` is a digit-equivariant message-passing network on the cell-by-digit graph. State is
`h[batch, cell, digit, hidden]` with `hidden = 16`; the same weights are applied at every recursion
step with deep supervision in detached segments. Messages are the mean and max over each cell's row,
column, box and the other digits in the same cell, then a LayerNorm residual update. Because the
digit symmetry is built into the architecture, the model does not need to learn it from data. Total
parameters: 5,649.

Train from scratch (CPU, a few hours):

```
python3 train.py --arch mp --hidden 16 --data data/sx1k.npz --seed 0 --minutes 180 \
                 --eval_steps 128 --bok 64:0.5:128 --save w.pt
```

## The protocol (stated plainly, because it is the whole point)

1. Train on 1,000 Sudoku-Extreme training puzzles with symmetry augmentation, three seeds.
2. On the **selection** split (test puzzles 0-999), sweep the vote temperature T and fix `T = 4`
   (`python3 reproduce.py --selection`). T is flat from 2 to 8, so this choice is not tuned to a cliff.
3. Apply that fixed selector, unchanged, to the **held-out** split (test puzzles 1000-1999). That is
   the 81.6% reported above. The selection and held-out puzzles do not overlap.

Leak checks: the test puzzles and their solutions never appear in training. The checker
(`evals/checker.py`) is an exact verifier (clues preserved, every row, column and box a permutation of
1 to 9).

## Repository layout

```
train.py                     model + training (digit-equivariant message passing)
reproduce.py                 reproduce the headline from the dumps, no training
evals/checker.py             exact Sudoku verifier
data/sx1k.npz, sx10k.npz     training subsets of Sudoku-Extreme (leak-clean test split)
runs/heldout/seed{0,1,2}/    chains.npz (64 chains per puzzle, 1000-1999), w.pt, ev.json
runs/selection/seed{0,1,2}/  chains.npz (64 chains per puzzle, 0-999)
runs/selection/selectors_sweep.json   full sweep of every selector tried on the selection split
```

Each `chains.npz` holds, per puzzle: the final grid of all 64 chains (`fk`), the reference solution
(`y`), and per-chain features including confidence (`conf`). `reproduce.py` reads only `fk` and `conf`.

## Prior art and honest comparison

The comparison baseline is the tiny recursive-model line of work (around 54% at 6k parameters, 99% at
16k parameters on Sudoku-Extreme), which augments digit relabelings during training; TinyMind builds
that symmetry into the architecture instead. The idea of reasoning on a cell graph goes back to
Recurrent Relational Networks (Palm et al., 2018). None of those numbers were re-run here; they are
cited from the respective papers. The only claim made here is the measured one: 5,649 parameters,
confidence-vote selection without a rule check, 81.6% held-out, on a free CPU.

## License

MIT. See `LICENSE`.
