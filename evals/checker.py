"""Exact checker: a prediction counts as solved only if it keeps every clue and satisfies every
row/column/box constraint (independent of the stored label)."""
import numpy as np


def solved_mask(pred, puzzle, r, c):
    pred = np.asarray(pred); puzzle = np.asarray(puzzle)
    n = r * c
    B = pred.shape[0]
    g = pred.reshape(B, n, n)
    ok = np.all((puzzle == 0) | (pred == puzzle), axis=1)
    target = np.arange(1, n + 1)
    rows = np.all(np.sort(g, axis=2) == target, axis=(1, 2))
    cols = np.all(np.sort(g, axis=1) == target[:, None], axis=(1, 2))
    boxes = g.reshape(B, n // r, r, n // c, c).transpose(0, 1, 3, 2, 4).reshape(B, n, n)
    bx = np.all(np.sort(boxes, axis=2) == target, axis=(1, 2))
    return ok & rows & cols & bx
