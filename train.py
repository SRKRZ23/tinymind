"""TinyMind v3: digit-equivariant message passing on the cell x digit graph, CPU only, <= 6k params.

Goal (2026-11-22): beat TRMP (arXiv 2610.18649) below its small-model cliff (~54 % at 6k params, Sudoku-Extreme,
1k training puzzles). TRMP is not digit-equivariant (it augments digit relabelings); we build the symmetry in.

Archs (same state h[b, cell, digit, H], tied weights, deep supervision in detached segments):
  v1   : mean over peers of h (the 11-21 model), LayerNorm residual MLP update.          (control)
  mp   : per-node message MLP, then mean AND max over peers (row, col, box, other digits in the cell),
         LayerNorm residual MLP update. Max keeps "this digit is already placed by a peer" sharp.
  gru  : same messages as mp, GRU update (memory like TRMP).
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="mp", choices=["v1", "mp", "gru"])
ap.add_argument("--data", default="data/sx1k.npz")
ap.add_argument("--hidden", type=int, default=16)
ap.add_argument("--seg", type=int, default=4, help="steps per detached supervision segment")
ap.add_argument("--segs", type=int, default=4, help="segments per training sample")
ap.add_argument("--eval_steps", default="32,64,128,256")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--warmup", type=int, default=300)
ap.add_argument("--minutes", type=float, default=5)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--eval_n", type=int, default=1000)
ap.add_argument("--eval_off", type=int, default=0)
ap.add_argument("--train_n", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/eq3.json")
ap.add_argument("--save", default="")
ap.add_argument("--bok", default="", help="best-of-K eval with a Sudoku verifier, e.g. 32:0.5:128 (K:sigma:steps)")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)

N, D = 81, 9
rows, cols = np.arange(N) // 9, np.arange(N) % 9
boxes = (rows // 3) * 3 + cols // 3
A = torch.zeros(3, N, N)
PIDX = []
for k, key in enumerate((rows, cols, boxes)):
    idx = []
    for i in range(N):
        peers = [j for j in range(N) if key[j] == key[i] and j != i]
        A[k, i, peers] = 1.0 / len(peers)
        idx.append(peers)
    PIDX.append(torch.tensor(idx))                       # [N, 8]
DIDX = torch.tensor([[e for e in range(D) if e != d] for d in range(D)])  # [D, 8]
PEER = (A.sum(0) > 0).float()
UNITS = torch.tensor([list(np.where(rows == r)[0]) for r in range(9)] + [list(np.where(cols == c)[0]) for c in range(9)]
                     + [list(np.where(boxes == b)[0]) for b in range(9)])


def valid(pred, x):
    ok = torch.where(x > 0, pred == x, torch.ones_like(pred, dtype=torch.bool)).all(1)
    return ok & (torch.sort(pred[:, UNITS], -1).values == torch.arange(1, 10)).all(-1).all(-1)


def feats(x):
    g = F.one_hot(x.long(), D + 1)[..., 1:].float()
    filled = (x > 0).float().unsqueeze(-1).expand(-1, -1, D)
    peer_g = (torch.einsum("nm,bmd->bnd", PEER, g) > 0).float()
    return torch.stack([g, filled, peer_g], -1)          # [B, N, D, 3]


def pool(m):
    """mean and max over row / col / box peers and over the other digits of the same cell. m: [B, N, D, H]."""
    outs = []
    for k in range(3):
        p = m[:, PIDX[k]]                                # [B, N, 8, D, H]
        outs += [p.mean(2), p.amax(2)]
    q = m[:, :, DIDX]                                    # [B, N, D, 8, H]
    outs += [q.mean(3), q.amax(3)]
    return torch.cat(outs, -1)                           # [B, N, D, 8H]


class Model(nn.Module):
    def __init__(self, arch, H):
        super().__init__()
        self.arch = arch
        self.inp = nn.Linear(3, H)
        self.out = nn.Linear(H, 1)
        if arch == "v1":
            self.f = nn.Sequential(nn.Linear(5 * H + 3, 2 * H), nn.GELU(), nn.Linear(2 * H, H))
            self.norm = nn.LayerNorm(H)
        else:
            self.msg = nn.Sequential(nn.Linear(H, H), nn.GELU())
            if arch == "mp":
                self.f = nn.Sequential(nn.Linear(9 * H + 3, 2 * H), nn.GELU(), nn.Linear(2 * H, H))
                self.norm = nn.LayerNorm(H)
            else:
                self.gru = nn.GRUCell(8 * H + 3, H)

    def step(self, h, fx):
        if self.arch == "v1":
            r, c, b = (torch.einsum("nm,bmdh->bndh", A[k], h) for k in range(3))
            other = (h.sum(2, keepdim=True) - h) / (D - 1)
            return self.norm(h + self.f(torch.cat([h, r, c, b, other, fx], -1)))
        agg = pool(self.msg(h))
        if self.arch == "mp":
            return self.norm(h + self.f(torch.cat([h, agg, fx], -1)))
        sh = h.shape
        return self.gru(torch.cat([agg, fx], -1).reshape(-1, agg.shape[-1] + 3), h.reshape(-1, sh[-1])).reshape(sh)

    def logits(self, h):
        return self.out(h).squeeze(-1)


def augment(x, y):
    B = x.shape[0]
    X, Y = x.reshape(B, 9, 9), y.reshape(B, 9, 9)
    if rng.random() < 0.5:
        X, Y = X.transpose(0, 2, 1), Y.transpose(0, 2, 1)
    rp = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
    cp = np.concatenate([s * 3 + rng.permutation(3) for s in rng.permutation(3)])
    X, Y = X[:, rp][:, :, cp], Y[:, rp][:, :, cp]
    return X.reshape(B, 81).copy(), Y.reshape(B, 81).copy()


d = np.load(a.data)
xtr, ytr = d["x_train"], d["y_train"]
if a.train_n:
    xtr, ytr = xtr[: a.train_n], ytr[: a.train_n]
xte, yte = d["x_test"][a.eval_off: a.eval_off + a.eval_n], d["y_test"][a.eval_off: a.eval_off + a.eval_n]
model = Model(a.arch, a.hidden)
if os.environ.get("LOADW"): model.load_state_dict(torch.load(os.environ["LOADW"]))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
nparam = sum(p.numel() for p in model.parameters())
print(f"arch {a.arch} H {a.hidden} params {nparam}, train {len(xtr)}, eval {len(xte)}", flush=True)


def evaluate(steps_list, n=None):
    model.eval()
    xs, ys = (xte[:n], yte[:n]) if n else (xte, yte)
    res = {}
    with torch.no_grad():
        for i in range(0, len(xs), 100):
            x = torch.tensor(xs[i:i + 100]); y = torch.tensor(ys[i:i + 100]).long()
            fx = feats(x); h = model.inp(fx); done = 0
            for steps in sorted(steps_list):
                for _ in range(steps - done):
                    h = model.step(h, fx)
                done = steps
                pred = torch.where(x > 0, x.long(), model.logits(h).argmax(-1) + 1)
                res[steps] = res.get(steps, 0) + (pred == y).all(1).sum().item()
    model.train()
    return {k: v / len(xs) for k, v in res.items()}


t0 = time.time(); it = 0; log = []; last_save = t0
deadline = t0 + 60 * a.minutes
while time.time() < deadline:
    frac = (time.time() - t0) / (deadline - t0)
    lr = a.lr * min(1.0, (it + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    for gp in opt.param_groups:
        gp["lr"] = lr
    ib = rng.integers(0, len(xtr), a.batch)
    xb, yb = augment(xtr[ib], ytr[ib])
    x = torch.tensor(xb); y = torch.tensor(yb).long() - 1
    blank = x == 0
    fx = feats(x); h = model.inp(fx); tot = 0.0
    for s in range(a.segs):
        h = h.detach()
        for _ in range(a.seg):
            h = model.step(h, fx)
        loss = F.cross_entropy(model.logits(h)[blank], y[blank])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    it += 1
    if it % 200 == 0:
        print(f"it {it} loss {tot / a.segs:.4f} lr {lr:.2e} {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.save and time.time() - last_save > 1800:
        torch.save(model.state_dict(), a.save); last_save = time.time()
    if it % 1000 == 0:
        r = evaluate([64], n=200)
        log.append({"it": it, "min": round((time.time() - t0) / 60, 1), "solve64_200": r[64]})
        print("eval", log[-1], flush=True)

if a.save:
    torch.save(model.state_dict(), a.save)
final = evaluate([int(s) for s in a.eval_steps.split(",")])


def evaluate_bok(K, sigma, steps):
    """best-of-K with several selectors in ONE pass. verifier = first chain whose grid passes the full Sudoku
    rule check (our original protocol). vote / conf / stable_conf use NO rule check (protocol closer to TRMP's
    lattice, which takes the first chain that reaches an all-singleton board). pass = oracle upper bound."""
    model.eval(); n = len(xte); cnt = dict(verifier=0, vote=0, conf=0, stable_conf=0, passk=0, chain0=0, wvote_conf4=0); DUMP = {k: [] for k in ('fk', 'conf', 'stable', 'found', 'y', 'conv', 'minp')}
    with torch.no_grad():
        for i in range(0, n, 50):
            x = torch.tensor(xte[i:i + 50]); y = torch.tensor(yte[i:i + 50]).long(); B = x.shape[0]
            xk = x.repeat_interleave(K, 0); fx = feats(xk); h = model.inp(fx)
            g = torch.Generator().manual_seed(99 + i)
            h = h + sigma * torch.randn(h.shape, generator=g) * (torch.arange(B * K) % K != 0).float().view(-1, 1, 1, 1)
            found = torch.zeros(B * K, dtype=torch.bool); best = torch.zeros(B * K, 81, dtype=torch.long)
            prev = None; stable = torch.zeros(B * K, dtype=torch.bool); conv = torch.zeros(B * K, dtype=torch.int16); chk = 0
            for st in range(steps):
                h = model.step(h, fx)
                if (st + 1) % 16 == 0:
                    lg = model.logits(h)
                    pred = torch.where(xk > 0, xk.long(), lg.argmax(-1) + 1)
                    v = valid(pred, xk) & ~found; best[v] = pred[v]; found |= v
                    chk += 1
                    if prev is not None:
                        conv[(pred != prev).any(1)] = chk
                    if st + 1 == steps:
                        pr = torch.softmax(lg.float(), -1).max(-1).values
                        conf = torch.where(xk > 0, torch.zeros_like(pr), pr.clamp_min(1e-9).log()).sum(1)
                        minp = torch.where(xk > 0, torch.ones_like(pr), pr).amin(1)
                        stable = (pred == prev).all(1) if prev is not None else stable
                        final = pred
                    prev = pred
            fv = found.view(B, K); first = fv.float().argmax(1)
            chosen = best.view(B, K, 81)[torch.arange(B), first]
            cnt["verifier"] += (fv.any(1) & (chosen == y).all(1)).sum().item()
            fk = final.view(B, K, 81); ok = (fk == y.view(B, 1, 81)).all(-1)
            cnt["passk"] += ok.any(1).sum().item(); cnt["chain0"] += ok[:, 0].sum().item()
            cf = conf.view(B, K); sb = stable.view(B, K)
            cnt["conf"] += ok[torch.arange(B), cf.argmax(1)].sum().item()
            cs = torch.where(sb, cf, cf - 1e9); cnt["stable_conf"] += ok[torch.arange(B), cs.argmax(1)].sum().item()
            for kk_, vv_ in (('fk', fk.numpy().astype(np.int8)), ('conf', cf.numpy()), ('stable', sb.numpy()), ('found', found.view(B, K).numpy()), ('y', y.numpy().astype(np.int8)), ('conv', conv.view(B, K).numpy()), ('minp', minp.view(B, K).numpy())):
                DUMP[kk_].append(vv_)
            for bi in range(B):
                grids = {}
                for kk in range(K):
                    t = tuple(fk[bi, kk].tolist()); grids[t] = grids.get(t, 0) + 1
                top = max(grids.items(), key=lambda kv: kv[1])[0]
                cnt["vote"] += int(list(top) == y[bi].tolist())
                wg = {}; cmax = float(cf[bi].max())
                for kk in range(K):
                    t = tuple(fk[bi, kk].tolist()); wg[t] = wg.get(t, 0.0) + math.exp((float(cf[bi, kk]) - cmax) / 4.0)
                topw = max(wg.items(), key=lambda kv: kv[1])[0]
                cnt["wvote_conf4"] += int(list(topw) == y[bi].tolist())
    np.savez_compressed(os.environ.get('DUMP', 'chains.npz'), **{k: np.concatenate(v) for k, v in DUMP.items()})
    return {k: v / n for k, v in cnt.items()}

if a.bok:
    K, sg, stp = a.bok.split(":")
    final[f"bok{K}"] = evaluate_bok(int(K), float(sg), int(stp))
out = {"args": vars(a), "params": nparam, "iters": it, "minutes": round((time.time() - t0) / 60, 1),
       "solve": final, "log": log}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print("FINAL", json.dumps({"arch": a.arch, "H": a.hidden, "params": nparam, "iters": it, "solve": final}), flush=True)
