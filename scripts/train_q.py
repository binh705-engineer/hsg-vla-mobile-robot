#!/usr/bin/env python3
"""Learn Q(features, action) from rollout values (gen_q_data.py): small MLP, 11 outputs, MSE on valid actions only.
Policy = argmax of predicted Q over valid actions. Saved as numpy (.npz), loaded by run_active.py with q:<path>.

  .venv_det/bin/python scripts/train_q.py results/q/data_r0.npz --out results/q/q_r0.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_policy(path):
    w = np.load(path)
    n = len([k for k in w.files if k.startswith("W")])
    Ws = [(w[f"W{i}"], w[f"b{i}"]) for i in range(n)]
    mu, sd = w["mu"], w["sd"]

    def q(f):
        f = f[: len(mu)]          # nets trained before features were appended keep working
        h = (f - mu) / sd
        for i, (W, b) in enumerate(Ws):
            h = h @ W + b
            if i < n - 1:
                h = np.maximum(h, 0)
        return h

    def pol(env):
        m = env.mask()
        return int(np.argmax(np.where(m, q(env.features()), -1e9)))

    pol.q = q
    return pol


def main():
    import torch
    import torch.nn as nn
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-features", default="")
    ap.add_argument("--init", default="", help="warm start from this net (.npz, same sizes); keeps its mu/sd")
    ap.add_argument("--advantage", action="store_true", help="regress Q minus its row mean over valid actions "
                    "(removes the state value shared by all options; argmax unchanged)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    D = [np.load(p) for p in a.data]
    F = np.concatenate([d["F"] for d in D]).astype(np.float32)
    M = np.concatenate([d["M"] for d in D]).astype(bool)
    Q = np.concatenate([d["Q"] for d in D]).astype(np.float32)
    if a.drop_features:
        for i in map(int, a.drop_features.split(",")):
            F[:, i] = 0.0
    V = M & np.isfinite(Q)
    Q = np.nan_to_num(Q)
    if a.advantage:
        Q = Q - ((Q * V).sum(1, keepdims=True) / np.maximum(V.sum(1, keepdims=True), 1))
        Q = Q * V
    mu, sd = F.mean(0), F.std(0) + 1e-6
    idx = rng.permutation(len(F))
    nv = len(F) // 10
    va, tr = idx[:nv], idx[nv:]
    X, Y, Vt = torch.tensor((F - mu) / sd), torch.tensor(Q), torch.tensor(V)
    net = nn.Sequential(nn.Linear(F.shape[1], a.hidden), nn.ReLU(), nn.Linear(a.hidden, a.hidden), nn.ReLU(),
                        nn.Linear(a.hidden, Q.shape[1]))
    if a.init:
        w0 = np.load(a.init)
        mu, sd = w0["mu"].astype(np.float32), w0["sd"].astype(np.float32)
        X = torch.tensor((F - mu) / sd)
        for i, l in enumerate(m for m in net if isinstance(m, nn.Linear)):
            l.weight.data = torch.tensor(w0[f"W{i}"].T.copy())
            l.bias.data = torch.tensor(w0[f"b{i}"].copy())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_state = -1.0, None

    def regret(idxs):
        with torch.no_grad():
            z = net(X[idxs]).masked_fill(~Vt[idxs], -1e9)
            pick = z.argmax(1)
            qt = Y[idxs].masked_fill(~Vt[idxs], -1e9)
            got = Y[idxs].gather(1, pick[:, None])[:, 0]
            return float((qt.max(1).values - got).mean()), float((pick == qt.argmax(1)).float().mean())

    for ep in range(a.epochs):
        net.train()
        for b in torch.split(torch.tensor(rng.permutation(tr)), 256):
            err = (net(X[b]) - Y[b]) ** 2 * Vt[b]
            loss = err.sum() / Vt[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        rg, acc = regret(torch.tensor(va))
        if best < 0 or rg < best:
            best, best_state = rg, {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"ep {ep} loss {loss.item():.4f} val regret {rg:.4f} argmax agreement {acc:.3f}", flush=True)
    net.load_state_dict(best_state)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    arrs = {"mu": mu, "sd": sd}
    for i, l in enumerate(lin):
        arrs[f"W{i}"] = l.weight.detach().numpy().T
        arrs[f"b{i}"] = l.bias.detach().numpy()
    np.savez(a.out, **arrs)
    meta = dict(data=a.data, decisions=int(len(F)), params=sum(p.numel() for p in net.parameters()),
                best_val_regret=round(best, 4), drop_features=a.drop_features, init=a.init)
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
