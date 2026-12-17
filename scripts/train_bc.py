#!/usr/bin/env python3
"""Behaviour cloning of the oracle expert: small MLP over the abstract features (active_env.FEATURES), masked softmax
over the 9 actions. Trains with torch (.venv_det); the saved model is plain numpy (.npz) so the environment code
runs without torch.

  .venv_det/bin/python scripts/train_bc.py results/bc/data_r0.npz --out results/bc/bc_r0.npz
Policy use: run_active.py --policies bc:results/bc/bc_r0.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_policy(path):
    w = np.load(path)
    Ws = [(w[f"W{i}"], w[f"b{i}"]) for i in range(len([k for k in w.files if k.startswith("W")]))]
    mu, sd = w["mu"], w["sd"]

    def logits(f):
        h = (f - mu) / sd
        for i, (W, b) in enumerate(Ws):
            h = h @ W + b
            if i < len(Ws) - 1:
                h = np.maximum(h, 0)
        return h

    def pol(env):
        m = env.mask()
        z = logits(env.features())
        z = np.where(m, z, -1e9)
        return int(np.argmax(z))

    pol.logits = logits
    return pol


def main():
    import torch
    import torch.nn as nn
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-features", default="", help="comma list of feature indices to zero (ablation)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    D = [np.load(p) for p in a.data]
    F = np.concatenate([d["F"] for d in D]).astype(np.float32)
    M = np.concatenate([d["M"] for d in D]).astype(bool)
    A = np.concatenate([d["A"] for d in D]).astype(np.int64)
    if a.drop_features:
        for i in map(int, a.drop_features.split(",")):
            F[:, i] = 0.0
    # only decisions with a real choice teach anything
    keep = M.sum(1) > 1
    F, M, A = F[keep], M[keep], A[keep]
    mu, sd = F.mean(0), F.std(0) + 1e-6
    idx = rng.permutation(len(F))
    nv = len(F) // 10
    va, tr = idx[:nv], idx[nv:]
    cnt = np.bincount(A[tr], minlength=M.shape[1]).astype(np.float32)
    wts = torch.tensor(np.where(cnt > 0, (cnt.sum() / (cnt + 1)) ** 0.5, 0.0), dtype=torch.float32)
    X = torch.tensor((F - mu) / sd)
    Mk = torch.tensor(M)
    Y = torch.tensor(A)
    net = nn.Sequential(nn.Linear(F.shape[1], a.hidden), nn.ReLU(), nn.Linear(a.hidden, a.hidden), nn.ReLU(),
                        nn.Linear(a.hidden, M.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.CrossEntropyLoss(weight=wts)
    best, best_state = -1, None
    for ep in range(a.epochs):
        net.train()
        for b in torch.split(torch.tensor(rng.permutation(tr)), 256):
            z = net(X[b]).masked_fill(~Mk[b], -1e9)
            loss = lossf(z, Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            z = net(X[va]).masked_fill(~Mk[va], -1e9)
            pred = z.argmax(1)
            acc = (pred == Y[va]).float().mean().item()
            # balanced accuracy over actions present in validation
            bal = np.mean([(pred[Y[va] == c] == c).float().mean().item() for c in torch.unique(Y[va])])
        if bal > best:
            best, best_state = bal, {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"ep {ep} loss {loss.item():.3f} val acc {acc:.3f} balanced {bal:.3f}", flush=True)
    net.load_state_dict(best_state)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    arrs = {"mu": mu, "sd": sd}
    for i, l in enumerate(lin):
        arrs[f"W{i}"] = l.weight.detach().numpy().T
        arrs[f"b{i}"] = l.bias.detach().numpy()
    np.savez(a.out, **arrs)
    n_par = sum(p.numel() for p in net.parameters())
    meta = dict(data=a.data, decisions=int(len(F)), params=n_par, best_val_balanced_acc=round(best, 3),
                action_counts=cnt.astype(int).tolist(), drop_features=a.drop_features)
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
