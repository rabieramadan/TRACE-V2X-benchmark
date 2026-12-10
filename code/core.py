"""Benchmark core: node table, split protocols, models. Scores are saved per job for analysis."""
from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn

sys.path.insert(0, os.environ.get("AMIN_DIR", str(Path(__file__).resolve().parent.parent / "amin_src")))
from amin.baselines_gnn import GNN  # noqa: E402
from amin.eval.metrics import best_f1_threshold, evaluate  # noqa: E402

FAMILIES = {
    "position": [1, 2, 3, 4], "speed": [5, 6, 7, 8], "behaviour": [9, 10],
    "replay_delay": [11, 12], "dos": [13, 14, 15], "sybil": [16, 17, 18, 19],
}
CACHE = Path(os.environ.get("TRACE_CACHE", str(Path(__file__).resolve().parent / "cache")))


# ------------------------------------------------------------------ data
def load(path):
    ds = torch.load(path, weights_only=False)
    return ds


def node_table(ds, name):
    f = CACHE / f"{name}_nodes.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    X, y, att, run, snap, loc, pseudo, win, split = [], [], [], [], [], [], [], [], []
    runs = sorted({s.run for s in ds.snapshots})
    rid = {r: i for i, r in enumerate(runs)}
    for si, s in enumerate(ds.snapshots):
        m = ((s.role == 0) & (s.y >= 0)).numpy()
        idx = np.where(m)[0]
        X.append(s.raw[idx]); y.append(s.y.numpy()[idx]); att.append(s.attack.numpy()[idx])
        run += [rid[s.run]] * len(idx); snap += [si] * len(idx); loc.append(idx)
        pseudo += [str(s.keys[i][2]) for i in idx]; win += [s.win] * len(idx); split += [s.split] * len(idx)
    T = dict(X=np.nan_to_num(np.concatenate(X)).astype(np.float32), y=np.concatenate(y), attack=np.concatenate(att),
             run=np.array(run), snap=np.array(snap), loc=np.concatenate(loc), pseudo=np.array(pseudo),
             win=np.array(win), split=np.array(split), runs=np.array(runs))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, **T)
    return T


def graph_feats(ds, T, name):
    """Hand-made graph context for tree models: per sender, mean/max of the edge features over
    its receivers, and mean/max of the node features of the other senders heard by the same
    receivers (2-hop), plus the 2-hop degree."""
    f = CACHE / f"{name}_gfeats.npy"
    if f.exists():
        return np.load(f)
    d, de = T["X"].shape[1], ds.snapshots[0].edge_attr.shape[1]
    out = np.zeros((len(T["y"]), 2 * de + 2 * d + 1), np.float32)
    order = np.argsort(T["snap"], kind="stable")
    bounds = np.searchsorted(T["snap"][order], np.arange(len(ds.snapshots) + 1))
    for si, s in enumerate(ds.snapshots):
        rows = order[bounds[si]:bounds[si + 1]]
        if len(rows) == 0:
            continue
        n_src = int((s.role == 0).sum())
        n = len(s.gid)
        ei = s.edge_index.numpy()
        ea = s.edge_attr.numpy()
        xr = np.nan_to_num(s.raw[:n_src])
        A = sp.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n))[:n_src]
        A.data[:] = 1
        deg = np.asarray(A.sum(1)).ravel()
        # edge aggregates
        emean = np.zeros((n_src, de)); emax = np.zeros((n_src, de))
        if ei.shape[1]:
            np.add.at(emean, ei[0], ea)
            emean /= np.maximum(np.bincount(ei[0], minlength=n_src)[:n_src, None], 1)
            emax[:] = -np.inf
            np.maximum.at(emax, ei[0], ea)
            emax[~np.isfinite(emax)] = 0
        S = (A @ A.T).tocsr()
        S.setdiag(0); S.eliminate_zeros(); S.data[:] = 1
        k = np.asarray(S.sum(1)).ravel()
        nmean = (S @ xr) / np.maximum(k[:, None], 1)
        nmax = np.zeros_like(xr)
        Sc = S.tocoo()
        if Sc.nnz:
            nmax[:] = -np.inf
            np.maximum.at(nmax, Sc.row, xr[Sc.col])
            nmax[~np.isfinite(nmax)] = 0
        loc = T["loc"][rows]
        out[rows] = np.concatenate([emean[loc], emax[loc], nmean[loc], nmax[loc], k[loc, None]], 1)
    np.save(f, out)
    return out


def family_of(code):
    for k, v in FAMILIES.items():
        if code in v:
            return k
    return None


def run_attack(T):
    """attack code of each run (the non-zero label it contains)."""
    ra = {}
    for r in np.unique(T["run"]):
        a = T["attack"][(T["run"] == r) & (T["attack"] > 0)]
        ra[int(r)] = int(np.bincount(a).argmax()) if len(a) else 0
    return ra


def hour_of(runname):
    return 14 if runname.split("/")[1].startswith("VeReMi_50400") else 15


# ------------------------------------------------------------------ protocols
def make_split(T, protocol, seed):
    n = len(T["y"])
    rng = np.random.default_rng(1000 + seed)
    s = np.empty(n, dtype=object)
    if protocol in ("chrono", "given"):
        return T["split"].astype(object)
    if protocol == "random":
        u = rng.random(n)
        s[:] = np.where(u < 0.6, "train", np.where(u < 0.8, "val", "test"))
        return s
    if protocol == "pseudo":
        key = np.char.add(T["run"].astype(str), np.char.add("|", T["pseudo"].astype(str)))
        uk, inv = np.unique(key, return_inverse=True)
        u = rng.random(len(uk))[inv]
        s[:] = np.where(u < 0.6, "train", np.where(u < 0.8, "val", "test"))
        return s
    if protocol == "hour" or protocol.startswith("lofo:"):
        hours = np.array([hour_of(r) for r in T["runs"]])[T["run"]]
        s[:] = "test"
        tr = hours == 14
        # validation = last 25 % of windows of each hour-14 run (time-ordered, no shuffling)
        for r in np.unique(T["run"][tr]):
            m = T["run"] == r
            w = T["win"][m]
            cut = np.quantile(np.unique(w), 0.75)
            s[np.where(m)[0]] = np.where(w <= cut, "train", "val")
        if protocol.startswith("lofo:"):
            fam = FAMILIES[protocol.split(":")[1]]
            ra = run_attack(T)
            held = np.array([ra[int(r)] in fam for r in T["run"]])
            s[tr & held] = "drop"           # held-out family never seen in training/validation
            s[(~tr) & (~held)] = "drop"     # test = hour-15 runs of the held-out family only
        return s
    raise ValueError(protocol)


# ------------------------------------------------------------------ models
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.ReLU(),
                               nn.Linear(128, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


def fit_mlp(Xtr, ytr, Xv, yv, seed, epochs=40, bs=1024, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    Xt, Xvv, yt = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xtr, Xv, ytr))
    pw = torch.tensor((ytr == 0).sum() / max(1, (ytr == 1).sum()), dtype=torch.float32)
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        m.train()
        o = rng.permutation(len(Xt))
        for i in range(0, len(o), bs):
            j = o[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(m(Xt[j]), yt[j], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            ap = average_precision_score(yv, torch.sigmoid(m(Xvv)).numpy())
        if ap > best:
            best, state, bad = ap, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    m.load_state_dict(state); m.eval()
    return m, ep + 1


def gnn_run(ds, T, split, kind, seed, Xs, epochs=20, bs=64, lr=1e-3, patience=4):
    """GraphSAGE/GAT on the window graphs with node-level split masks (transductive within a window)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    nsn = len(ds.snapshots)
    lab = [dict() for _ in range(nsn)]  # snapshot -> (local idx array, global row array)
    order = np.argsort(T["snap"], kind="stable")
    bounds = np.searchsorted(T["snap"][order], np.arange(nsn + 1))
    xs, masks = [], {k: [] for k in ("train", "val", "test")}
    for si, s in enumerate(ds.snapshots):
        rows = order[bounds[si]:bounds[si + 1]]
        x = torch.zeros(len(s.gid), Xs.shape[1])
        x[T["loc"][rows]] = torch.from_numpy(Xs[rows])
        xs.append(x)
        lab[si] = (T["loc"][rows], rows)
    yfull = torch.from_numpy(T["y"]).float()
    tr_snaps = [si for si in range(nsn) if (split[lab[si][1]] == "train").any()]
    ev_snaps = [si for si in range(nsn) if np.isin(split[lab[si][1]], ["val", "test"]).any()]

    def batch(ids):
        X, EI, EA, L, R, off = [], [], [], [], [], 0
        for si in ids:
            s = ds.snapshots[si]
            X.append(xs[si])
            ei = s.edge_index + off
            EI += [ei, ei.flip(0)]
            ea = s.edge_attr if s.edge_attr.shape[1] else torch.zeros(ei.shape[1], 1)
            EA += [ea, ea]
            L.append(torch.from_numpy(lab[si][0]) + off); R.append(lab[si][1])
            off += len(s.gid)
        return torch.cat(X), torch.cat(EI, 1), torch.cat(EA), torch.cat(L), np.concatenate(R)

    e_dim = max(1, ds.snapshots[0].edge_attr.shape[1])
    model = GNN(kind, Xs.shape[1], e_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    ytr = T["y"][split == "train"]
    pw = torch.tensor((ytr == 0).sum() / max(1, (ytr == 1).sum()), dtype=torch.float32)
    trmask = torch.from_numpy(split == "train")

    @torch.no_grad()
    def predict():
        model.eval()
        p = np.full(len(T["y"]), np.nan, np.float32)
        for i in range(0, len(ev_snaps), 256):
            x, ei, ea, L, R = batch(ev_snaps[i:i + 256])
            p[R] = torch.sigmoid(model(x, ei, ea)[L]).numpy()
        return p

    best, state, bad = -1, None, 0
    vm = split == "val"
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        o = rng.permutation(len(tr_snaps))
        for i in range(0, len(o), bs):
            x, ei, ea, L, R = batch([tr_snaps[j] for j in o[i:i + bs]])
            m = trmask[R]
            if m.sum() == 0:
                continue
            loss = F.binary_cross_entropy_with_logits(model(x, ei, ea)[L][m], yfull[R][m], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        p = predict()
        ap = average_precision_score(T["y"][vm], p[vm])
        if ap > best:
            best, state, bad = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    train_s = time.time() - t0
    model.load_state_dict(state)
    t1 = time.time()
    p = predict()
    inf_s = time.time() - t1
    nparam = sum(q.numel() for q in model.parameters())
    n_ev = int(np.isin(split, ["val", "test"]).sum())
    return p, {"train_s": train_s, "epochs": ep + 1, "infer_us_per_node": 1e6 * inf_s / max(1, n_ev),
               "params": nparam}


def standardize(X, trm):
    mu, sd = X[trm].mean(0), X[trm].std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32)


def run_job(ds, T, name, protocol, model, seed, out_dir, G=None, feat_idx=None):
    split = make_split(T, protocol, seed)
    X = T["X"] if feat_idx is None else T["X"][:, feat_idx]
    if model == "lgbm_g":
        X = np.concatenate([X, G], 1)
    tr, va, te = split == "train", split == "val", split == "test"
    y = T["y"]
    info = {}
    if model in ("lgbm", "lgbm_g"):
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=10,
                                 colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                                 random_state=seed, n_jobs=1, verbose=-1)
        t0 = time.time()
        clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="average_precision",
                callbacks=[lgb.early_stopping(100, verbose=False)])
        info["train_s"] = time.time() - t0
        ev = va | te
        t1 = time.time()
        p = np.full(len(y), np.nan, np.float32)
        p[ev] = clf.predict_proba(X[ev])[:, 1]
        info["infer_us_per_node"] = 1e6 * (time.time() - t1) / ev.sum()
        info["trees"] = int(clf.booster_.num_trees())
        info["params"] = int(sum(t["num_leaves"] * 2 - 1 for t in clf.booster_.dump_model()["tree_info"]))
    elif model == "logreg":
        from sklearn.linear_model import LogisticRegression
        Xs = standardize(X, tr)
        clf = LogisticRegression(max_iter=2000)
        t0 = time.time(); clf.fit(Xs[tr], y[tr]); info["train_s"] = time.time() - t0
        ev = va | te
        t1 = time.time()
        p = np.full(len(y), np.nan, np.float32)
        p[ev] = clf.predict_proba(Xs[ev])[:, 1]
        info["infer_us_per_node"] = 1e6 * (time.time() - t1) / ev.sum()
        info["params"] = int(X.shape[1] + 1)
    elif model == "mlp":
        Xs = standardize(X, tr)
        t0 = time.time()
        m, ep = fit_mlp(Xs[tr], y[tr], Xs[va], y[va], seed)
        info["train_s"] = time.time() - t0; info["epochs"] = ep
        ev = va | te
        t1 = time.time()
        with torch.no_grad():
            p = np.full(len(y), np.nan, np.float32)
            p[ev] = torch.sigmoid(m(torch.tensor(Xs[ev]))).numpy()
        info["infer_us_per_node"] = 1e6 * (time.time() - t1) / ev.sum()
        info["params"] = sum(q.numel() for q in m.parameters())
    elif model in ("sage", "gat"):
        Xs = standardize(X, tr)
        p, info = gnn_run(ds, T, split, model, seed, Xs)
    else:
        raise ValueError(model)
    thr = best_f1_threshold(y[va], p[va])
    res = {"name": name, "protocol": protocol, "model": model, "seed": seed, "info": info,
           "test": evaluate(y[te], p[te], thr), "n_train": int(tr.sum())}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    tag = f"{name}__{protocol.replace(':', '-')}__{model}__{seed}"
    np.savez_compressed(out / f"{tag}.npz", p_val=p[va], y_val=y[va], a_val=T["attack"][va], r_val=T["run"][va],
                        p_test=p[te], y_test=y[te], a_test=T["attack"][te], r_test=T["run"][te], thr=thr)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--jobs", nargs="+", required=True, help="protocol,model,seed")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    ap.add_argument("--feats", default=None, help="factor names joined by + (feature-family study)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    ds = load(a.data)
    T = node_table(ds, a.name)
    G = None
    feat_idx = None
    if a.feats:
        feat_idx = sorted(i for f in a.feats.split("+") for i in ds.node_slices[f])
    for j in a.jobs:
        pr, mo, se = j.split(",")
        if mo == "lgbm_g" and G is None:
            G = graph_feats(ds, T, a.name)
        nm = a.name if not a.feats else f"{a.name}-{a.feats}"
        r = run_job(ds, T, nm, pr, mo, int(se), a.out, G, feat_idx)
        import resource; print("maxrss_MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
        print(json.dumps({k: r[k] for k in ("protocol", "model", "seed")}), {k: round(v, 4) for k, v in r["test"].items() if isinstance(v, float)}, {k: round(v, 2) if isinstance(v, float) else v for k, v in r["info"].items()}, flush=True)
