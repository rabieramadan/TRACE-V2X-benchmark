"""TRACE on the multi-city simulations (Luxembourg, Monaco, Bologna, Cologne, ...).

Reuses core.py unchanged for the node table, graph-context features and the six detectors,
and adds the protocols that the city data allows:

  chrono        the AMIN split of each run: first 60 % of windows train, next 20 % val, last 20 % test
  random        node-windows at random (0.6/0.2/0.2), as in core.py
  pseudo        (run, pseudonym) pairs at random, as in core.py
  xcity:<c>     train on every other city (per run: first 75 % of windows train, last 25 % val),
                test on all windows of city <c>, which is never seen in training or validation
  lofo:<fam>    pooled cities; train/val = chrono train/val windows of the runs whose attack is not
                in family <fam>; test = chrono test windows of the runs of <fam> only

One job = (protocol, model, seed); results go to --out as <name>__<protocol>__<model>__<seed>.json/.npz.
"""
from __future__ import annotations

import argparse
import json
import os, sys
from copy import copy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import core  # noqa: E402

CITY_OF_RUN: np.ndarray | None = None


def load_cities(paths: dict[str, str]):
    """Concatenate the window graphs of several cities; run names become '<city>/<run>'."""
    base = None
    snaps = []
    for city, p in paths.items():
        ds = core.load(p)
        if base is None:
            base = ds
        for s in ds.snapshots:
            s = copy(s)
            s.run = f"{city}/{s.run}"
            snaps.append(s)
    out = copy(base)
    out.snapshots = snaps
    return out


_orig_split = core.make_split


def make_split(T, protocol, seed):
    city = np.array([str(r).split("/")[0] for r in T["runs"]])[T["run"]]
    if protocol.startswith("xcity:"):
        held = protocol.split(":")[1]
        s = np.empty(len(T["y"]), dtype=object)
        s[city == held] = "test"
        for r in np.unique(T["run"][city != held]):
            m = T["run"] == r
            w = T["win"][m]
            cut = np.quantile(np.unique(w), 0.75)
            s[np.where(m)[0]] = np.where(w <= cut, "train", "val")
        return s
    if protocol.startswith("lofo:"):
        fam = core.FAMILIES[protocol.split(":")[1]]
        ra = core.run_attack(T)
        held = np.array([ra[int(r)] in fam for r in T["run"]])
        s = T["split"].astype(object).copy()
        s[held & (s != "test")] = "drop"
        s[(~held) & (s == "test")] = "drop"
        return s
    if protocol.startswith("city:"):  # chrono split restricted to one city of a pooled table
        c = protocol.split(":")[1]
        s = T["split"].astype(object).copy()
        s[city != c] = "drop"
        return s
    return _orig_split(T, protocol, seed)


core.make_split = make_split

# ---------------------------------------------------------------- per-city normalization
# Variants <model>_cn standardize every feature with the mean and standard deviation of its own
# city: for training cities, from their training windows; for the held-out city, from all of its
# windows without labels (unsupervised adaptation to the new city's traffic and radio environment).
_orig_std = core.standardize
_orig_run_job = core.run_job
CITY = None


def standardize_city(X, trm):
    out = np.empty_like(X, dtype=np.float32)
    for c in np.unique(CITY):
        m = CITY == c
        ref = m & trm if (m & trm).any() else m
        mu, sd = X[ref].mean(0), X[ref].std(0) + 1e-6
        out[m] = (X[m] - mu) / sd
    return out


RADIO = list(range(23, 37))  # v3 node_slices["radio"]
RADIO_LEVEL = [29, 30, 32, 33, 34]  # rssi_mean, rssi_std, snr_mean, snr_std, rx_cbr_mean


def window_center(T):
    """radio features relative to the other senders heard in the same window (RSU-local, label-free)."""
    X = T["X"].copy()
    snap = T["snap"]
    R = X[:, RADIO].astype(np.float64)
    cnt = np.bincount(snap)
    mu = np.zeros((cnt.size, len(RADIO)))
    np.add.at(mu, snap, R)
    mu /= np.maximum(cnt, 1)[:, None]
    X[:, RADIO] = (R - mu[snap]).astype(np.float32)
    return dict(T, X=X)


def run_job(ds, T, name, protocol, model, seed, out_dir, G=None, feat_idx=None):
    global CITY
    if model.endswith("_rl"):  # drop the absolute radio levels (received power, SNR, channel load)
        keep = [i for i in range(T["X"].shape[1]) if i not in RADIO_LEVEL]
        return _orig_run_job(ds, T, name + "-rl", protocol, model[:-3], seed, out_dir, G, keep)
    if model.endswith("_wn"):
        return _orig_run_job(ds, window_center(T), name + "-wn", protocol, model[:-3], seed, out_dir, G, feat_idx)
    if not model.endswith("_cn"):
        return _orig_run_job(ds, T, name, protocol, model, seed, out_dir, G, feat_idx)
    CITY = np.array([str(r).split("/")[0] for r in T["runs"]])[T["run"]]
    base = model[:-3]
    core.standardize = standardize_city
    try:
        r = _orig_run_job(ds, T, name + "-cn", protocol, base, seed, out_dir, G, feat_idx)
    finally:
        core.standardize = _orig_std
    return r


core.run_job = run_job


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="city=path.pt ...")
    ap.add_argument("--name", required=True)
    ap.add_argument("--jobs", nargs="+", required=True, help="protocol,model,seed")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "runs"))
    ap.add_argument("--cache", default=str(Path(__file__).resolve().parent.parent / "cache"))
    ap.add_argument("--feats", default=None, help="factor names joined by + (feature-family study)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    nm = a.name if not a.feats else f"{a.name}-{a.feats}"

    def _tag(j):
        pr, mo, se = j.split(",")
        suf = mo[-3:] if mo[-3:] in ("_cn", "_wn", "_rl") else ""
        n2 = nm + suf.replace("_", "-")
        return Path(a.out) / f"{n2}__{pr.replace(':', '-')}__{mo[:-3] if suf else mo}__{se}.json"
    a.jobs = [j for j in a.jobs if not _tag(j).exists()]
    if not a.jobs:
        sys.exit(0)
    core.CACHE = Path(a.cache)
    paths = dict(x.split("=", 1) for x in a.data)
    need_ds = any(j.split(",")[1].replace("_cn", "").replace("_wn", "").replace("_rl", "") in ("sage", "gat") for j in a.jobs) or not (
        Path(a.cache) / f"{a.name}_nodes.npz").exists() or not (Path(a.cache) / f"{a.name}_gfeats.npy").exists()
    ds = load_cities(paths) if need_ds else None
    T = core.node_table(ds, a.name)
    G = None
    for j in a.jobs:
        pr, mo, se = j.split(",")
        if mo == "lgbm_g" and G is None:
            G = core.graph_feats(ds, T, a.name)
        feat_idx = None
        if a.feats:
            import torch as _t
            ns = _t.load(list(paths.values())[0], weights_only=False).node_slices if ds is None else ds.node_slices
            feat_idx = sorted(i for f in a.feats.split("+") for i in ns[f])
        r = core.run_job(ds, T, nm, pr, mo, int(se), a.out, G, feat_idx)
        print(json.dumps({k: r[k] for k in ("protocol", "model", "seed")}),
              {k: round(v, 4) for k, v in r["test"].items() if isinstance(v, float)},
              {k: round(v, 2) if isinstance(v, float) else v for k, v in r["info"].items()}, flush=True)
