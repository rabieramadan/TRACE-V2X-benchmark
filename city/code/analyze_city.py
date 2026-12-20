"""Tables for TRACE on the multi-city simulations (reads out_city/, writes results_city/)."""
import json
import os, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A  # noqa: E402
import core  # noqa: E402
from amin.eval.metrics import tpr_at_fpr  # noqa: E402

OUT = Path(os.environ.get("TRACE_CITY_OUT", str(Path(__file__).resolve().parent.parent / "runs")))
RES = (Path(__file__).resolve().parent.parent / "results"); RES.mkdir(exist_ok=True)
A.OUT = OUT
CITIES = ["luxembourg", "monaco", "bologna", "cologne"]
ALL = CITIES + ["muscat"]


def nm3(c):
    return "c5" if c == "muscat" else "c3"


def nm2(c):
    return "c6" if c == "muscat" else "c2"
CN = {"luxembourg": "Luxembourg", "monaco": "Monaco", "bologna": "Bologna", "cologne": "Cologne"}
MODELS = A.MODELS
NAMES = A.NAMES
MET = ("F1", "AUROC", "AUPRC", "TPR@1%FPR")


def macro(z):
    y, p, a = z["y_test"], z["p_test"], z["a_test"]
    thr = np.quantile(p[y == 0], 0.99)
    per = {NAMES[int(c)]: float((p[a == c] >= thr).mean()) for c in sorted(set(a[y == 1].tolist()))}
    return float(np.mean(list(per.values()))), per


def block(S):
    vals = {k: [S[s][0]["test"][k] for s in S] for k in MET}
    mac = [macro(S[s][1])[0] for s in S]
    return {k: [float(np.mean(v)), float(np.std(v))] for k, v in vals.items()} | {
        "macro_TPR": [float(np.mean(mac)), float(np.std(mac))], "n_seeds": len(S)}


def row(name, b):
    return f"| {name} | " + " | ".join(f"{b[k][0]:.3f} ± {b[k][1]:.3f}" for k in MET + ("macro_TPR",)) + f" | {b['n_seeds']} |"


def leakage():
    T = np.load(core.CACHE / "c3_nodes.npz", allow_pickle=True) if (core.CACHE / "c3_nodes.npz").exists() else None
    if T is None:
        return {}
    T = {k: T[k] for k in T.files}
    import city_bench as CB
    out, sizes = {}, {}
    key = np.char.add(T["run"].astype(str), np.char.add("|", T["pseudo"].astype(str)))
    for pr in ["random", "pseudo", "chrono"] + [f"city:{c}" for c in CITIES] + [f"xcity:{c}" for c in CITIES]:
        s = CB.make_split(T, pr, 0)
        tr = set(key[s == "train"]); te = s == "test"
        out[pr] = float(np.mean([k in tr for k in key[te]]))
        sizes[pr] = {sp: [int((s == sp).sum()), float(T["y"][s == sp].mean())] for sp in ("train", "val", "test")}
    return {"seen_pseudonym_share": out, "sizes": sizes}


def best_thr_fast(y, p, pi):
    """threshold on validation scores that maximizes F1 at attacker share pi (same candidates as analyze.py)."""
    cand = np.unique(np.quantile(p, np.linspace(0.005, 0.9995, 400)))
    ps, pn = np.sort(p[y == 1]), np.sort(p[y == 0])
    tpr = 1 - np.searchsorted(ps, cand, side="left") / len(ps)
    fpr = 1 - np.searchsorted(pn, cand, side="left") / len(pn)
    prec = tpr * pi / np.maximum(tpr * pi + fpr * (1 - pi), 1e-12)
    f1 = 2 * prec * tpr / np.maximum(prec + tpr, 1e-12)
    return cand[int(np.argmax(f1))]


def main():
    R = A.load_all()
    md, S_ = [], {}

    lk = leakage(); S_["leakage"] = lk
    if lk:
        md.append("## Split sizes (node-windows, malicious share) and share of test node-windows whose pseudonym is in training\n")
        md.append("| Protocol | train | val | test | seen pseudonym |\n|---|---|---|---|---|")
        for pr, z in lk["sizes"].items():
            md.append(f"| {pr} | " + " | ".join(f"{z[s][0]:,} ({100*z[s][1]:.1f}%)" for s in ("train", "val", "test")) + f" | {100*lk['seen_pseudonym_share'][pr]:.1f}% |")

    # per city, v3
    md.append("\n## T1 Per city (chronological split inside each run, v3 features)\n")
    md.append("| City / model | F1 | AUROC | AUPRC | TPR@1%FPR | macro TPR | seeds |\n|---|---|---|---|---|---|---|")
    t1 = defaultdict(dict)
    for c in ALL:
        for m in MODELS:
            S = R.get((nm3(c), f"city:{c}", m))
            if S:
                t1[c][m] = block(S); md.append(row(f"{c} {m}", t1[c][m]))
    S_["per_city"] = t1

    # pooled protocols
    md.append("\n## T2 Pooled four cities, split protocols (v3)\n")
    md.append("| Protocol / model | F1 | AUROC | AUPRC | TPR@1%FPR | macro TPR | seeds |\n|---|---|---|---|---|---|---|")
    t2 = defaultdict(dict)
    for pr in ["random", "pseudo", "chrono"]:
        for m in MODELS:
            S = R.get(("c3", pr, m))
            if S:
                t2[pr][m] = block(S); md.append(row(f"{pr} {m}", t2[pr][m]))
    S_["protocols"] = t2

    # cross-city
    md.append("\n## T3 Cross-city (train three cities, test the fourth, v3)\n")
    md.append("| Held-out / model | F1 | AUROC | AUPRC | TPR@1%FPR | macro TPR | seeds | ΔF1 vs in-city | ΔTPR vs in-city |\n|---|---|---|---|---|---|---|---|---|")
    t3 = defaultdict(dict)
    for c in ALL:
        for m in MODELS:
            S = R.get((nm3(c), f"xcity:{c}", m))
            if S:
                b = block(S)
                ic = t1.get(c, {}).get(m)
                if ic:
                    b["dF1"] = b["F1"][0] - ic["F1"][0]; b["dTPR"] = b["TPR@1%FPR"][0] - ic["TPR@1%FPR"][0]
                t3[c][m] = b
                md.append(row(f"{c} {m}", b)[:-1] + (f" {b.get('dF1', float('nan')):+.3f} | {b.get('dTPR', float('nan')):+.3f} |"))
    # mean over held-out cities
    md.append("\n### Mean over the four held-out cities\n\n| Model | F1 | AUROC | TPR@1%FPR | macro TPR | worst-city F1 |\n|---|---|---|---|---|---|")
    t3m = {}
    for m in MODELS:
        bs = [t3[c][m] for c in CITIES if m in t3.get(c, {})]
        if len(bs) == 4:
            t3m[m] = {k: float(np.mean([b[k][0] for b in bs])) for k in MET + ("macro_TPR",)} | {
                "worst_F1": float(min(b["F1"][0] for b in bs)), "worst_city": CITIES[int(np.argmin([b["F1"][0] for b in bs]))]}
            md.append(f"| {m} | {t3m[m]['F1']:.3f} | {t3m[m]['AUROC']:.3f} | {t3m[m]['TPR@1%FPR']:.3f} | {t3m[m]['macro_TPR']:.3f} | {t3m[m]['worst_F1']:.3f} ({t3m[m]['worst_city']}) |")
    S_["cross_city"] = t3; S_["cross_city_mean"] = t3m

    # per-attack in cross-city (mean over cities and seeds)
    md.append("\n## T4 Per-attack TPR at 1% FPR, cross-city (mean over held-out cities and seeds)\n")
    t4 = defaultdict(lambda: defaultdict(list))
    for c in CITIES:
        for m in MODELS:
            S = R.get(("c3", f"xcity:{c}", m), {})
            for s in S:
                for k, v in macro(S[s][1])[1].items():
                    t4[m][k].append(v)
    t4 = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in t4.items()}
    if t4:
        ms_ = [m for m in MODELS if m in t4]
        atks = [NAMES[i] for i in range(1, 20) if NAMES[i] in t4[ms_[0]]]
        md.append("| Attack | " + " | ".join(ms_) + " |\n|---|" + "---|" * len(ms_))
        for at in atks:
            md.append(f"| {at} | " + " | ".join(f"{t4[m].get(at, float('nan')):.3f}" for m in ms_) + " |")
    S_["per_attack_cross_city"] = t4

    # prevalence on cross-city
    md.append("\n## T5 Attacker share re-weighted, cross-city test (mean over cities and seeds)\n")
    md.append("| Model | π | precision (native thr) | F1 (native thr) | F1 (re-tuned) | false alarms / benign vehicle-hour |\n|---|---|---|---|---|---|")
    t5 = defaultdict(dict)
    for m in MODELS:
        Z = [R[("c3", f"xcity:{c}", m)][s][1] for c in CITIES if ("c3", f"xcity:{c}", m) in R for s in R[("c3", f"xcity:{c}", m)]]
        if not Z:
            continue
        native = float(np.mean([z["y_test"].mean() for z in Z]))
        for pi in [native, 0.2, 0.1, 0.05, 0.01]:
            acc = defaultdict(list)
            for z in Z:
                w = A.weighted_metrics(z["y_test"], z["p_test"], float(z["thr"]), pi)
                w2 = A.weighted_metrics(z["y_test"], z["p_test"], best_thr_fast(z["y_val"], z["p_val"], pi), pi)
                for k, v in w.items():
                    acc[k].append(v)
                acc["F1_retuned"].append(w2["F1"])
            key = "native" if pi == native else f"{pi:.2f}"
            t5[m][key] = {k: float(np.mean(v)) for k, v in acc.items()} | {"pi": pi}
            md.append(f"| {m} | {pi:.3f} | {np.mean(acc['precision']):.3f} | {np.mean(acc['F1']):.3f} | {np.mean(acc['F1_retuned']):.3f} | {np.mean(acc['false_alarms_per_benign_vehicle_hour']):.2f} |")
    S_["prevalence_cross_city"] = t5

    # LOFO
    md.append("\n## T6 Held-out attack family (pooled cities; seen = pooled chronological model on the same test windows)\n")
    md.append("| Family | Model | AUROC unseen | TPR unseen | AUROC seen | TPR seen | ΔTPR |\n|---|---|---|---|---|---|---|")
    t6 = defaultdict(dict)
    for fam, codes in core.FAMILIES.items():
        for m in MODELS:
            S = R.get(("c3", f"lofo:{fam}", m)); H = R.get(("c3", "chrono", m), {})
            if not S:
                continue
            au = [S[s][0]["test"]["AUROC"] for s in S]; tp = [S[s][0]["test"]["TPR@1%FPR"] for s in S]
            aus, tps = [], []
            for s in H:
                z = H[s][1]
                runs_fam = np.unique(z["r_test"][np.isin(z["a_test"], codes)])
                sel = np.isin(z["r_test"], runs_fam)
                aus.append(roc_auc_score(z["y_test"][sel], z["p_test"][sel])); tps.append(tpr_at_fpr(z["y_test"][sel], z["p_test"][sel]))
            t6[fam][m] = dict(AUROC_unseen=float(np.mean(au)), TPR_unseen=float(np.mean(tp)),
                              AUROC_seen=float(np.mean(aus)) if aus else None, TPR_seen=float(np.mean(tps)) if tps else None)
            if aus:
                md.append(f"| {fam} | {m} | {np.mean(au):.3f} | {np.mean(tp):.3f} | {np.mean(aus):.3f} | {np.mean(tps):.3f} | {np.mean(tp)-np.mean(tps):+.3f} |")
    S_["lofo"] = t6

    # bootstrap over runs, cross-city pooled over the four held-out cities
    md.append("\n## T7 Paired run-level bootstrap, cross-city (80 test runs, seed-averaged scores), Δ = A − B\n")
    md.append("| A | B | ΔF1 [95% CI] | ΔAUROC [95% CI] | ΔTPR@1%FPR [95% CI] |\n|---|---|---|---|---|")

    def pooled(m):
        ys, ps, rs, ts = [], [], [], []
        for ci, c in enumerate(CITIES):
            S = R.get(("c3", f"xcity:{c}", m))
            if not S:
                return None
            z0 = S[min(S)][1]
            ys.append(z0["y_test"]); rs.append(z0["r_test"] + 1000 * ci)
            ps.append(np.mean([S[s][1]["p_test"] for s in S], 0))
            ts.append(np.full(len(z0["y_test"]), np.mean([float(S[s][1]["thr"]) for s in S])))
        return np.concatenate(ys), np.concatenate(ps), np.concatenate(rs), np.concatenate(ts)

    t7 = {}
    rng = np.random.default_rng(0)
    NB = 4000

    def run_stats(y, p, r, t):
        """per run: TP, FP, FN at the model's threshold, and score histograms of malicious/benign rows."""
        edges = np.unique(np.quantile(p, np.linspace(0, 1, NB + 1)))
        b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        runs = np.unique(r); ri = np.searchsorted(runs, r)
        nb = len(edges) - 1
        Hp = np.zeros((len(runs), nb)); Hn = np.zeros((len(runs), nb))
        np.add.at(Hp, (ri[y == 1], b[y == 1]), 1); np.add.at(Hn, (ri[y == 0], b[y == 0]), 1)
        pr = p >= t
        C = np.zeros((len(runs), 3))
        np.add.at(C[:, 0], ri, (pr & (y == 1))); np.add.at(C[:, 1], ri, (pr & (y == 0))); np.add.at(C[:, 2], ri, (~pr & (y == 1)))
        return C, Hp, Hn

    def metrics(C, Hp, Hn, w):
        tp, fp, fn = (w @ C)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        hp, hn = w @ Hp, w @ Hn
        P, N = hp.sum(), hn.sum()
        # AUROC from histograms (ties within a bin count one half)
        cn = np.cumsum(hn) - hn
        auc = (hp * (cn + 0.5 * hn)).sum() / max(P * N, 1)
        # TPR at 1 % FPR: scan bins from the top
        fpr = np.cumsum(hn[::-1]) / max(N, 1); tpr = np.cumsum(hp[::-1]) / max(P, 1)
        tp1 = float(np.interp(0.01, np.r_[0, fpr], np.r_[0, tpr]))
        return np.array([f1, auc, tp1])

    for a_, b_ in [("lgbm_g", "gat"), ("lgbm_g", "sage"), ("lgbm_g", "lgbm"), ("lgbm", "gat"), ("lgbm", "sage"), ("sage", "mlp"), ("lgbm", "mlp")]:
        pa_, pb_ = pooled(a_), pooled(b_)
        if pa_ is None or pb_ is None:
            continue
        Sa, Sb = run_stats(*pa_), run_stats(*pb_)
        nr = Sa[0].shape[0]
        pt = metrics(*Sa, np.ones(nr)) - metrics(*Sb, np.ones(nr))
        bs = []
        for _ in range(1000):
            w = np.bincount(rng.integers(0, nr, nr), minlength=nr).astype(float)
            bs.append(metrics(*Sa, w) - metrics(*Sb, w))
        bs = np.array(bs)
        lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
        t7[f"{a_}-{b_}"] = dict(point=list(map(float, pt)), lo=list(map(float, lo)), hi=list(map(float, hi)))
        md.append(f"| {a_} | {b_} | " + " | ".join(f"{100*pt[i]:+.2f} [{100*lo[i]:+.2f}, {100*hi[i]:+.2f}]" for i in range(3)) + " |")
    S_["bootstrap_cross_city"] = t7

    # v2 vs v3
    md.append("\n## T8 Feature set v2 (48, VeReMi-style) vs v3 (57, + measured radio and signal phase)\n")
    md.append("| Setting | Model | F1 v2 | F1 v3 | TPR v2 | TPR v3 | macro TPR v2 | macro TPR v3 |\n|---|---|---|---|---|---|---|---|")
    t8 = defaultdict(dict)
    for c in ALL:
        for pr in [f"city:{c}", f"xcity:{c}"]:
            for m in ["lgbm", "lgbm_g", "sage"]:
                S2, S3 = R.get((nm2(c), pr, m)), R.get((nm3(c), pr, m))
                if S2 and S3:
                    b2, b3 = block(S2), block(S3)
                    t8[pr][m] = {"v2": b2, "v3": b3}
                    md.append(f"| {pr} | {m} | {b2['F1'][0]:.3f} | {b3['F1'][0]:.3f} | {b2['TPR@1%FPR'][0]:.3f} | {b3['TPR@1%FPR'][0]:.3f} | {b2['macro_TPR'][0]:.3f} | {b3['macro_TPR'][0]:.3f} |")
    S_["v2_v3"] = t8

    # enhancements of the neural detectors across cities
    md.append("\n## T8b Variants of the inputs: all features / no radio family / no absolute radio levels (rl) / per-city normalization (cn) / window-centred radio (wn)\n")
    md.append("| Setting | Model | variant | F1 | AUROC | TPR@1%FPR | macro TPR | seeds |\n|---|---|---|---|---|---|---|---|")
    t8b = defaultdict(lambda: defaultdict(dict))
    VAR = {"all": "", "no_radio": "-mobility+crypto+protocol", "no_level": "-rl", "city_norm": "-cn", "window_centred": "-wn"}
    for c in ALL:
        for pr in [f"xcity:{c}", f"city:{c}"]:
            for m in ["mlp", "lgbm", "sage", "gat"]:
                got = {v: R.get((nm3(c) + suf, pr, m)) for v, suf in VAR.items()}
                if sum(1 for v in got.values() if v) < 2:
                    continue
                for v, S in got.items():
                    if S:
                        b_ = block(S); t8b[pr][m][v] = b_
                        md.append(f"| {pr} | {m} | {v} | {b_['F1'][0]:.3f} | {b_['AUROC'][0]:.3f} | {b_['TPR@1%FPR'][0]:.3f} | {b_['macro_TPR'][0]:.3f} | {b_['n_seeds']} |")
    md.append("\n### Means over the five held-out cities (cross-city) and over the five cities (in-city)\n\n| Protocol | Model | variant | F1 | AUROC | TPR@1%FPR | macro TPR | n cities |\n|---|---|---|---|---|---|---|---|")
    t8m = {}
    for kind in ("xcity", "city"):
        for m in ["mlp", "lgbm", "sage", "gat"]:
            for v in VAR:
                bs = [t8b[f"{kind}:{c}"][m][v] for c in ALL if v in t8b.get(f"{kind}:{c}", {}).get(m, {})]
                if len(bs) == 5:
                    q = {k: float(np.mean([b_[k][0] for b_ in bs])) for k in MET + ("macro_TPR",)}
                    q["min_F1"] = float(min(b_["F1"][0] for b_ in bs)); q["min_TPR"] = float(min(b_["TPR@1%FPR"][0] for b_ in bs))
                    t8m[f"{kind}|{m}|{v}"] = q
                    md.append(f"| {kind} | {m} | {v} | {q['F1']:.3f} | {q['AUROC']:.3f} | {q['TPR@1%FPR']:.3f} | {q['macro_TPR']:.3f} | 5 (min F1 {q['min_F1']:.3f}, min TPR {q['min_TPR']:.3f}) |")
    S_["input_variants"] = {k: dict(v) for k, v in t8b.items()}; S_["input_variants_mean"] = t8m

    # cost
    md.append("\n## T9 Cost (cross-city jobs, one CPU thread, mean over cities and seeds)\n\n| Model | train s | inference µs / node-window | parameters |\n|---|---|---|---|")
    t9 = {}
    for m in MODELS:
        I = [R[("c3", f"xcity:{c}", m)][s][0]["info"] for c in CITIES if ("c3", f"xcity:{c}", m) in R for s in R[("c3", f"xcity:{c}", m)]]
        if I:
            t9[m] = {k: float(np.mean([i.get(k, 0) for i in I])) for k in ("train_s", "infer_us_per_node", "params")}
            md.append(f"| {m} | {t9[m]['train_s']:.1f} | {t9[m]['infer_us_per_node']:.2f} | {t9[m]['params']:.0f} |")
    S_["cost"] = t9

    (RES / "summary.json").write_text(json.dumps(S_, indent=1, default=float))
    (RES / "tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    core.CACHE = Path(os.environ.get("TRACE_CACHE", str(Path(__file__).resolve().parent.parent / "cache")))
    main()
