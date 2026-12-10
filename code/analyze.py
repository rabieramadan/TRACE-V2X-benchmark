"""Aggregate benchmark outputs into tables (JSON + Markdown) for the paper."""
import os
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

sys.path.insert(0, os.environ.get("AMIN_DIR", str(Path(__file__).resolve().parent.parent / "amin_src")))
from amin.eval.metrics import tpr_at_fpr  # noqa

OUT = Path(os.environ.get("TRACE_OUT", str(Path(__file__).resolve().parent / "out")))
RES = (Path(__file__).resolve().parent / "results"); RES.mkdir(exist_ok=True)
NAMES = {0: 'Genuine', 1: 'ConstPos', 2: 'ConstPosOffset', 3: 'RandomPos', 4: 'RandomPosOffset', 5: 'ConstSpeed',
         6: 'ConstSpeedOffset', 7: 'RandomSpeed', 8: 'RandomSpeedOffset', 9: 'EventualStop', 10: 'Disruptive',
         11: 'DataReplay', 12: 'DelayedMessages', 13: 'DoS', 14: 'DoSRandom', 15: 'DoSDisruptive', 16: 'GridSybil',
         17: 'DataReplaySybil', 18: 'DoSRandomSybil', 19: 'DoSDisruptiveSybil', 21: 'ZeroSpeedReport'}
MODELS = ["logreg", "mlp", "lgbm", "lgbm_g", "sage", "gat"]
WIN_PER_HOUR = 360  # 10 s windows


def load_all(pattern="*"):
    R = defaultdict(dict)
    for f in sorted(OUT.glob(f"{pattern}.json")):
        r = json.loads(f.read_text())
        z = np.load(f.with_suffix(".npz"))
        R[(r["name"], r["protocol"], r["model"])][r["seed"]] = (r, z)
    return R


def ms(v, d=3):
    v = np.array(v, float)
    return f"{v.mean():.{d}f} ± {v.std():.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def weighted_metrics(y, p, thr, pi):
    """Precision/F1/AUPRC/false alarms when the malicious share is re-weighted to pi."""
    pos, neg = y == 1, y == 0
    tpr = (p[pos] >= thr).mean(); fpr = (p[neg] >= thr).mean()
    prec = tpr * pi / max(tpr * pi + fpr * (1 - pi), 1e-12)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-12)
    w = np.where(pos, pi / pos.mean(), (1 - pi) / neg.mean())
    ap = average_precision_score(y, p, sample_weight=w)
    return dict(precision=prec, recall=tpr, F1=f1, AUPRC=ap, FPR=fpr, false_alarms_per_benign_vehicle_hour=fpr * WIN_PER_HOUR)


def best_thr_weighted(y, p, pi):
    cand = np.unique(np.quantile(p, np.linspace(0.005, 0.9995, 400)))
    best, bt = -1, 0.5
    for c in cand:
        f = weighted_metrics_fast(y, p, c, pi)
        if f > best:
            best, bt = f, c
    return bt


def weighted_metrics_fast(y, p, thr, pi):
    tpr = (p[y == 1] >= thr).mean(); fpr = (p[y == 0] >= thr).mean()
    prec = tpr * pi / max(tpr * pi + fpr * (1 - pi), 1e-12)
    return 2 * prec * tpr / max(prec + tpr, 1e-12)


def main():
    R = load_all()
    md = []
    summary = {}
    # ---------------- T1 protocols
    md.append("## T1 Protocols (VeReMi-Ext), test, mean ± std over seeds\n")
    md.append("| Protocol | Model | F1 | AUROC | AUPRC | TPR@1%FPR | n seeds |\n|---|---|---|---|---|---|---|")
    t1 = {}
    for pr in ["random", "pseudo", "chrono", "hour"]:
        for m in MODELS:
            S = R.get(("vx", pr, m), {})
            if not S:
                continue
            vals = {k: [S[s][0]["test"][k] for s in S] for k in ("F1", "AUROC", "AUPRC", "TPR@1%FPR")}
            t1[f"{pr}|{m}"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in vals.items()}
            md.append(f"| {pr} | {m} | {ms(vals['F1'])} | {ms(vals['AUROC'])} | {ms(vals['AUPRC'])} | {ms(vals['TPR@1%FPR'])} | {len(S)} |")
    summary["protocols"] = t1

    # ---------------- T1b InTAS
    md.append("\n## T1b InTAS (dataset partitions)\n")
    md.append("| Data | Model | F1 | AUROC | AUPRC | TPR@1%FPR |\n|---|---|---|---|---|---|")
    t1b = {}
    for nm in ["iu", "ih"]:
        for m in MODELS:
            S = R.get((nm, "given", m), {})
            if not S:
                continue
            vals = {k: [S[s][0]["test"][k] for s in S] for k in ("F1", "AUROC", "AUPRC", "TPR@1%FPR")}
            t1b[f"{nm}|{m}"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in vals.items()}
            md.append(f"| {nm} | {m} | {ms(vals['F1'])} | {ms(vals['AUROC'])} | {ms(vals['AUPRC'])} | {ms(vals['TPR@1%FPR'])} |")
    summary["intas"] = t1b

    # ---------------- T2 prevalence (hour protocol)
    md.append("\n## T2 Prevalence (hour protocol): native threshold vs threshold re-tuned on re-weighted validation\n")
    md.append("| Model | π | Precision (native thr) | F1 (native thr) | F1 (re-tuned) | AUPRC | False alarms / benign vehicle-hour (native thr) |\n|---|---|---|---|---|---|---|")
    t2 = defaultdict(dict)
    for m in MODELS:
        S = R.get(("vx", "hour", m), {})
        if not S:
            continue
        native = float(np.mean([S[s][1]["y_test"].mean() for s in S]))
        for pi in [native, 0.2, 0.1, 0.05, 0.01]:
            acc = defaultdict(list)
            for s in S:
                z = S[s][1]
                w = weighted_metrics(z["y_test"], z["p_test"], float(z["thr"]), pi)
                t_re = best_thr_weighted(z["y_val"], z["p_val"], pi)
                w2 = weighted_metrics(z["y_test"], z["p_test"], t_re, pi)
                for k, v in w.items():
                    acc[k].append(v)
                acc["F1_retuned"].append(w2["F1"]); acc["precision_retuned"].append(w2["precision"])
                acc["recall_retuned"].append(w2["recall"])
            key = "native" if pi == native else f"{pi:.2f}"
            t2[m][key] = {k: float(np.mean(v)) for k, v in acc.items()} | {"pi": pi}
            md.append(f"| {m} | {pi:.3f} | {np.mean(acc['precision']):.3f} | {np.mean(acc['F1']):.3f} | {np.mean(acc['F1_retuned']):.3f} | {np.mean(acc['AUPRC']):.3f} | {np.mean(acc['false_alarms_per_benign_vehicle_hour']):.2f} |")
    summary["prevalence"] = t2

    # ---------------- T3 per-attack (hour protocol) + micro vs macro
    md.append("\n## T3 Per-attack TPR at 1% FPR on genuine (hour protocol), mean over seeds\n")
    t3 = defaultdict(dict)
    comp = {}
    for m in MODELS:
        S = R.get(("vx", "hour", m), {})
        if not S:
            continue
        per = defaultdict(list); per_auc = defaultdict(list); macro_auc, micro_auc, macro_tpr, micro_tpr = [], [], [], []
        for s in S:
            z = S[s][1]
            y, p, a = z["y_test"], z["p_test"], z["a_test"]
            thr = np.quantile(p[y == 0], 0.99)
            tl, al = [], []
            for c in sorted(set(a[y == 1].tolist())):
                mm = a == c
                t = (p[mm] >= thr).mean(); per[NAMES[c]].append(t); tl.append(t)
                sel = (y == 0) | mm
                au = roc_auc_score(y[sel], p[sel]); per_auc[NAMES[c]].append(au); al.append(au)
            macro_tpr.append(np.mean(tl)); micro_tpr.append((p[y == 1] >= thr).mean())
            macro_auc.append(np.mean(al)); micro_auc.append(roc_auc_score(y, p))
        t3[m] = {k: float(np.mean(v)) for k, v in per.items()}
        comp[m] = dict(micro_TPR=float(np.mean(micro_tpr)), macro_TPR=float(np.mean(macro_tpr)),
                       micro_AUROC=float(np.mean(micro_auc)), macro_AUROC=float(np.mean(macro_auc)),
                       min_attack_TPR=float(min(t3[m].values())), worst_attack=min(t3[m], key=t3[m].get))
    if t3:
        atks = list(next(iter(t3.values())).keys())
        md.append("| Attack | " + " | ".join(t3) + " |\n|---|" + "---|" * len(t3))
        for at in atks:
            md.append(f"| {at} | " + " | ".join(f"{t3[m].get(at, float('nan')):.3f}" for m in t3) + " |")
        md.append("\n### Micro vs attack-macro\n\n| Model | micro TPR | macro TPR | micro AUROC | macro AUROC | worst attack (TPR) |\n|---|---|---|---|---|---|")
        for m, c in comp.items():
            md.append(f"| {m} | {c['micro_TPR']:.3f} | {c['macro_TPR']:.3f} | {c['micro_AUROC']:.4f} | {c['macro_AUROC']:.4f} | {c['worst_attack']} ({c['min_attack_TPR']:.3f}) |")
    summary["per_attack"] = t3; summary["micro_macro"] = comp
    # composition of the test set
    S = R.get(("vx", "hour", "lgbm"), {})
    if S:
        z = S[min(S)][1]
        cnt = {NAMES[int(c)]: int((z["a_test"] == c).sum()) for c in np.unique(z["a_test"])}
        summary["test_composition_hour"] = cnt

    # ---------------- T4 LOFO
    md.append("\n## T4 Leave-one-family-out (train hour 14 without family, test hour 15 of the family)\n")
    md.append("| Family | Model | AUROC unseen | TPR@1%FPR unseen | AUROC seen (hour protocol, same test runs) | TPR seen |\n|---|---|---|---|---|---|")
    from core import FAMILIES
    t4 = defaultdict(dict)
    for fam, codes in FAMILIES.items():
        for m in MODELS:
            S = R.get(("vx", f"lofo:{fam}", m), {})
            H = R.get(("vx", "hour", m), {})
            if not S:
                continue
            au = [S[s][0]["test"]["AUROC"] for s in S]; tp = [S[s][0]["test"]["TPR@1%FPR"] for s in S]
            aus, tps = [], []
            for s in H:
                z = H[s][1]
                runs_fam = np.unique(z["r_test"][np.isin(z["a_test"], codes)])
                sel = np.isin(z["r_test"], runs_fam)
                aus.append(roc_auc_score(z["y_test"][sel], z["p_test"][sel])); tps.append(tpr_at_fpr(z["y_test"][sel], z["p_test"][sel]))
            t4[fam][m] = dict(AUROC_unseen=float(np.mean(au)), TPR_unseen=float(np.mean(tp)),
                              AUROC_seen=float(np.mean(aus)) if aus else None, TPR_seen=float(np.mean(tps)) if tps else None)
            md.append(f"| {fam} | {m} | {ms(au)} | {ms(tp)} | {np.mean(aus):.3f} | {np.mean(tps):.3f} |")
    summary["lofo"] = t4

    # ---------------- T5 cost
    md.append("\n## T5 Cost (hour protocol, one CPU thread)\n\n| Model | train s | inference µs / node-window | parameters |\n|---|---|---|---|")
    t5 = {}
    for m in MODELS:
        S = R.get(("vx", "hour", m), {})
        if not S:
            continue
        tr = [S[s][0]["info"]["train_s"] for s in S]; inf = [S[s][0]["info"]["infer_us_per_node"] for s in S]
        pa = [S[s][0]["info"].get("params", 0) for s in S]
        t5[m] = dict(train_s=float(np.mean(tr)), infer_us=float(np.mean(inf)), params=float(np.mean(pa)))
        md.append(f"| {m} | {np.mean(tr):.1f} | {np.mean(inf):.2f} | {np.mean(pa):.0f} |")
    summary["cost"] = t5

    # ---------------- T6 cluster bootstrap over runs for differences (hour protocol)
    md.append("\n## T6 Paired run-level bootstrap (hour protocol, seed-averaged scores), Δ = A − B\n\n| A | B | Δ F1 [95% CI] | Δ AUROC [95% CI] | Δ TPR@1%FPR [95% CI] |\n|---|---|---|---|---|")
    t6 = {}

    def avg_scores(m):
        S = R.get(("vx", "hour", m), {})
        if not S:
            return None
        z0 = S[min(S)][1]
        p = np.mean([S[s][1]["p_test"] for s in S], 0)
        thr = float(np.mean([float(S[s][1]["thr"]) for s in S]))
        return z0["y_test"], p, z0["r_test"], thr

    from sklearn.metrics import f1_score
    pairs = [("lgbm_g", "gat"), ("lgbm_g", "sage"), ("lgbm", "gat"), ("lgbm", "sage"), ("sage", "mlp"), ("lgbm", "mlp")]
    rng = np.random.default_rng(0)
    for A, B in pairs:
        a, b = avg_scores(A), avg_scores(B)
        if a is None or b is None:
            continue
        y, pa, r, ta = a; _, pb, _, tb = b
        runs = np.unique(r)
        idx_by_run = {u: np.where(r == u)[0] for u in runs}
        def stat(ix):
            return (f1_score(y[ix], pa[ix] >= ta) - f1_score(y[ix], pb[ix] >= tb),
                    roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]),
                    tpr_at_fpr(y[ix], pa[ix]) - tpr_at_fpr(y[ix], pb[ix]))
        point = stat(np.arange(len(y)))
        boots = []
        for _ in range(1000):
            pick = rng.choice(runs, len(runs), replace=True)
            ix = np.concatenate([idx_by_run[u] for u in pick])
            boots.append(stat(ix))
        boots = np.array(boots)
        lo, hi = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
        t6[f"{A}-{B}"] = dict(point=list(map(float, point)), lo=list(map(float, lo)), hi=list(map(float, hi)))
        md.append(f"| {A} | {B} | " + " | ".join(f"{point[i]:+.4f} [{lo[i]:+.4f}, {hi[i]:+.4f}]" for i in range(3)) + " |")
    summary["bootstrap"] = t6

    # ---------------- T7 feature families (lgbm, hour)
    fam_rows = [(k, v) for k, v in R.items() if k[0].startswith("vx-") and k[1] == "hour"]
    if fam_rows:
        md.append("\n## T7 Feature families (LightGBM, hour protocol)\n\n| Features | F1 | AUROC | TPR@1%FPR | macro TPR |\n|---|---|---|---|---|")
        t7 = {}
        for (nm, pr, m), S in sorted(fam_rows):
            vals = {k: [S[s][0]["test"][k] for s in S] for k in ("F1", "AUROC", "TPR@1%FPR")}
            mac, per = [], defaultdict(list)
            for s in S:
                z = S[s][1]; y, p, a = z["y_test"], z["p_test"], z["a_test"]
                thr = np.quantile(p[y == 0], 0.99)
                tl = []
                for c in sorted(set(a[y == 1].tolist())):
                    t = (p[a == c] >= thr).mean(); tl.append(t); per[NAMES[c]].append(t)
                mac.append(np.mean(tl))
            t7[nm.split("-", 1)[1]] = {k: float(np.mean(v)) for k, v in vals.items()} | {"macro_TPR": float(np.mean(mac)), "per_attack": {k: float(np.mean(v)) for k, v in per.items()}}
            md.append(f"| {nm.split('-',1)[1]} | {ms(vals['F1'])} | {ms(vals['AUROC'])} | {ms(vals['TPR@1%FPR'])} | {np.mean(mac):.3f} |")
        summary["feature_families"] = t7

    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (RES / "tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
