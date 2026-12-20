"""LaTeX tables and the cross-city figure for the multi-city section, from results_city/summary.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(Path(__file__).resolve().parent.parent / "results" / "summary.json"))
OUT = str(Path(__file__).resolve().parent.parent.parent / "paper") + "/"
LAB = {"logreg": "LR", "mlp": "MLP", "lgbm": "LightGBM", "lgbm_g": "LightGBM-G", "sage": "GraphSAGE", "gat": "GAT"}
COL = {"logreg": "#257de0", "mlp": "#f47230", "lgbm": "#00b894", "lgbm_g": "#f2a600", "sage": "#ee7fac", "gat": "#008a17"}
M = list(LAB)
CITIES = ["luxembourg", "monaco", "bologna", "cologne", "muscat"]
CN = {"luxembourg": "Luxembourg", "monaco": "Monaco", "bologna": "Bologna", "cologne": "Cologne", "muscat": "Muscat$^{\\ddagger}$"}
CS = {"luxembourg": "Lux.", "monaco": "Mon.", "bologna": "Bol.", "cologne": "Col.", "muscat": "Mus.$^{\\ddagger}$"}


def bold_best(vals):
    b = max(v for v in vals if v is not None)
    return [("--" if v is None else (f"\\textbf{{{v:.3f}}}" if abs(v - b) < 5e-4 else f"{v:.3f}")) for v in vals]


def table_city(key, cap, label, metric_pairs):
    D = S[key]
    cities = [c for c in CITIES if c in D]
    lines = [r"\begin{table*}[t]", r"\centering", f"\\caption{{{cap}}}", f"\\label{{{label}}}", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}l" + "cc" * len(cities) + "@{}}", r"\toprule"]
    lines.append("& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{CN[c]}}}" for c in cities) + r" \\")
    lines.append("".join(f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(cities))))
    lines.append("Model & " + " & ".join(" & ".join(lbl for _, lbl in metric_pairs) for _ in cities) + r" \\")
    lines.append(r"\midrule")
    cols = {}
    for c in cities:
        for met, _ in metric_pairs:
            cols[(c, met)] = bold_best([D[c][m][met][0] if m in D[c] else None for m in M])
    for i, m in enumerate(M):
        lines.append(LAB[m] + " & " + " & ".join(cols[(c, met)][i] for c in cities for met, _ in metric_pairs) + r" \\")
    lines += [r"\bottomrule", r"\multicolumn{" + str(1 + 2 * len(cities)) + r"}{@{}l}{\scriptsize $^{\ddagger}$ OpenStreetMap road network of Ruwi with synthetic random-trip demand, not a published traffic scenario.}",
              r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


out = []
out.append(table_city("per_city", "Per-city results with the chronological split inside each run (v3 features, five seeds; standard deviations $\\le 0.007$). TPR@1\\% is the TPR at a 1\\% false positive rate.",
                      "tab:city", [("F1", "F1"), ("TPR@1%FPR", "TPR@1\\%")]))
out.append(table_city("cross_city", "Cross-city results: training on the other published cities (three when Luxembourg, Monaco, Bologna or Cologne is held out, all four when Muscat is held out) and testing on all windows of the held-out city (v3 features, three seeds).",
                      "tab:xcity", [("F1", "F1"), ("TPR@1%FPR", "TPR@1\\%")]))

# bootstrap table
B = S["bootstrap_cross_city"]
rows = [r"\begin{table*}[t]", r"\centering",
        r"\caption{Paired run-level bootstrap on the four-city cross-city protocol (1000 replicates over the 80 test runs of the four held-out cities, seed-averaged scores, scores of the four test sets pooled). Differences in percentage points, $A-B$, with 95\% intervals.}",
        r"\label{tab:xboot}", r"\footnotesize", r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
        r"$A$ & $B$ & $\Delta$F1 & $\Delta$AUROC & $\Delta$TPR@1\% \\", r"\midrule"]
for k in ["lgbm_g-gat", "lgbm_g-sage", "lgbm_g-lgbm", "lgbm-gat", "sage-mlp"]:
    if k in B:
        a, b = k.split("-")
        v = B[k]
        rows.append(f"{LAB[a]} & {LAB[b]} & " + " & ".join(
            f"${100*v['point'][i]:+.2f}$ {{\\scriptsize[${100*v['lo'][i]:+.2f}$, ${100*v['hi'][i]:+.2f}$]}}" for i in range(3)) + r" \\")
rows += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
out.append("\n".join(rows))

open(OUT + "city_tables.tex", "w").write("\n\n".join(out) + "\n")

# figure: cross-city TPR@1%FPR and AUROC per held-out city
D = S["cross_city"]; cities = [c for c in CITIES if c in D]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.edgecolor": "#777777"})
fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
bw = 0.8 / len(M); x = np.arange(len(cities))
for ax, met, yl, lim in [(axs[0], "F1", "F1-score", (0.85, 1.0)), (axs[1], "TPR@1%FPR", "TPR@1%FPR", (0.0, 1.0))]:
    for i, m in enumerate(M):
        mu = [D[c][m][met][0] if m in D[c] else np.nan for c in cities]
        sd = [D[c][m][met][1] if m in D[c] else 0 for c in cities]
        ax.bar(x - 0.4 + bw * (i + .5), mu, bw * 0.88, yerr=sd, color=COL[m], label=LAB[m], error_kw=dict(lw=0.6, capsize=0))
    ax.set_ylim(*lim); ax.set_ylabel(yl)
axs[1].set_xticks(x); axs[1].set_xticklabels([CS[c].replace("$^{\\ddagger}$", "*") for c in cities])
axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.38), fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "figures/fig_xcity.pdf", bbox_inches="tight"); fig.savefig("/tmp/fig_xcity.png", dpi=150, bbox_inches="tight")
print(open(OUT + "city_tables.tex").read())

# enhancement table
V = S["input_variants_mean"]; X = S["cross_city"]; P = S["per_city"]
VL = {"all": "all features", "no_radio": "no radio", "no_level": "no radio levels"}
rows = [r"\begin{table}[t]", r"\centering",
        r"\caption{Input variants of the neural detectors: means over the five held-out cities ($\Pi_{\mathrm{city}}$, three seeds) and over the five cities within each city (chronological split; two seeds for the variants, five for all features). Min: worst held-out city. LightGBM-G with all features for reference.}",
        r"\label{tab:enh}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
        r"& & \multicolumn{3}{c}{Cross-city} & \multicolumn{2}{c}{Within city} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r"Model & Inputs & F1 & min F1 & TPR@1\% & F1 & TPR@1\% \\", r"\midrule"]
for m in ["mlp", "sage", "gat"]:
    for v in ["all", "no_radio", "no_level"]:
        q = V.get(f"xcity|{m}|{v}"); w = V.get(f"city|{m}|{v}")
        if m == "mlp" and v == "all" or (m == "mlp" and w is None):
            wf = (f"{np.mean([P[c]['mlp']['F1'][0] for c in CITIES]):.3f}", f"{np.mean([P[c]['mlp']['TPR@1%FPR'][0] for c in CITIES]):.3f}") if v == "all" else ("--", "--")
        else:
            wf = (f"{w['F1']:.3f}", f"{w['TPR@1%FPR']:.3f}") if w else ("--", "--")
        rows.append(f"{LAB[m] if v == 'all' else ''} & {VL[v]} & {q['F1']:.3f} & {q['min_F1']:.3f} & {q['TPR@1%FPR']:.3f} & {wf[0]} & {wf[1]} \\\\")
    rows.append(r"\addlinespace")
lg = [X[c]["lgbm_g"] for c in CITIES]
rows.append(f"LightGBM-G & all features & {np.mean([b['F1'][0] for b in lg]):.3f} & {min(b['F1'][0] for b in lg):.3f} & {np.mean([b['TPR@1%FPR'][0] for b in lg]):.3f} & "
            f"{np.mean([P[c]['lgbm_g']['F1'][0] for c in CITIES]):.3f} & {np.mean([P[c]['lgbm_g']['TPR@1%FPR'][0] for c in CITIES]):.3f} \\\\")
rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(OUT + "city_tables.tex", "a").write("\n" + "\n".join(rows) + "\n")
print("\n".join(rows))
