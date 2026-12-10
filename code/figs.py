"""Paper figures from results/summary.json (matplotlib, PDF)."""
from pathlib import Path
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(Path(__file__).resolve().parent / "results" / "summary.json"))
OUT = str(Path(__file__).resolve().parent.parent / "paper" / "figures") + "/"
COL = {"logreg": "#257de0", "mlp": "#f47230", "lgbm": "#00b894", "lgbm_g": "#f2a600", "sage": "#ee7fac", "gat": "#008a17"}
LAB = {"logreg": "LR", "mlp": "MLP", "lgbm": "LightGBM", "lgbm_g": "LightGBM-G", "sage": "GraphSAGE", "gat": "GAT"}
MODELS = list(COL)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.edgecolor": "#777777"})
W = 3.5


def bars(ax, groups, getter, ylim, ylabel):
    n = len(MODELS); bw = 0.8 / n
    x = np.arange(len(groups))
    for i, m in enumerate(MODELS):
        v = [getter(g, m) for g in groups]
        mu = [a[0] if a else np.nan for a in v]; sd = [a[1] if a else 0 for a in v]
        ax.bar(x - 0.4 + bw * (i + .5), mu, bw * 0.88, yerr=sd, color=COL[m], label=LAB[m], error_kw=dict(lw=0.6, capsize=0))
    ax.set_xticks(x); ax.set_ylim(*ylim); ax.set_ylabel(ylabel)
    return x


# Fig: protocols
P = S["protocols"]; prot = ["random", "pseudo", "chrono", "hour"]; pl = ["Random", "Pseudonym", "Chronological", "Cross-hour"]
fig, axs = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
for ax, met, yl, lim in [(axs[0], "F1", "F1-score", (0.95, 0.985)), (axs[1], "TPR@1%FPR", "TPR@1%FPR", (0.88, 0.975))]:
    bars(ax, prot, lambda g, m: P.get(f"{g}|{m}", {}).get(met), lim, yl)
axs[1].set_xticklabels(pl, fontsize=7)
axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.38), fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_protocols.pdf", bbox_inches="tight"); plt.close(fig)

# Fig: prevalence
V = S["prevalence"]
fig, axs = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
ks = ["native", "0.20", "0.10", "0.05", "0.01"]
for m in MODELS:
    if m not in V: continue
    pis = [V[m][k]["pi"] for k in ks]
    axs[0].plot(pis, [V[m][k]["F1"] for k in ks], "-o", ms=3, lw=1.2, color=COL[m], label=LAB[m])
    axs[1].plot(pis, [V[m][k]["F1_retuned"] for k in ks], "-o", ms=3, lw=1.2, color=COL[m])
for ax, t in zip(axs, ["(a) Threshold chosen at the native share", "(b) Threshold re-tuned for the share"]):
    ax.set_xscale("log"); ax.set_title(t, fontsize=7.5, loc="left"); ax.set_ylabel("F1-score"); ax.set_ylim(0.4, 1.0)
    ax.minorticks_off()
axs[1].set_xticks([0.01, 0.05, 0.1, 0.2, 0.558]); axs[1].set_xticklabels(["1%", "5%", "10%", "20%", "55.8%"])
axs[1].set_xlabel("Attacker share of test node-windows $\\pi$ (log scale)")
axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.45), fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_prevalence.pdf", bbox_inches="tight"); plt.close(fig)

# Fig: per-attack heatmap
A = S["per_attack"]
atks = list(next(iter(A.values())).keys())
M = np.array([[A[m][a] for a in atks] for m in MODELS if m in A])
fig, ax = plt.subplots(figsize=(W * 2, 1.9))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_yticks(range(len(M))); ax.set_yticklabels([LAB[m] for m in MODELS if m in A])
ax.set_xticks(range(len(atks))); ax.set_xticklabels(atks, rotation=40, ha="right", fontsize=7)
ax.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > 0.6 else "#222222")
cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); cb.set_label("TPR@1%FPR", fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_per_attack.pdf", bbox_inches="tight"); plt.close(fig)

# Fig: LOFO
L = S["lofo"]; fams = list(L)
fl = {"position": "Position", "speed": "Speed", "behaviour": "Behavior", "replay_delay": "Replay/delay", "dos": "DoS", "sybil": "Sybil"}
fig, ax = plt.subplots(figsize=(W * 2, 1.9))
n = len(MODELS); bw = 0.8 / n; x = np.arange(len(fams))
for i, m in enumerate(MODELS):
    un = [L[f].get(m, {}).get("TPR_unseen", np.nan) for f in fams]
    se = [L[f].get(m, {}).get("TPR_seen", np.nan) for f in fams]
    xx = x - 0.4 + bw * (i + .5)
    ax.bar(xx, se, bw * 0.88, color="none", edgecolor=COL[m], lw=0.8)
    ax.bar(xx, un, bw * 0.88, color=COL[m], label=LAB[m])
ax.set_xticks(x); ax.set_xticklabels([fl[f] for f in fams]); ax.set_ylabel("TPR@1%FPR"); ax.set_ylim(0, 1.02)
ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_lofo.pdf", bbox_inches="tight"); plt.close(fig)

# Fig: cost
C = S["cost"]
fig, ax = plt.subplots(figsize=(W, 2.1))
for m in MODELS:
    if m not in C: continue
    f1 = P[f"hour|{m}"]["F1"][0]
    ax.scatter(C[m]["train_s"], f1, s=36, color=COL[m], edgecolor="white", lw=1, zorder=3)
    ax.annotate(LAB[m], (C[m]["train_s"], f1), xytext=(4, -9 if m in ("sage",) else 3), textcoords="offset points", fontsize=7)
ax.set_xscale("log"); ax.set_xlabel("Training time per run (s, one CPU thread, log scale)"); ax.set_ylabel("F1-score (cross-hour)")
fig.tight_layout(); fig.savefig(OUT + "fig_cost.pdf", bbox_inches="tight"); plt.close(fig)

# Fig: feature families
F = S.get("feature_families")
if F:
    order = ["mobility", "radio", "crypto", "protocol", "radio+crypto+protocol", "mobility+crypto+protocol", "mobility+radio+protocol", "mobility+radio+crypto"]
    nm = {"mobility": "Kinematic only", "radio": "Reception only", "crypto": "Identity only", "protocol": "Timing only",
          "radio+crypto+protocol": "All but kinematic", "mobility+crypto+protocol": "All but reception",
          "mobility+radio+protocol": "All but identity", "mobility+radio+crypto": "All but timing"}
    order = [o for o in order if o in F]
    allv = P["hour|lgbm"]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    y = np.arange(len(order) + 1)
    vals = [F[o]["TPR@1%FPR"] for o in order] + [allv["TPR@1%FPR"][0]]
    mac = [F[o]["macro_TPR"] for o in order] + [S["micro_macro"]["lgbm"]["macro_TPR"]]
    ax.barh(y + 0.2, vals, 0.38, color="#257de0", label="Pooled TPR@1%FPR")
    ax.barh(y - 0.2, mac, 0.38, color="#f47230", label="Attack-balanced TPR")
    ax.set_yticks(y); ax.set_yticklabels([nm[o] for o in order] + ["All features"]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.legend(loc="lower left", fontsize=7, bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(OUT + "fig_features.pdf", bbox_inches="tight"); plt.close(fig)
print("figs ok")
