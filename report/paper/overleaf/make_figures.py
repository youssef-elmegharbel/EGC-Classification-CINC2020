"""Redraw five figures for the paper from the saved results (no model is trained or scored here).
Run from the project root: python report/paper/overleaf/make_figures.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R, OUT = Path("results/models/p2"), Path("report/paper/overleaf/figures")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
NAMES = {"random": "Random", "ga": "GA", "pso": "PSO", "gwo": "GWO"}
COL = {"random": "#666666", "ga": "#E69F00", "pso": "#0072B2", "gwo": "#009E73"}
STYLE = {"random": ":", "ga": "--", "pso": "-", "gwo": "-."}
runs, win = pd.read_parquet(R / "tuning_evals.parquet"), pd.read_csv(R / "tuning_winners.csv")

fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6))
for a, m, lo in zip(ax, ["rbf", "lvq"], [0.75, 0.69]):
    for s in NAMES:
        r = runs[(runs.model == m) & (runs.searcher == s) & runs.penalty]
        b = r.pivot(index="eval", columns="seed", values="fitness").cummax()
        a.plot(b.index, b.median(axis=1), STYLE[s], color=COL[s], label=NAMES[s])
        a.fill_between(b.index, b.quantile(.25, axis=1), b.quantile(.75, axis=1), color=COL[s], alpha=.15, lw=0)
    a.set(title=m.upper(), xlabel="Evaluations", ylabel="Best fitness so far", ylim=(lo, None))
ax[0].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "p_convergence.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
for a, m in zip(ax, ["rbf", "lvq"]):
    w = win[(win.model == m) & win.penalty]
    a.boxplot([w.loc[w.searcher == s, "f1_macro_val_mean"] for s in NAMES], tick_labels=list(NAMES.values()),
              medianprops={"color": "#D55E00"})
    a.set(title=m.upper(), ylabel="5-fold CV macro-F1")
fig.tight_layout(); fig.savefig(OUT / "p_seeds.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
w = win[win.searcher == "pso"]
groups = [("rbf", False), ("rbf", True), ("lvq", False), ("lvq", True)]
labels = [f"{m.upper()}\n{'penalty' if p else 'no penalty'}" for m, p in groups]
for a, v, t in zip(ax, ["f1_macro_val_mean", "gap_f1_macro"], ["5-fold CV macro-F1", "Train minus CV macro-F1"]):
    a.boxplot([w.loc[(w.model == m) & (w.penalty == p), v] for m, p in groups], tick_labels=labels,
              medianprops={"color": "#D55E00"})
    a.set(ylabel=t)
ax[1].axhline(0.05, color="#666666", ls=":", lw=1)
fig.tight_layout(); fig.savefig(OUT / "p_ablation.png"); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.1), sharey=True)
for a, (m, p, t, log) in zip(ax, [("rbf", "n_centers", "RBF: centres", 0), ("rbf", "width", "RBF: width multiplier", 1),
                                  ("lvq", "n_prototypes", "LVQ: prototypes per class", 0), ("lvq", "learning_rate", "LVQ: learning rate", 1)]):
    c = pd.read_csv(R / f"{m}_setting_curves.csv"); c = c[c.param == p]
    a.errorbar(c.value, c.train_mean, c.train_std, marker="o", ms=3, lw=1.2, ls="--", color="#E69F00", label="Train")
    a.errorbar(c.value, c.val_mean, c.val_std, marker="s", ms=3, lw=1.2, color="#0072B2", label="5-fold CV")
    a.set_xlabel(t, fontsize=8)
    if log: a.set_xscale("log")
ax[0].set(ylabel="Macro-F1", ylim=(0, 0.9)); ax[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "p_settings.png"); plt.close(fig)

L = pd.read_csv(R / "learning_curves.csv")
fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.1), sharey=True)
for a, (k, t) in zip(ax, [("rbf-default|c", "RBF, default (59)"), ("lvq-default|c", "LVQ, default (59)"),
                          ("anfis|b", "ANFIS (LDA)"), ("elman|a", "Elman (131)")]):
    c = L[L.name == k]
    a.errorbar(c.n_train, c.train_mean, c.train_std, marker="o", ms=3, lw=1.2, ls="--", color="#E69F00", label="Train")
    a.errorbar(c.n_train, c.val_mean, c.val_std, marker="s", ms=3, lw=1.2, color="#0072B2", label="5-fold CV")
    a.set_title(t, fontsize=9); a.set_xlabel("Training records", fontsize=8)
ax[0].set_ylabel("Macro-F1"); ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "p_learning.png"); plt.close(fig)

# test confusion matrices of the two main networks, from the saved test predictions
from sklearn.metrics import confusion_matrix
L = ["NSR", "RBBB", "AF", "IAVB", "PAC", "SB"]
pred = pd.read_parquet(R / "test_predictions.parquet")
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.2))
for a, (k, t) in zip(ax, [("rbf-pso|c", "RBF tuned with PSO (59 features)"), ("lvq-default|b", "LVQ (LDA, 5 components)")]):
    q = pred[pred.name == k]; C = confusion_matrix(q.y_true, q.y_pred, labels=L); N = C / C.sum(1, keepdims=True)
    a.imshow(N, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            a.text(j, i, f"{C[i, j]}\n{N[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if N[i, j] > .5 else "black")
    a.set(title=t, xlabel="Predicted", ylabel="True", xticks=range(6), yticks=range(6), xticklabels=L, yticklabels=L)
    a.spines[:].set_visible(False); a.tick_params(length=0)
fig.tight_layout(); fig.savefig(OUT / "p_confusion.png"); plt.close(fig)

# the before/after map without its working note (bottom-right panel) and its title
from PIL import Image, ImageDraw
im = Image.open("results/figures/46_before_after_LDA5.png").convert("RGB"); w, h = im.size
ImageDraw.Draw(im).rectangle([int(.735 * w), int(.51 * h), w, h], fill="white")
im.crop((0, int(.055 * h), w, h)).save(OUT / "p_before_after.png")
