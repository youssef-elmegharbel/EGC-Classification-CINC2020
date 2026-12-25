"""Build report/sections/P2_C_sections.docx (Track C: LVQ and metaheuristic tuning) from results/models/p2/.
merge_phase2_report.py numbers the sections, figures and tables.
Run:  python scripts/report_p2_c.py
"""
import json

import pandas as pd
from scipy.stats import wilcoxon

from report_p2_common import P2, Report, load_scores

cv, test, p1 = load_scores()
F = "{:.3f}".format
base = pd.read_csv(P2 / "lvq_default_cv.csv").set_index("name")
cur = pd.read_csv(P2 / "lvq_setting_curves.csv").set_index(["param", "value"])
win = pd.read_csv(P2 / "tuning_winners.csv"); stats = pd.read_csv(P2 / "tuning_stats.csv")
settings = json.loads((P2 / "tuned_settings.json").read_text())
rbfc = pd.read_csv(P2 / "rbf_setting_curves.csv").set_index(["param", "value"])
NAME = {"random": "Random search", "ga": "GA", "pso": "PSO", "gwo": "GWO", "default": "Default"}
S = ["random", "ga", "pso", "gwo"]
on = win[win.penalty]
mean = on.groupby(["model", "searcher"])[["fitness", "f1_macro_val_mean", "gap_f1_macro"]].mean()
sd = on.groupby(["model", "searcher"])[["fitness", "f1_macro_val_mean", "gap_f1_macro"]].std()
fried = stats[stats.test == "friedman"].set_index(["model", "value"]).p
pair = stats[stats.test == "wilcoxon"].set_index(["model", "value", "a", "b"])
R = Report()

R.h("Learning Vector Quantisation (LVQ)")
R.h("Method", 2)
R.p("LVQ is a competitive-learning classifier, related to the self-organising map but trained with class labels. It describes each class by a few prototypes, which are "
    "points in feature space, and gives a new record the class of its nearest prototype. We wrote LVQ1 in NumPy (src/lvq.py):")
R.bullets([("Start:", "K-means inside each class places that class's prototypes."),
           ("Compete:", "for each training record x, only the nearest prototype w wins."),
           ("Learn:", "if the classes match, w moves toward x: w = w + a(x - w). If not, it moves away: w = w - a(x - w)."),
           ("Settle:", "the records are visited in a new random order in each epoch, and the step a shrinks linearly to 0.")])
R.p("The default, fixed before any tuning, is 5 prototypes per class, a learning rate of 0.05 and 20 epochs. Features are imputed, standardised and clipped at ±5 standard "
    "deviations, because LVQ compares records by distance.")
R.p("LVQ differs from two similar methods. K-means also moves prototypes toward records, but uses no labels. The SOM uses no labels either, and also moves the winner's neighbours on a grid.")
R.h("Results", 2)
rows = [["59 selected", "1 per class", base.loc["set (c), 1 prototype"]], ["59 selected", "5 per class (default)", base.loc["set (c), default"]],
        ["LDA (5)", "1 per class", base.loc["LDA, 1 prototype"]], ["LDA (5)", "5 per class (default)", base.loc["LDA, default"]]]
R.table(pd.DataFrame([[a, b, f"{r.f1_macro_val_mean:.3f} ± {r.f1_macro_val_std:.3f}", F(r.accuracy_val_mean), F(r.f1_macro_train_mean), F(r.gap_f1_macro), r.flag] for a, b, r in rows],
                     columns=["Features", "Prototypes", "CV macro-F1", "CV accuracy", "Train macro-F1", "Gap", "Flag"]),
        "Table C1. LVQ before tuning, 5-fold CV on the training 80%.", [0.95, 1.45, 1.1, 0.8, 0.9, 0.5, 0.45])
c1, c2 = cur.loc[("n_prototypes", 1)], cur.loc[("n_prototypes", 20)]
R.bullets([
    ("The input matters more than the settings.", f"LVQ scores {F(base.loc['LDA, default'].f1_macro_val_mean)} on 5 LDA components but only {F(base.loc['set (c), default'].f1_macro_val_mean)} on the 59 features. LVQ treats every feature as equally "
     "important in its distance, so weak features add noise. LDA has already combined them into five directions that separate the classes."),
    ("More prototypes only memorise.", f"On the 59 features, going from 1 to 20 prototypes per class raises the training score from {F(c1.train_mean)} to {F(c2.train_mean)}, while the CV score goes from {F(c1.val_mean)} to {F(c2.val_mean)} (Figure C1, left)."),
    ("Too large a step breaks training.", f"At a learning rate of 0.3 the macro-F1 falls to {F(cur.loc[('learning_rate', 0.3)].val_mean)}, because prototypes pushed away from other classes move out of the data (Figure C1, right).")])
R.fig(["60a_lvq_curve_n_prototypes.png", "60b_lvq_curve_learning_rate.png"], "Figure C1. LVQ on the 59 features: macro-F1 against prototypes per class (left) and learning rate (right).", 6.2)

R.h("Metaheuristic Hyperparameter Tuning of RBF and LVQ")
R.h("Search setup", 2)
R.p("Phase 1 used metaheuristics to choose features. Here the same ideas choose model settings, which are numbers. Each candidate is a point in a unit cube with three coordinates, "
    "which are translated into the three settings of Table C2. Settings with a wide range use a log scale.")
R.table(pd.DataFrame([["RBF", "Centres", "20 to 400", "whole number"], ["RBF", "Width", "0.1 to 10", "log"], ["RBF", "Ridge strength", "0.0001 to 10", "log"],
                      ["LVQ", "Prototypes per class", "1 to 20", "whole number"], ["LVQ", "Learning rate", "0.005 to 0.3", "log"], ["LVQ", "Epochs", "5 to 40", "whole number"]],
                     columns=["Model", "Setting", "Range", "Scale"]), "Table C2. Search space.", [0.8, 1.7, 1.4, 1.3])
R.p("Four searchers are compared, all written in NumPy (src/tuning.py):")
R.bullets([("Random search:", "draws new points at random. It is the control: a metaheuristic is only useful if it beats this."),
           ("Genetic algorithm (GA; Whitley, 1994):", "good candidates are picked in tournaments of three, blended in pairs and slightly mutated. The best one always survives."),
           ("Particle swarm optimisation (PSO; Kennedy and Eberhart, 1995):", "each particle keeps some of its speed and is pulled toward its own best point and the swarm's best point."),
           ("Grey wolf optimiser (GWO; Mirjalili et al., 2014):", "each candidate moves to the mean of three points suggested by the three best solutions, with steps that shrink over time.")])
R.p("The comparison is fair by design. Every run gets exactly 300 evaluations (20 candidates, 15 rounds), and for each seed all four searchers start from the same 20 candidates. Each "
    "search is repeated with 10 random seeds.")
R.h("Fitness with an overfitting penalty", 2)
R.p("Fitness = CV macro-F1 - 0.5 × max(0, gap - 0.05), where gap = train macro-F1 - CV macro-F1.")
R.p("A setting may overfit by up to 0.05 at no cost. Beyond that it loses half a point for every extra point of gap. For example, with train 0.80 and CV 0.70 the gap is 0.10 and the "
    "fitness is 0.675. The fitness uses its own 3-fold split of the training 80%. The best setting of each run is then scored on the shared 5 folds. The test set plays no part in tuning.")
R.h("Comparison of the searchers", 2)
R.table(pd.DataFrame([[m.upper(), NAME[s], *(f"{mean.loc[(m, s), v]:.4f} ± {sd.loc[(m, s), v]:.4f}" for v in ("fitness", "f1_macro_val_mean")), F(mean.loc[(m, s), "gap_f1_macro"])] for m in ("rbf", "lvq") for s in S],
                     columns=["Model", "Searcher", "Fitness (3 folds)", "CV macro-F1 (5 folds)", "Gap"]),
        "Table C3. Best setting of each run: mean ± standard deviation over 10 seeds.", [0.7, 1.2, 1.5, 1.6, 0.6])
R.fig("61_tuning_convergence.png", "Figure C2. Best fitness so far against evaluations (median over 10 seeds, shaded between the quartiles).", 6.2)
R.fig("62_tuning_seeds_boxplot.png", "Figure C3. CV macro-F1 on the shared 5 folds of the 10 winning settings per searcher.", 6.2)
hp = lambda m, v, a, b: pair.loc[(m, v, a, b), "p_holm"]
fits = [hp(m, "fitness", "random", s) for m in ("rbf", "lvq") for s in S[1:]]
adv = [mean.loc[(m, s), "fitness"] - mean.loc[(m, "random"), "fitness"] for m in ("rbf", "lvq") for s in S[1:]]
assert max(fits) < 0.05
V = "f1_macro_val_mean"
R.p("We used the Friedman test across all four searchers and the Wilcoxon signed-rank test for pairs, paired by seed, with Holm correction.")
R.bullets([
    ("On the search fitness, the metaheuristics win.", f"GA, PSO and GWO all beat random search for both models (Holm p = {max(fits):.3f} for every pair), but only by {min(adv):.3f} to {max(adv):.3f}."),
    ("On the shared 5 folds, the advantage disappears.", f"For RBF all four average {mean.loc[('rbf', 'pso'), V]:.3f} (Friedman p = {fried[('rbf', V)]:.2f}). For LVQ, GWO is not significantly better than random search (p = {hp('lvq', V, 'random', 'gwo'):.2f}), and random "
     f"search is better than PSO (p = {hp('lvq', V, 'random', 'pso'):.3f}). The small gain on 3 folds fits those folds and does not carry over."),
    ("Three settings are an easy search.", "Random search covers a three-dimensional space well with 300 points. Metaheuristics may help more in larger spaces, but we did not test that.")])
R.h("What tuning gains", 2)
fmt = lambda m, s: settings[m][s]
rows = [["RBF", NAME[s], f"{fmt('rbf', s)['n_centers']} centres, width {fmt('rbf', s)['width']:.2f}, ridge {fmt('rbf', s)['ridge']:.2g}", F(cv.loc[f'rbf-{s}|c'].f1_macro_val_mean), F(test.loc[f'rbf-{s}|c'].f1_macro)] for s in ["default", *S]]
rows += [["LVQ", NAME[s], f"{fmt('lvq', s)['n_prototypes']} per class, rate {fmt('lvq', s)['learning_rate']:.3f}, {fmt('lvq', s)['epochs']} epochs", F(cv.loc[f'lvq-{s}|c'].f1_macro_val_mean), F(test.loc[f'lvq-{s}|c'].f1_macro)] for s in ["default", *S]]
R.table(pd.DataFrame(rows, columns=["Model", "Tuned by", "Setting", "CV macro-F1", "Test macro-F1"]),
        "Table C4. Best setting per searcher (highest CV score of 10 seeds) on the 59 features. Test scores were computed once, after tuning ended.", [0.6, 1.1, 2.6, 0.85, 0.85])
R.bullets([
    ("RBF gains a lot:", f"CV macro-F1 rises from {F(cv.loc['rbf-default|c'].f1_macro_val_mean)} to {F(cv.loc['rbf-pso|c'].f1_macro_val_mean)} with PSO, and test macro-F1 from {F(test.loc['rbf-default|c'].f1_macro)} to {F(test.loc['rbf-pso|c'].f1_macro)}. All searchers agree on many centres (about 350 to 400), a width between 2.4 and "
     f"2.8 and a very weak ridge. Raising only the number of centres to 400 gives {F(rbfc.loc[('n_centers', 400)].val_mean)}, so the settings need to be tuned together."),
    ("LVQ gains little:", f"every searcher chose 1 prototype per class, and CV macro-F1 rises only from {F(cv.loc['lvq-default|c'].f1_macro_val_mean)} to at most {F(cv.loc[[f'lvq-{s}|c' for s in S]].f1_macro_val_mean.max())}. LVQ is limited by its distance measure, which tuning cannot change. Moving to LDA helps far more ({F(cv.loc['lvq-default|b'].f1_macro_val_mean)}).")])
R.h("Does the overfitting penalty help?", 2)
rows, P = [], {}
for m in ("rbf", "lvq"):
    w = win[(win.model == m) & (win.searcher == "pso")]
    g = w.groupby("penalty")
    for v in (V, "gap_f1_macro"):
        t = w.pivot(index="seed", columns="penalty", values=v); P[m, v] = (g[v].mean()[False], g[v].mean()[True], wilcoxon(t[True] - t[False]).pvalue)
    rows.append([m.upper(), *(x for v in (V, "gap_f1_macro") for x in (F(P[m, v][0]), F(P[m, v][1]), f"{P[m, v][2]:.3f}"))])
R.p("To test the penalty, PSO was run again with plain CV macro-F1 as the fitness, using the same 10 seeds.")
R.table(pd.DataFrame(rows, columns=["Model", "CV F1 without", "CV F1 with", "p", "Gap without", "Gap with", "p "]),
        "Table C5. PSO without and with the penalty: means over 10 seeds, Wilcoxon test paired by seed (not corrected for multiple tests).", [0.7, 1.0, 0.9, 0.6, 0.95, 0.85, 0.6])
R.fig("63_tuning_ablation.png", "Figure C4. PSO with and without the penalty: CV macro-F1 (left) and train-CV gap (right) over 10 seeds.", 6.2)
R.p(f"For RBF the penalty does what it was designed for: the gap falls from {F(P['rbf', 'gap_f1_macro'][0])} to {F(P['rbf', 'gap_f1_macro'][1])} (p = {P['rbf', 'gap_f1_macro'][2]:.3f}). It has a small cost, because CV macro-F1 also falls, from {F(P['rbf', V][0])} to {F(P['rbf', V][1])} (p = {P['rbf', V][2]:.3f}). For LVQ the gap "
    f"falls more, from {F(P['lvq', 'gap_f1_macro'][0])} to {F(P['lvq', 'gap_f1_macro'][1])}, with no loss in CV score, but with 10 seeds this is not significant (p = {P['lvq', 'gap_f1_macro'][2]:.2f}). No RBF winner is flagged as overfit even without the penalty, so on this data it is a safeguard and not a necessity.")
R.h("Limitations", 2)
low = sum(json.loads(s)["ridge"] < 0.0002 for s in on[on.model == "rbf"].params)
R.bullets([f"RBF search range: {low} of the 40 winning settings have a ridge below 0.0002, next to the lower limit of 0.0001, and some use nearly 400 centres, the upper limit. Better settings may lie outside the range. We did not extend it, because the test set has now been used.",
           "The settings in Table C4 are the best of 10 seeds, chosen on the same folds that report their CV score, so those CV scores are slightly optimistic. The means in Table C3 are the fairer comparison.",
           "The statistical tests compare the searchers on this dataset only."])
R.save("P2_C_sections.docx")
