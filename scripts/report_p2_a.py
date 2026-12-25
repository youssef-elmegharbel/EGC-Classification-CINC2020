"""Build report/sections/P2_A_sections.docx (Track A: RBF, feedback MLP, evaluation, other studies, conclusion).
Scores in tables and most of the text are read from results/models/p2/. Reads saved test predictions only; nothing is scored on
the test set here. merge_phase2_report.py numbers the sections, figures and tables.
Run:  python scripts/report_p2_a.py
"""
import sys

import pandas as pd

from report_p2_common import FIGS, MODELS, P2, ROOT, Report, load_scores

sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import evaluate as ev

cv, test, p1 = load_scores()
F = "{:.3f}".format
CV = cv.f1_macro_val_mean
pred = pd.read_parquet(P2 / "test_predictions.parquet")
curves = pd.read_csv(P2 / "rbf_setting_curves.csv").set_index(["param", "value"])
elman = pd.read_csv(P2 / "elman_grid.csv")
lc = pd.read_csv(P2 / "learning_curves.csv")
RBF, LVQB, ANF, ELM = "rbf-pso|c", "lvq-default|b", "anfis|b", "elman|a"
LABEL = {"elman|a": ("Elman (feedback MLP)", "all 131"), "rbf-default|c": ("RBF, default", "59 selected"),
         "rbf-random|c": ("RBF, random search", "59 selected"), "rbf-ga|c": ("RBF, GA", "59 selected"),
         "rbf-pso|c": ("RBF, PSO", "59 selected"), "rbf-gwo|c": ("RBF, GWO", "59 selected"),
         "lvq-default|c": ("LVQ, default", "59 selected"), "lvq-random|c": ("LVQ, random search", "59 selected"),
         "lvq-ga|c": ("LVQ, GA", "59 selected"), "lvq-pso|c": ("LVQ, PSO", "59 selected"),
         "lvq-gwo|c": ("LVQ, GWO", "59 selected"), "lvq-default|b": ("LVQ, default", "LDA (5)"), "anfis|b": ("ANFIS", "LDA (5)"),
         "lgbm|a": ("LightGBM*", "all 131"), "lgbm|c": ("LightGBM*", "59 selected"), "logreg|a": ("Logistic regression*", "all 131"),
         "logreg|c": ("Logistic regression*", "59 selected"), "mlp|a": ("MLP*", "all 131"), "mlp|b": ("MLP*", "LDA (5)"),
         "mlp|c": ("MLP*", "59 selected")}


def cm(name):
    d = pred[pred.name == name]
    return ev.confusion(d.y_true, d.y_pred)


# ---- figures of the CV-chosen RBF and the summary, from the saved test predictions
d = pred[pred.name == RBF]
fig = ev.confusion_figure(*cm(RBF), "RBF tuned with PSO: test set"); fig.savefig(FIGS / "57a_confusion_test_rbf-pso.png", dpi=150, bbox_inches="tight")
fig = ev.roc_figure(d.y_true, d[[f"proba_{c}" for c in ev.CLASS_ORDER]], ev.CLASS_ORDER, "RBF tuned with PSO, test set")
fig.savefig(FIGS / "57b_roc_test_rbf-pso.png", dpi=150, bbox_inches="tight")
bars = ["lgbm|a", "mlp|a", RBF, LVQB, "mlp|c", ANF, ELM, "rbf-default|c", "lvq-pso|c", "lvq-default|c"]
fig, ax = plt.subplots(figsize=(7.5, 4))
val = [(test if n in test.index else p1).loc[n] for n in bars]
ypos = range(len(bars))[::-1]
ax.barh(ypos, [v.f1_macro for v in val], color=["#b8bec9" if n in p1.index else "#2f6fb0" for n in bars])
ax.scatter([v.cv_f1_macro for v in val], ypos, color="k", s=22, zorder=3, label="5-fold CV")
for yy, v, n in zip(ypos, val, bars):
    ax.text(0.505, yy, F(v.f1_macro), va="center", color="black" if n in p1.index else "white", fontsize=9, fontweight="bold")
ax.set(yticks=list(ypos), yticklabels=[", ".join(LABEL[n]).replace("*", "") for n in bars], xlim=(0.5, 0.85), xlabel="Macro-F1 (axis starts at 0.5)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#2f6fb0", label="Phase 2, test"), Patch(color="#b8bec9", label="Phase 1, test"),
                   plt.Line2D([], [], marker="o", ls="", color="k", ms=5, label="5-fold CV")], loc="upper center",
          bbox_to_anchor=(0.4, 1.12), ncol=3, fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(FIGS / "57c_test_summary.png", dpi=150, bbox_inches="tight"); plt.close("all")

R = Report()
# =================================================================== RBF and Elman
R.h("RBF Network and Feedback MLP")
R.p("Phase 1 covered the feedforward MLP. This section adds two more neural networks: a radial basis function (RBF) network and a "
    "feedback (recurrent) MLP. Both are written by us, follow the scikit-learn interface and are scored with the same folds and "
    "metrics as the Phase 1 models.")
R.h("RBF network", 2)
R.p("An RBF network has one hidden layer. Each hidden unit has a centre and responds to the distance between the record and that "
    "centre: h_j(x) = exp(-||x - c_j||² / (2σ²)). The response is close to 1 near the centre and falls to 0 far away. The output is a "
    "weighted sum of the responses, one score per class, and the highest score gives the class. Our version (src/rbf.py) follows "
    "the two-stage training of Moody and Darken (1989):")
R.bullets([("Centres:", "K-means places the hidden units on the training records."),
           ("Width:", "all units share one σ, equal to the width setting times the mean distance from a centre to its nearest other centre."),
           ("Output weights:", "ridge regression solves them in one step, so there is no backpropagation. Balanced class weights are used.")])
R.p("The input is feature set (c), the 59 features from Section 6, imputed, standardised and clipped at ±5 standard deviations. We "
    "checked the code in two ways: the output weights equal scikit-learn's Ridge on the same hidden layer, and the network separates two "
    "rings that no straight line can separate.")
a, b = curves.loc[("n_centers", 20)], curves.loc[("n_centers", 400)]
w = curves.loc["width"].val_mean
R.p(f"Figure A1 changes one setting at a time from the default (100 centres, width 1, ridge 1). More centres help all the way: CV macro-F1 rises "
    f"from {F(a.val_mean)} with 20 centres to {F(b.val_mean)} with 400, and the train-CV gap stays small ({F(b.train_mean - b.val_mean)}). Width matters "
    f"most. At 0.1 the score is only {F(w[0.1])}, because a new record activates almost no unit; at 10 it falls to {F(w[10.0])}, because all units "
    "respond alike. These settings interact, so they are tuned together in the metaheuristic tuning section.")
R.fig(["50a_rbf_curve_n_centers.png", "50b_rbf_curve_width.png"], "Figure A1. RBF on set (c): macro-F1 against the number of centres (left) and the width (right).", 6.2)

R.h("Feedback MLP (Elman network)", 2)
R.p("A feedforward MLP sends information in one direction only. In an Elman network (Elman, 1990) the hidden layer also receives its own "
    "previous output: h[t] = tanh(W_in x[t] + W_back h[t-1] + b). It therefore needs a sequence. We read the 12 ECG leads as 12 steps "
    "of 8 features each (amplitudes, spread, shape and energy). The other 35 features (rhythm, intervals, spectrum, wavelets, age and "
    "sex) belong to no lead and join before the output layer.")
R.p("The network (src/elman.py, PyTorch) is trained by backpropagation through the 12 steps with Adam, dropout and class-weighted "
    "cross-entropy. It stops when the loss on 10% of the training data has not improved for 15 epochs, and the best epoch is kept. With "
    "the same weights, our loop gives the same output as PyTorch's built-in Elman layer.")
bal = elman[elman.class_weight == "balanced"]; none = elman[elman.class_weight == "none"].iloc[0]
best = bal.loc[bal.f1_macro_val_mean.idxmax()]
R.p(f"We tried 16 to 128 hidden units with three weight decays. The best setting is 32 units with weight decay 0.01 (CV macro-F1 "
    f"{F(best.f1_macro_val_mean)}). Larger networks did not help: with weak weight decay they only raised the training score, and with strong weight decay (0.1) every size underperformed. Without class weights the "
    f"best setting scores {F(none.f1_macro_val_mean)}. One limit is built in: the steps are leads, not moments in time, and their order is a "
    "convention. Feedback has less to offer here than on a real time series.")
R.fig("51_elman_training.png", "Figure A2. Elman network: training and validation loss, with the epoch that early stopping kept.", 4.0)

R.h("Comparison with the feedforward MLP", 2)
rows = []
for n in ["mlp|a", ELM, "mlp|c", "rbf-default|c", RBF]:
    s = (test if n in test.index else p1).loc[n]
    rows.append([*LABEL[n], F(s.cv_f1_macro), F(s.train_f1_macro - s.cv_f1_macro), F(s.f1_macro), F(s.accuracy)])
R.table(pd.DataFrame(rows, columns=["Model", "Features", "CV macro-F1", "Train-CV gap", "Test macro-F1", "Test accuracy"]),
        "Table A1. MLP (feedforward), Elman (feedback) and RBF networks. * = Phase 1 model.", [1.7, 1.0, 0.85, 0.85, 0.9, 0.8])
R.bullets([
    ("Feedback against feedforward:", f"on all 131 features the Elman network scores {F(test.loc[ELM].f1_macro)} on the test set and the MLP {F(p1.loc['mlp|a'].f1_macro)}. "
     f"The Elman network overfits far less (gap {F(cv.loc[ELM].gap_f1_macro)} against {F(p1.loc['mlp|a'].train_f1_macro - p1.loc['mlp|a'].cv_f1_macro)}). The two also differ in size and class weights, "
     "so this comparison does not isolate the effect of the feedback connection."),
    ("RBF against MLP:", f"on the same 59 features the default RBF is clearly below the MLP ({F(test.loc['rbf-default|c'].f1_macro)} against {F(p1.loc['mlp|c'].f1_macro)}). After tuning it "
     f"reaches {F(test.loc[RBF].f1_macro)}, level with the MLP, and its gap is less than half as large."),
    ("Local against global:", "an RBF unit reacts only to records near its centre, while an MLP unit reacts to a weighted sum of all inputs. The RBF "
     "network therefore needs many units to cover 59 dimensions, but it trains without backpropagation.")])

# =================================================================== evaluation
R.h("Evaluation of the Phase 2 Models")
R.h("Protocol", 2)
R.p("The protocol is the one from Section 8: a stratified 80/20 split, 5 stratified folds inside the 80%, and every imputer, scaler, "
    "reducer and model fit on training folds only. Accuracy, error rate, precision, recall, F1 and ROC-AUC are reported, and models are "
    f"ranked by macro-F1. After all settings were final, each of the {len(test)} Phase 2 models was refit on the full 80% and scored once on the 1,309 test "
    "records. A log in the code refuses a second score. No setting was changed after that.")
R.h("Cross-validation", 2)
pm = lambda r, m: f"{r[m + '_val_mean']:.3f} ± {r[m + '_val_std']:.3f}"
order = cv.sort_values("f1_macro_val_mean", ascending=False).index
R.table(pd.DataFrame([[*LABEL[n], pm(cv.loc[n], "accuracy"), pm(cv.loc[n], "f1_macro"), pm(cv.loc[n], "roc_auc_macro"), F(cv.loc[n].f1_macro_train_mean),
                       F(cv.loc[n].gap_f1_macro), cv.loc[n].flag] for n in order],
                     columns=["Model", "Features", "Accuracy", "Macro-F1", "ROC-AUC", "Train F1", "Gap", "Flag"]),
        "Table A2. 5-fold cross-validation on the training 80% (mean ± standard deviation).", [1.4, 0.85, 0.95, 0.95, 0.95, 0.5, 0.45, 0.4], 8)
R.p(f"The four tuned RBF networks lead ({F(CV['rbf-gwo|c'])} to {F(CV[RBF])}), followed by LVQ on LDA ({F(CV[LVQB])}) and ANFIS ({F(CV[ANF])}). The differences "
    "between the top models are smaller than the spread over folds. The dummy baseline scores 0.166, so every model learns far more than chance.")
R.h("Test set", 2)
allt = pd.concat([test, p1.loc[["lgbm|a", "lgbm|c", "logreg|a", "logreg|c", "mlp|a", "mlp|b", "mlp|c"]]]).sort_values("f1_macro", ascending=False)
R.table(pd.DataFrame([[*LABEL[n], *(F(r[c]) for c in ["accuracy", "error_rate", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro", "cv_f1_macro"])]
                      for n, r in allt.iterrows()],
                     columns=["Model", "Features", "Accuracy", "Error rate", "Precision", "Recall", "F1", "ROC-AUC", "CV F1"]),
        "Table A3. 20% test set (1,309 records), each model scored once. Precision, recall, F1 and ROC-AUC are macro averages. * = Phase 1 model.",
        [1.45, 0.85, 0.65, 0.55, 0.65, 0.5, 0.45, 0.6, 0.5], 8)
dif = (test.f1_macro - test.cv_f1_macro)
R.fig("57c_test_summary.png", "Figure A3. Test macro-F1 (bars) and CV macro-F1 (dots) of the main models.", 5.8)
R.bullets([
    ("Best Phase 2 models:", f"RBF tuned with PSO on 59 features ({F(test.loc[RBF].f1_macro)}) and default LVQ on LDA ({F(test.loc[LVQB].f1_macro)}). RBF tuned with GWO has a slightly higher "
     f"test score ({F(test.loc['rbf-gwo|c'].f1_macro)}), but we report PSO because CV chose it. Choosing by test score would make the test set part of the tuning."),
    ("Phase 1 comparison:", f"LightGBM stays the best model overall ({F(p1.loc['lgbm|a'].f1_macro)} on all features, {F(p1.loc['lgbm|c'].f1_macro)} on the same 59 features as the RBF)."),
    ("CV was a fair guide:", f"every test score is within {dif.abs().max():.3f} of its CV score. The largest drop is the default LVQ on 59 features.")])
R.h("Does tuning help on the test set? McNemar's test", 2)
from scipy.stats import binomtest
from src.tuning import SEARCHERS, holm
wide = pred.pivot(index="record_id", columns="name", values="y_pred"); truth = pred.drop_duplicates("record_id").set_index("record_id").y_true.loc[wide.index]
mrows, ph = [], {}
for m in ("rbf", "lvq"):
    res = []
    for s in SEARCHERS:
        x, z = wide[f"{m}-{s}|c"] == truth, wide[f"{m}-default|c"] == truth
        i, j = int((x & ~z).sum()), int((z & ~x).sum()); res.append((s, i, j, binomtest(i, i + j).pvalue))
    ph[m] = holm([r[3] for r in res])
    for r, q in zip(res, ph[m]):
        mrows.append([m.upper(), {"random": "Random search"}.get(r[0], r[0].upper()), r[1], r[2], "< 0.001" if q < 0.001 else f"{q:.2f}"])
assert ph["rbf"].max() < 0.001 and ph["lvq"].min() > 0.05
R.p("McNemar's test (McNemar, 1947) compares two models on the same records. Only records that exactly one of them classifies correctly count. If the "
    "models were equally good, those records would split evenly. The p-values are Holm-corrected within each model.")
R.table(pd.DataFrame(mrows, columns=["Model", "Tuned by", "Only tuned correct", "Only default correct", "Holm p"]),
        "Table A4. McNemar's test, tuned against default settings on the 59 features.", [0.9, 1.3, 1.4, 1.4, 0.9])
R.p(f"Tuning improves the RBF network significantly with every searcher. For LVQ no searcher makes a significant difference. LVQ's macro-F1 does rise "
    f"from {F(test.loc['lvq-default|c'].f1_macro)} to {F(test.loc[[f'lvq-{s}|c' for s in SEARCHERS]].f1_macro.min())}-{F(test.loc[[f'lvq-{s}|c' for s in SEARCHERS]].f1_macro.max())}, but the test compares correct records, not macro-F1. We tested only tuned against default. "
    "Differences between other models, including those with Phase 1, have no significance test.")

R.h("Confusion matrices and classes", 2)
pc = pd.read_csv(MODELS / "per_class_final.csv", index_col=0).f1
tab = pd.DataFrame({n: ev.per_class_table(g.y_true, g.y_pred).f1 for n, g in pred[pred.name.isin([RBF, LVQB, ANF, ELM])].groupby("name")})
R.table(pd.DataFrame([[c, F(pc[c]), *(F(tab.loc[c, n]) for n in (RBF, LVQB, ANF, ELM))] for c in ev.CLASS_ORDER],
                     columns=["Class", "LightGBM* (all 131)", "RBF, PSO (59)", "LVQ (LDA)", "ANFIS (LDA)", "Elman (all 131)"]),
        "Table A5. F1 per class on the test set.", [0.8, 1.2, 1.05, 0.95, 0.95, 1.1])
r, rn = cm(RBF); l, ln = cm(LVQB)
R.fig("57a_confusion_test_rbf-pso.png", "Figure A4. RBF tuned with PSO, test set: counts (left) and share of each true class (right).")
R.fig("55d_confusion_test_lvq-default.png", "Figure A5. LVQ on LDA, test set: counts (left) and share of each true class (right).")
R.bullets([
    ("AF and RBBB are easiest", "for every model. AF has irregular beats and RBBB a wide QRS, and both are measured directly by our features."),
    ("PAC, IAVB and SB are hardest.", f"PAC is a few early beats in an otherwise normal record, and most of our features are averages over the record, so a single early beat is "
     f"hidden. The RBF sends {r.loc['PAC', 'NSR']} of {r.loc['PAC'].sum()} PAC records to NSR and {r.loc['PAC', 'IAVB']} to IAVB. IAVB differs from NSR mainly in the PR interval, which depends on finding the P wave."),
    ("Balanced weights change the type of error.", f"The RBF network uses class weights and finds {rn.loc['SB', 'SB']:.0%} of SB records, but calls {r.loc['NSR', 'SB']} NSR records SB. LVQ has no class "
     f"weights: it finds {ln.loc['SB', 'SB']:.0%} of SB and makes {l.loc['NSR', 'SB']} such errors. The weights are the likely reason, but we did not test this separately."),
    ("Caution on SB:", "every SB record comes from the Georgia database, so part of this score may reflect the hospital and not the rhythm.")])
R.fig(["57b_roc_test_rbf-pso.png", "56d_roc_test_lvq-default.png"], "Figure A6. One-vs-rest ROC curves on the test set: RBF tuned with PSO (left) and LVQ on LDA (right).", 4.8)

R.h("Overfitting and underfitting", 2)
end = lambda n, c: lc[lc.name == n].iloc[-1][c]
start = lambda n, c: lc[lc.name == n].iloc[0][c]
assert (cv.flag == "ok").all()
R.p(f"A model is flagged as overfit if its train macro-F1 is more than 0.10 above its CV macro-F1, and as underfit if both are within 0.05 of the dummy baseline. No "
    f"Phase 2 model is flagged: the largest gap is {F(cv.gap_f1_macro.max())}. In Phase 1, five of the six models on all features were flagged. The Phase 2 networks are smaller "
    "or strongly constrained, so they memorise less.")
R.p(f"The learning curves (Figure A7) show what limits each model. For the default RBF, train and CV almost meet ({F(end('rbf-default|c', 'train_mean'))} and {F(end('rbf-default|c', 'val_mean'))}), so 100 centres are too few, not "
    f"the data. Tuning confirms this: every searcher chose at least 345 centres. For ANFIS, CV rises from {F(start(ANF, 'val_mean'))} to {F(end(ANF, 'val_mean'))} as records are added, and LVQ and the Elman network also still "
    "rise slightly, so more data would help them a little.")
R.fig("52_learning_curves.png", "Figure A7. Learning curves: train and 5-fold CV macro-F1 against the number of training records.", 6.3)
R.h("Limitations", 2)
R.bullets(["There are no patient identifiers, so records from one patient may be in both the training and the test part.",
           "The test set comes from the same databases as the training data. The scores do not show how the models would do in a new hospital.",
           "The tuned settings were picked on the same 5 folds that give the CV scores, so those CV scores are slightly optimistic. The test scores are not affected.",
           "The RBF and LVQ scores used for ROC-AUC rank the classes but are not calibrated probabilities."])

# =================================================================== other studies
R.h("Comparison with Other Studies")
R.p("Section 6.8 compares our work with large ECG studies, most of them deep networks. Here we add studies that use the same model families as Phase 2.")
rw = pd.read_csv(P2 / "related_work.csv")
rw.loc[len(rw)] = ["This work, RBF", "CinC 2020 subset, 6,541 12-lead records", "RBF network tuned with PSO, 59 features", "6 diagnoses", f"Accuracy {test.loc[RBF].accuracy:.1%}, macro-F1 {F(test.loc[RBF].f1_macro)}"]
rw.loc[len(rw)] = ["This work, LVQ", "same", "LVQ on 5 LDA components", "6 diagnoses", f"Accuracy {test.loc[LVQB].accuracy:.1%}, macro-F1 {F(test.loc[LVQB].f1_macro)}"]
R.table(rw, "Table A6. ECG studies with RBF, LVQ, ANFIS and Elman networks. Results are quoted from the abstracts.", [1.15, 1.25, 1.6, 0.85, 1.35], 8)
R.p("The scores cannot be ranked against each other. The other studies label single heartbeats, while we label a whole recording. Most of them use the MIT-BIH "
    "database or other PhysioBank records, while ours come from six databases with different devices. Accuracy also depends on the class mix: when one beat type is rare, a "
    "high accuracy is easy to reach. In Liu et al. (2015), accuracy is 98.90% but sensitivity is 90.26%, which is why we rank by macro-F1.")
R.p("Two points still carry over. Korürek and Doğan (2010) also used PSO to build an RBF network, and report a smaller network with no loss in performance. Our tuning "
    "searched for a better score instead of a smaller network, and chose more centres than the default. ANFIS and Elman networks have been used on ECG before with small sets of "
    "derived features, as we do here with LDA components for ANFIS.")

# =================================================================== conclusion
R.h("Conclusion")
R.p("This project classified six heart conditions from 12-lead ECG records using hand-crafted features and classical models. Across both phases, the main findings are:")
R.bullets([
    ("Best model:", f"LightGBM on all 131 features, with test accuracy {F(p1.loc['lgbm|a'].accuracy)} and macro-F1 {F(p1.loc['lgbm|a'].f1_macro)}."),
    ("Best Phase 2 models:", f"RBF tuned with PSO ({F(test.loc[RBF].f1_macro)}) and LVQ on LDA ({F(test.loc[LVQB].f1_macro)}). ANFIS on LDA reaches {F(test.loc[ANF].f1_macro)} and gives readable rules. They stay below LightGBM but overfit much less."),
    ("Fewer features are enough:", f"LightGBM loses only {p1.loc['lgbm|a'].f1_macro - p1.loc['lgbm|c'].f1_macro:.3f} macro-F1 with 59 features. LDA with 5 dimensions lets even simple models such as LVQ do well."),
    ("Tuning depends on the model:", f"it raises RBF from {F(test.loc['rbf-default|c'].f1_macro)} to {F(test.loc[RBF].f1_macro)}, a significant gain, but does little for LVQ. GA, PSO and GWO gave no better final score than random search with the same budget."),
    ("Clustering alone is not enough:", "the diagnoses do not form natural groups. Clusters match them moderately well only after LDA, which uses the labels."),
    ("Hardest classes:", "PAC and IAVB, because their signs are short or subtle and record-level averages hide them.")])
R.p("The main limits are the missing patient identifiers, the link between diagnosis and hospital, and the restriction to records with one diagnosis. Useful next steps are "
    "testing on a hospital left out of training, adding beat-level features for PAC, and extending the task to several diagnoses per record.")

R.h("References (Phase 2)")
for t in ["Bezdek, J. C., Ehrlich, R., Full, W. (1984). FCM: The fuzzy c-means clustering algorithm. Computers & Geosciences, 10(2-3), 191-203.",
          "Elman, J. L. (1990). Finding structure in time. Cognitive Science, 14(2), 179-211.",
          "Jang, J.-S. R. (1993). ANFIS: Adaptive-network-based fuzzy inference system. IEEE Transactions on Systems, Man, and Cybernetics, 23(3), 665-685.",
          "Kennedy, J., Eberhart, R. (1995). Particle swarm optimization. Proceedings of ICNN'95, 4, 1942-1948.",
          "Kohonen, T. (1990). The self-organizing map. Proceedings of the IEEE, 78(9), 1464-1480.",
          "Korürek, M., Doğan, B. (2010). ECG beat classification using particle swarm optimization and radial basis function neural network. Expert Systems with Applications, 37(12), 7563-7569.",
          "Liu, X., Du, H., Wang, G., Zhou, S., Zhang, H. (2015). Automatic diagnosis of premature ventricular contraction based on Lyapunov exponents and LVQ neural network. Computer Methods and Programs in Biomedicine, 122(1), 47-55.",
          "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), 153-157.",
          "Mirjalili, S., Mirjalili, S. M., Lewis, A. (2014). Grey Wolf Optimizer. Advances in Engineering Software, 69, 46-61.",
          "Moody, J., Darken, C. J. (1989). Fast learning in networks of locally-tuned processing units. Neural Computation, 1(2), 281-294.",
          "Perez Alday, E. A., et al. (2020). Classification of 12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020. Physiological Measurement, 41(12), 124003.",
          "Übeyli, E. D. (2009a). Adaptive neuro-fuzzy inference system for classification of ECG signals using Lyapunov exponents. Computer Methods and Programs in Biomedicine, 93(3), 313-321.",
          "Übeyli, E. D. (2009b). Combining recurrent neural networks with eigenvector methods for classification of ECG beats. Digital Signal Processing, 19(2), 320-329.",
          "Whitley, D. (1994). A genetic algorithm tutorial. Statistics and Computing, 4(2)."]:
    R.p(t)
R.save("P2_A_sections.docx")
