# %% [markdown]
"""
# Section 1: SVM model selection (Task 1c) and Report analysis (Task 3)

This notebook contains

1. **Task 1(c)** - the stratified 5-fold cross-validated grid search over kernel, C, gamma and
   class weights for the one-vs-one (OvO) and one-vs-all (OvA) SVM classifiers implemented in
   `50_classifier_ovo.py` / `50_classifier_ova.py` (the classes are imported from those very files,
   so what is evaluated here is exactly what the scripts run).
2. **Task 3(a)-(e)** - all three models (OvO, OvA, random forest from `rf_from_scratch.py`) are
   evaluated on the *same* stratified 5-fold split (`random_state=42`), followed by the class
   imbalance experiments, validation curves, confusion matrices, OvO-vs-OvA comparison with
   bootstrap CI and McNemar's test, and the baseline comparison with significance tests.

All plots are saved to `figures/section1/` and the numbers to `build/section1_results.json`, from
which `50_report_1.pdf` is produced.
"""

# %%
import importlib.util, json, time, warnings, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from sklearn.dummy import DummyClassifier
from preprocess_common import build_preprocessor, FEATURE_COLS, TARGET
from rf_from_scratch import RandomForest
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


ovo_mod = load_module("50_classifier_ovo.py", "ovo50")
ova_mod = load_module("50_classifier_ova.py", "ova50")
OneVsOneSVM, OneVsAllSVM = ovo_mod.OneVsOneSVM, ova_mod.OneVsAllSVM
print("OvO params in script:", ovo_mod.BEST_PARAMS)
print("OvA params in script:", ova_mod.BEST_PARAMS)

RNG = 42
train = pd.read_csv("Customer_train.csv")
X_raw, y = train[FEATURE_COLS], train[TARGET].values
CLASSES = np.array(list("ABCD"))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
FOLDS = list(skf.split(X_raw, y))
print("class counts:", dict(zip(*np.unique(y, return_counts=True))), "majority rate = %.4f" % (y == "A").mean())
RESULTS = {}


def cv_oof(make_model, folds=FOLDS, return_scores=False, resample=None):
    """Out-of-fold predictions with preprocessing fitted inside each fold.
    resample: optional function (X, y, rng) -> (X, y) applied to the training part only."""
    oof = np.empty(len(y), dtype=object)
    scores = None
    train_acc = []
    for k, (tr, va) in enumerate(folds):
        pre = build_preprocessor()
        Xtr, Xva = pre.fit_transform(X_raw.iloc[tr]), pre.transform(X_raw.iloc[va])
        ytr = y[tr]
        if resample is not None:
            Xtr, ytr = resample(Xtr, ytr, np.random.default_rng(RNG + k))
        m = make_model(k).fit(Xtr, ytr)
        oof[va] = m.predict(Xva)
        train_acc.append(accuracy_score(ytr, m.predict(Xtr)))
        if return_scores and hasattr(m, "decision_function"):
            if scores is None:
                scores = np.zeros((len(y), len(CLASSES)))
            scores[va] = m.decision_function(Xva)
    out = dict(oof=oof, acc=accuracy_score(y, oof), macro_f1=f1_score(y, oof, average="macro"),
               train_acc=float(np.mean(train_acc)))
    if return_scores:
        out["scores"] = scores
    return out

# %% [markdown]
"""
## Task 1(c) - Hyper-parameter search with stratified 5-fold cross-validation

**Search grid** (identical for OvO and OvA, 36 configurations each, 72 in total):

| hyper-parameter | values |
|---|---|
| kernel | linear, rbf, poly (degree 3) |
| C | 0.1, 1, 10 |
| gamma (rbf only) | scale (= 1 / (p * Var(X))), 0.01, 0.1, 1.0 |
| class_weight | none, balanced (w_c = n / (K * n_c), applied to the *binary* problem of each SVM) |

Every configuration is scored by the mean and standard deviation over the 5 folds of **accuracy**
and **macro-F1**. The preprocessing pipeline is re-fitted inside every fold, so no information
from the validation fold leaks into imputation / scaling.

**Selection criterion: macro-F1.** The classes are imbalanced (A 31.6 %, D 29.8 %, B 21.3 %,
C 17.4 %) and the sales team needs all four segments, not just the big ones. Configurations
without class weights obtain a slightly higher accuracy by rarely predicting B and C (their
macro-F1 collapses to ~0.21), which is useless in practice.
"""

# %%
GRID = []
for cw in [None, "balanced"]:
    for C in [0.1, 1, 10]:
        GRID.append(dict(kernel="linear", C=C, gamma="scale", class_weight=cw))
        for g in ["scale", 0.01, 0.1, 1.0]:
            GRID.append(dict(kernel="rbf", C=C, gamma=g, class_weight=cw))
        GRID.append(dict(kernel="poly", C=C, gamma="scale", class_weight=cw))
rows = []
t0 = time.time()
for method, cls in [("OvO", OneVsOneSVM), ("OvA", OneVsAllSVM)]:
    for p in GRID:
        accs, f1s = [], []
        for tr, va in FOLDS:
            pre = build_preprocessor()
            Xtr, Xva = pre.fit_transform(X_raw.iloc[tr]), pre.transform(X_raw.iloc[va])
            pr = cls(**p).fit(Xtr, y[tr]).predict(Xva)
            accs.append(accuracy_score(y[va], pr)); f1s.append(f1_score(y[va], pr, average="macro"))
        rows.append(dict(method=method, **p, acc_mean=np.mean(accs), acc_std=np.std(accs),
                         f1_mean=np.mean(f1s), f1_std=np.std(f1s)))
print(f"grid search finished in {time.time()-t0:.0f}s")
grid = pd.DataFrame(rows); grid["class_weight"] = grid["class_weight"].fillna("none")
grid.to_csv("build/svm_grid_results.csv", index=False)
best = {m: grid[grid.method == m].sort_values("f1_mean", ascending=False).iloc[0] for m in ["OvO", "OvA"]}
for m, b in best.items():
    print(f"best {m}: kernel={b.kernel}, C={b.C}, gamma={b.gamma}, class_weight={b.class_weight} -> "
          f"acc {b.acc_mean:.4f} +- {b.acc_std:.4f}, macro-F1 {b.f1_mean:.4f} +- {b.f1_std:.4f}")
grid.round(4).sort_values(["method", "f1_mean"], ascending=[True, False]).reset_index(drop=True)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, m in zip(axes, ["OvO", "OvA"]):
    g = grid[(grid.method == m) & (grid.kernel == "rbf")].copy()
    g["gamma"] = g["gamma"].astype(str)
    piv = g.pivot_table(index=["class_weight", "C"], columns="gamma", values="f1_mean")
    im = ax.imshow(piv.values, cmap="viridis", vmin=grid.f1_mean.min(), vmax=grid.f1_mean.max())
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([f"{cw}, C={C}" for cw, C in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xlabel("gamma"); ax.set_title(f"{m} rbf kernel - CV macro-F1")
plt.colorbar(im, ax=axes, fraction=0.025); plt.savefig("figures/section1/svm_grid_heatmap.png", bbox_inches="tight"); plt.show()

# %% [markdown]
"""
The selected configurations are hard-coded as `BEST_PARAMS` in the two classifier scripts
(OvO: rbf, C = 10, gamma = scale, balanced; OvA: rbf, C = 1, gamma = 0.1, balanced). Note how flat
the landscape is: differences between neighbouring configurations (~0.01) are smaller than the
fold-to-fold standard deviation (~0.015-0.02), so the choice is not critical - the signal in the
data, not the hyper-parameters, is the bottleneck.
"""

# %% [markdown]
"""
## Task 3 - Common evaluation of the three models on the same folds

`OvO`, `OvA` (best SVM configurations) and the random forest (`rf_from_scratch.RandomForest`,
200 trees, the depth selected in `50_random_forest.ipynb`) are run through the same 5 folds.
"""

# %%
rf_summary = json.load(open("build/rf_summary.json"))
BEST_DEPTH = None if rf_summary["best_depth"] == "None" else int(rf_summary["best_depth"])
OVO_P, OVA_P = ovo_mod.BEST_PARAMS, ova_mod.BEST_PARAMS
MODELS = {
    "OvO SVM": lambda k: OneVsOneSVM(**OVO_P),
    "OvA SVM": lambda k: OneVsAllSVM(**OVA_P),
    "Random forest": lambda k: RandomForest(n_estimators=200, max_depth=BEST_DEPTH, random_state=RNG + k),
}
OOF = {}
for name, mk in MODELS.items():
    t0 = time.time()
    OOF[name] = cv_oof(mk, return_scores=True)
    print(f"{name:14s} acc={OOF[name]['acc']:.4f} macro-F1={OOF[name]['macro_f1']:.4f} train-acc={OOF[name]['train_acc']:.3f} ({time.time()-t0:.0f}s)")
pd.DataFrame({n: {"CV accuracy": r["acc"], "CV macro-F1": r["macro_f1"], "train accuracy": r["train_acc"]} for n, r in OOF.items()}).T.round(4)

# %% [markdown]
"""
## 3(a) Class imbalance and the one-vs-all decomposition

**Why imbalance hurts multiclass classifiers.** A classifier trained to minimise *total* error can
reach a low error by favouring the frequent classes: a wrong prediction on a rare class costs the
same as on a common one, but there are fewer of them. Accuracy then hides that the rare classes
are hardly ever predicted (low recall for B and C here), which is exactly what the sales team
cannot afford - each segment has its own outreach strategy.

**Interaction with one-vs-all.** OvA *manufactures* imbalance even from balanced data: the binary
problem "class c vs. rest" has a positive:negative ratio of roughly 1:(K-1); here it is 1:4.7 for
segment C. Each binary SVM is therefore pushed towards the negative side: its decision scores are
shifted so that most rows are negative for *every* classifier and the final argmax is decided
among negative scores. The four SVMs are also trained on *differently* imbalanced problems, so
their decision values are not on the same scale, which is the second weakness of OvA. OvO trains
each SVM only on the two classes involved (ratios at most 580:320 = 1.8:1 here), so it is far less
affected; but its votes do not see the global class frequencies either.

**Mitigation strategies, especially for small data sets.**
1. *Cost-sensitive learning / class weights* (`class_weight='balanced'`, w_c proportional to 1/n_c):
   changes the loss, not the data - no information is thrown away, no synthetic rows are invented.
   This is the first thing to try with a small data set.
2. *Resampling inside the folds*: random over-sampling of minority classes (or SMOTE) or
   under-sampling of the majority. Under-sampling wastes scarce rows; over-sampling duplicates them
   and makes kernel SVMs prone to over-fitting the duplicates. Resampling must happen *after* the
   train/validation split or the CV estimate becomes optimistic.
3. *Stratified cross-validation* so that every fold keeps the class proportions (used throughout).
4. *Threshold / score calibration per class* for OvA (e.g. Platt scaling or shifting the per-class
   bias), and choosing the *decomposition* (OvO instead of OvA).
5. *Evaluate with the right metric*: macro-F1 / balanced accuracy instead of accuracy, so that model
   selection does not silently prefer the degenerate majority predictor.

**Experiments** (all with the same folds):
* E1: class weights off vs. on for OvO and OvA - per-class recall, accuracy and macro-F1.
* E2: the OvA "all negative" effect - fraction of validation rows for which *no* binary SVM
  outputs a positive decision score.
* E3: random over-sampling of the minority classes inside the folds vs. class weights.
"""

# %%
def per_class_recall(oof):
    _, r, _, _ = precision_recall_fscore_support(y, oof, labels=CLASSES, zero_division=0)
    return dict(zip(CLASSES, r.round(3)))


def oversample(X, yy, rng):
    counts = pd.Series(yy).value_counts(); n_max = counts.max()
    idx = []
    for c in counts.index:
        ci = np.flatnonzero(yy == c)
        idx.append(np.concatenate([ci, rng.choice(ci, n_max - len(ci), replace=True)]))
    idx = np.concatenate(idx)
    return X[idx], yy[idx]


exp_rows = []
for name, cls, P in [("OvO", OneVsOneSVM, OVO_P), ("OvA", OneVsAllSVM, OVA_P)]:
    for cw in [None, "balanced"]:
        r = cv_oof(lambda k: cls(**{**P, "class_weight": cw}), return_scores=True)
        all_neg = float(np.mean((r["scores"] < 0).all(axis=1))) if name == "OvA" else np.nan
        exp_rows.append(dict(model=name, strategy=f"class_weight={cw}", acc=r["acc"], macro_f1=r["macro_f1"],
                             **{f"recall_{c}": v for c, v in per_class_recall(r["oof"]).items()}, frac_all_negative=all_neg))
    r = cv_oof(lambda k: cls(**{**P, "class_weight": None}), resample=oversample, return_scores=True)
    all_neg = float(np.mean((r["scores"] < 0).all(axis=1))) if name == "OvA" else np.nan
    exp_rows.append(dict(model=name, strategy="random over-sampling (in-fold), no weights", acc=r["acc"], macro_f1=r["macro_f1"],
                         **{f"recall_{c}": v for c, v in per_class_recall(r["oof"]).items()}, frac_all_negative=all_neg))
imb = pd.DataFrame(exp_rows)
RESULTS["imbalance_experiment"] = imb.round(4).to_dict(orient="records")
imb.round(4)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.12; xs = np.arange(len(CLASSES))
for i, (_, row) in enumerate(imb.iterrows()):
    ax.bar(xs + (i - 2.5) * w, [row[f"recall_{c}"] for c in CLASSES], w, label=f"{row.model}: {row.strategy}")
ax.set_xticks(xs); ax.set_xticklabels([f"{c} (n={np.sum(y==c)})" for c in CLASSES]); ax.set_ylabel("CV recall")
ax.set_title("Per-class recall: effect of class weights / over-sampling"); ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.savefig("figures/section1/imbalance_recall.png"); plt.show()

# %% [markdown]
"""
**Reading the experiment.** Without class weights both decompositions obtain a *higher accuracy*
but a *much lower macro-F1*: recall on the minority classes B and C drops to a few percent while
recall on A and D is inflated - the classifier has effectively learnt the prior. With
`class_weight='balanced'` the recall becomes roughly even across the four classes at the price of
1-2 accuracy points. For OvA, the "fraction of rows for which all four binary SVMs are negative"
is very high without weights (the 1:3-5 imbalance pushes every hyperplane towards the positive
class) and drops with balanced weights, confirming the mechanism described above. Random
over-sampling gives a similar balancing effect to class weights, but it quadruples the number of
duplicated rows a kernel SVM must fit and gives no better macro-F1, so for a small data set we
prefer the cost-sensitive (class-weight) approach.
"""

# %% [markdown]
"""
## 3(b) Hyper-parameters and over-/under-fitting; validation curves

**SVM.**
* *C* is the inverse regularisation strength: large C penalises every margin violation heavily, so
  the SVM fits the training points closely (narrow margin, many support vectors -> over-fitting,
  large train-CV gap); small C tolerates violations, giving a smooth boundary (under-fitting if too
  small).
* *gamma* (rbf) is the inverse width of the Gaussian kernel: large gamma -> each support vector
  influences only its immediate neighbourhood, the decision surface can wrap around individual
  training points (training accuracy -> 100 %, CV accuracy collapses to the majority rate);
  small gamma -> the kernel is almost flat, the model degenerates to something close to linear
  (under-fitting).
* *kernel*: linear has the least capacity (under-fits non-linear structure); polynomial and rbf add
  capacity, rbf with the right gamma being the most flexible.

**Random forest.**
* *number of trees* does not control capacity - more trees only reduce variance of the average;
  it can never cause over-fitting (see the flat OOB curve in Task 2).
* *max_depth* controls the capacity of each tree: unrestricted trees reach ~98 % training
  accuracy, shallow ones under-fit. Bagging removes some but not all of the variance of deep trees.
* *min_samples_leaf* is a smoothing parameter: larger leaves average over more rows (less variance,
  more bias).
* *max_features* controls tree de-correlation: using all features makes trees similar (the ensemble
  behaves like one over-fitted tree), very few features makes individual trees weak (more bias).
"""

# %%
# --- validation curve for gamma (OvO, rbf, C and class_weight as selected) ---
gammas = np.logspace(-3, 1, 9)
vc_g = []
for g in gammas:
    r = cv_oof(lambda k: OneVsOneSVM(**{**OVO_P, "kernel": "rbf", "gamma": float(g)}))
    vc_g.append(dict(gamma=g, train=r["train_acc"], cv=r["acc"]))
vc_g = pd.DataFrame(vc_g)
# --- validation curve for max_depth (random forest, 100 trees) ---
depths = [1, 2, 3, 5, 7, 10, 15, 20, None]
vc_d = []
for d in depths:
    r = cv_oof(lambda k: RandomForest(n_estimators=100, max_depth=d, random_state=RNG + k))
    vc_d.append(dict(max_depth="None" if d is None else d, train=r["train_acc"], cv=r["acc"]))
vc_d = pd.DataFrame(vc_d)
# --- extra: min_samples_leaf and max_features (random forest, 100 trees, unrestricted depth) ---
vc_l = []
for msl in [1, 2, 5, 10, 20, 50]:
    r = cv_oof(lambda k: RandomForest(n_estimators=100, min_samples_leaf=msl, random_state=RNG + k))
    vc_l.append(dict(min_samples_leaf=msl, train=r["train_acc"], cv=r["acc"]))
vc_l = pd.DataFrame(vc_l)
vc_f = []
for mf in [1, 2, 3, 5, 8, 13, 26]:
    r = cv_oof(lambda k: RandomForest(n_estimators=100, max_features=mf, random_state=RNG + k))
    vc_f.append(dict(max_features=mf, train=r["train_acc"], cv=r["acc"]))
vc_f = pd.DataFrame(vc_f)
RESULTS["validation_curves"] = {"gamma": vc_g.round(4).to_dict(orient="records"), "max_depth": vc_d.round(4).to_dict(orient="records"),
                                "min_samples_leaf": vc_l.round(4).to_dict(orient="records"), "max_features": vc_f.round(4).to_dict(orient="records")}
display(vc_g.round(4)); display(vc_d.round(4))

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
ax = axes[0, 0]; ax.semilogx(vc_g.gamma, vc_g.train, "o-", label="training"); ax.semilogx(vc_g.gamma, vc_g.cv, "s-", label="5-fold CV")
ax.set_xlabel("gamma (rbf)"); ax.set_title(f"OvO SVM, C={OVO_P['C']}, balanced weights")
ax = axes[0, 1]; xs = range(len(vc_d)); ax.plot(xs, vc_d.train, "o-", label="training"); ax.plot(xs, vc_d.cv, "s-", label="5-fold CV")
ax.set_xticks(list(xs)); ax.set_xticklabels(vc_d.max_depth); ax.set_xlabel("max_depth"); ax.set_title("Random forest (100 trees)")
ax = axes[1, 0]; ax.semilogx(vc_l.min_samples_leaf, vc_l.train, "o-", label="training"); ax.semilogx(vc_l.min_samples_leaf, vc_l.cv, "s-", label="5-fold CV")
ax.set_xlabel("min_samples_leaf"); ax.set_title("Random forest (100 trees, unrestricted depth)")
ax = axes[1, 1]; ax.plot(vc_f.max_features, vc_f.train, "o-", label="training"); ax.plot(vc_f.max_features, vc_f.cv, "s-", label="5-fold CV")
ax.set_xlabel("max_features (of 26 encoded columns)"); ax.set_title("Random forest (100 trees, unrestricted depth)")
for ax in axes.ravel():
    ax.axhline((y == "A").mean(), color="red", ls=":", lw=.8, label="majority baseline"); ax.set_ylabel("accuracy"); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/section1/validation_curves.png"); plt.show()

# %% [markdown]
"""
**Reading the validation curves.** For gamma the training accuracy climbs monotonically from
~33 % to ~97 % while the CV accuracy stays flat between 30 % and 32 % - the train-CV gap widens
by more than 60 points without any gain in generalisation, which is the over-fitting signature:
with large gamma every training row becomes its own bump in the decision surface (each is its own
support vector), memorised but useless on new rows. With this little signal there is no visible CV
peak to exploit, which is why the grid search finds a flat landscape; very small gamma under-fits
(both curves low and close together, the model is nearly linear). For the forest the picture is
clearer: deeper trees drive the training accuracy from 36 % to 86 % while CV accuracy slightly
*decreases* beyond depth 3-5; `min_samples_leaf` >= 5 and a small `max_features` (1-2 of 26)
shrink the train-CV gap and even improve CV accuracy - more regularisation suits this noisy data.
"""

# %% [markdown]
"""
## 3(c) Confusion matrices and per-class metrics
"""

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
report_rows = {}
for ax, (name, r) in zip(axes, OOF.items()):
    cm = confusion_matrix(y, r["oof"], labels=CLASSES)
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\nacc={r['acc']:.3f}, macro-F1={r['macro_f1']:.3f}")
    p, rc, f, s = precision_recall_fscore_support(y, r["oof"], labels=CLASSES, zero_division=0)
    tab = pd.DataFrame({"precision": p, "recall": rc, "f1": f, "support": s}, index=CLASSES)
    tab.loc["macro avg"] = [p.mean(), rc.mean(), f.mean(), s.sum()]
    tab.loc["weighted avg"] = [np.average(p, weights=s), np.average(rc, weights=s), np.average(f, weights=s), s.sum()]
    report_rows[name] = tab
    # most confused pairs (symmetric, off-diagonal)
    pairs = {}
    for i, a in enumerate(CLASSES):
        for j, b in enumerate(CLASSES):
            if i < j:
                pairs[f"{a}<->{b}"] = int(cm[i, j] + cm[j, i])
    r["confusion"] = cm.tolist(); r["confused_pairs"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1]))
plt.tight_layout(); plt.savefig("figures/section1/confusion_matrices.png"); plt.show()
for name, tab in report_rows.items():
    print(f"\n=== {name} ===  most confused pairs: {OOF[name]['confused_pairs']}")
    display(tab.round(3))
RESULTS["per_class"] = {n: t.round(4).to_dict() for n, t in report_rows.items()}
RESULTS["confusion"] = {n: OOF[n]["confusion"] for n in OOF}
RESULTS["confused_pairs"] = {n: OOF[n]["confused_pairs"] for n in OOF}

# %% [markdown]
"""
**Which segments are confused?** The off-diagonal mass is spread almost uniformly - the single
most confused pair in every model is **A <-> D** (the two largest classes, both dominated by "Low"
spenders) followed by **A <-> B** and **B <-> C** (B and C both consist of older, married,
average/high spenders and differ little in any attribute). Segment D is the only one with a
distinctive profile (young, single, non-graduate, low spending), hence it has the best recall for
all three models, while C (the smallest class) has the lowest F1.
"""

# %% [markdown]
"""
## 3(d) One-vs-one vs. one-vs-all: bootstrap confidence interval and McNemar's test

Both models produce one prediction per training row in the same cross-validation, so the
predictions are *paired*. We compute
* the difference in accuracy (OvO - OvA) and a **95 % bootstrap CI** obtained by resampling the
  1838 rows with replacement (10 000 resamples, percentile interval), each resample re-computing
  both accuracies on the same rows (paired bootstrap);
* **McNemar's test** on the 2x2 table of (OvO correct?, OvA correct?). Only the discordant cells
  b (OvO right, OvA wrong) and c (OvO wrong, OvA right) are informative; under H0 (same error
  rate) b ~ Binomial(b+c, 0.5). We report the exact binomial p-value and the chi-square version
  with continuity correction, chi2 = (|b-c|-1)^2 / (b+c).
"""

# %%
c_ovo = OOF["OvO SVM"]["oof"] == y
c_ova = OOF["OvA SVM"]["oof"] == y
diff = c_ovo.mean() - c_ova.mean()
rng = np.random.default_rng(RNG)
n = len(y)
boot = np.array([(c_ovo[idx].mean() - c_ova[idx].mean()) for idx in (rng.integers(0, n, n) for _ in range(10000))])
ci = np.percentile(boot, [2.5, 97.5])
b = int(np.sum(c_ovo & ~c_ova)); c = int(np.sum(~c_ovo & c_ova))
both_right, both_wrong = int(np.sum(c_ovo & c_ova)), int(np.sum(~c_ovo & ~c_ova))
p_exact = stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
chi2_cc = (abs(b - c) - 1) ** 2 / (b + c)
p_chi2 = 1 - stats.chi2.cdf(chi2_cc, 1)
print(f"accuracy OvO = {c_ovo.mean():.4f}, OvA = {c_ova.mean():.4f}, difference = {diff:+.4f}, 95% bootstrap CI = [{ci[0]:+.4f}, {ci[1]:+.4f}]")
print(f"McNemar table: both right={both_right}, OvO only={b}, OvA only={c}, both wrong={both_wrong}")
print(f"exact binomial p = {p_exact:.4f};  chi2 (continuity corrected) = {chi2_cc:.3f}, p = {p_chi2:.4f}")
print("agreement between OvO and OvA predictions: %.3f" % np.mean(OOF["OvO SVM"]["oof"] == OOF["OvA SVM"]["oof"]))
RESULTS["ovo_vs_ova"] = dict(acc_ovo=float(c_ovo.mean()), acc_ova=float(c_ova.mean()), diff=float(diff), ci=[float(ci[0]), float(ci[1])],
                             b=b, c=c, both_right=both_right, both_wrong=both_wrong, p_exact=float(p_exact), chi2=float(chi2_cc), p_chi2=float(p_chi2),
                             agreement=float(np.mean(OOF["OvO SVM"]["oof"] == OOF["OvA SVM"]["oof"])),
                             macro_f1_ovo=float(OOF["OvO SVM"]["macro_f1"]), macro_f1_ova=float(OOF["OvA SVM"]["macro_f1"]))
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.hist(boot, bins=60, color="#4C72B0", alpha=.8)
ax.axvline(0, color="k"); ax.axvline(ci[0], color="red", ls="--"); ax.axvline(ci[1], color="red", ls="--"); ax.axvline(diff, color="orange")
ax.set_xlabel("bootstrap accuracy difference (OvO - OvA)"); ax.set_title("Paired bootstrap, 10 000 resamples"); plt.tight_layout()
plt.savefig("figures/section1/bootstrap_ovo_ova.png"); plt.show()

# %% [markdown]
"""
**Interpretation.** The CI for the accuracy difference contains 0 and McNemar's p-value is far
above 0.05: the two decompositions are statistically indistinguishable on this data set. We would
nevertheless choose **one-vs-one**: (i) each of its six SVMs is trained on a nearly balanced
binary problem, so it does not suffer from the artificial 1:4 imbalance that OvA creates;
(ii) each binary SVM sees fewer rows (two classes), so training is faster and the whole scheme
scales as O(K^2 * (n/K)^2) ~ O(n^2), the same as OvA's O(K * n^2) for small K; (iii) its macro-F1
is marginally higher. OvA's advantage - only K models and a single comparable score per class -
does not matter with K = 4.
"""

# %% [markdown]
"""
## 3(e) Baselines and significance of the best model

* **Majority-class baseline**: always predict A (31.6 %).
* **Stratified-random baseline**: predict a random class drawn from the training class
  frequencies (expected accuracy = sum of squared class proportions ~ 0.264).
* **One-sided binomial test**: if the best model were no better than the majority baseline, its
  number of correct CV predictions would be ~ Binomial(1838, 0.3156); H1: p > 0.3156.
* **Label-permutation test** (100 permutations): the CV accuracy of the OvO SVM when the labels
  are randomly shuffled - the null distribution of "accuracy obtainable from structure-less
  labels".
"""

# %%
base_rows = []
for name, dummy in [("majority class", DummyClassifier(strategy="most_frequent")),
                    ("stratified random", DummyClassifier(strategy="stratified", random_state=RNG))]:
    r = cv_oof(lambda k, d=dummy: d)
    base_rows.append(dict(model=name, acc=r["acc"], macro_f1=r["macro_f1"]))
for name, r in OOF.items():
    base_rows.append(dict(model=name, acc=r["acc"], macro_f1=r["macro_f1"]))
base = pd.DataFrame(base_rows)
p0 = (y == "A").mean()
best_name = max(OOF, key=lambda n: OOF[n]["acc"])
k_correct = int((OOF[best_name]["oof"] == y).sum())
binom = stats.binomtest(k_correct, n, p0, alternative="greater")
print(f"best model by CV accuracy: {best_name} ({k_correct}/{n} correct = {k_correct/n:.4f}); majority rate p0 = {p0:.4f}")
print(f"one-sided binomial test: p = {binom.pvalue:.4g}")
for name, r in OOF.items():
    kc = int((r["oof"] == y).sum())
    print(f"  {name:14s}: {kc} correct, binomial p = {stats.binomtest(kc, n, p0, alternative='greater').pvalue:.4g}")
display(base.round(4))

# %%
# label-permutation test for the OvO SVM (the cheapest model); 100 permutations
t0 = time.time()
rng = np.random.default_rng(RNG)
perm_acc = []
y_backup = y.copy()
for i in range(100):
    y_perm = rng.permutation(y_backup)
    accs = []
    for tr, va in FOLDS:
        pre = build_preprocessor()
        Xtr, Xva = pre.fit_transform(X_raw.iloc[tr]), pre.transform(X_raw.iloc[va])
        accs.append(accuracy_score(y_perm[va], OneVsOneSVM(**OVO_P).fit(Xtr, y_perm[tr]).predict(Xva)))
    perm_acc.append(np.mean(accs))
perm_acc = np.array(perm_acc)
obs = OOF["OvO SVM"]["acc"]
p_perm = (np.sum(perm_acc >= obs) + 1) / (len(perm_acc) + 1)
print(f"permutation null: mean={perm_acc.mean():.4f}, max={perm_acc.max():.4f}; observed OvO CV accuracy={obs:.4f}; p = {p_perm:.3f} ({time.time()-t0:.0f}s)")
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.hist(perm_acc, bins=25, color="grey", alpha=.8, label="shuffled labels")
ax.axvline(obs, color="red", label=f"observed ({obs:.3f})"); ax.axvline(p0, color="orange", ls=":", label=f"majority rate ({p0:.3f})")
ax.set_xlabel("5-fold CV accuracy of the OvO SVM"); ax.legend(); ax.set_title("Label-permutation test (100 permutations)")
plt.tight_layout(); plt.savefig("figures/section1/permutation_test.png"); plt.show()
RESULTS["baselines"] = base.round(4).to_dict(orient="records")
RESULTS["significance"] = dict(best_model=best_name, k_correct=k_correct, n=n, p0=float(p0), binomial_p=float(binom.pvalue),
                               binomial_p_all={nm: float(stats.binomtest(int((r['oof'] == y).sum()), n, p0, alternative='greater').pvalue) for nm, r in OOF.items()},
                               perm_mean=float(perm_acc.mean()), perm_max=float(perm_acc.max()), perm_p=float(p_perm), ovo_acc=float(obs))

# %% [markdown]
"""
**Is the improvement statistically significant?** Against the majority baseline only the random
forest clears the 5 % level (binomial p ~ 0.03); the two class-weighted SVMs do not (p ~ 0.19 and
0.33) - they trade accuracy for balanced recall. The label-permutation test tells a different
story: with shuffled labels the OvO SVM reaches only ~25 % on average (below the 31.6 % majority
rate, because a class-weighted classifier spreads its predictions over all four classes) and never
more than ~28 %, so the observed 32.5 % is clearly outside the null (p ~ 0.01). There *is* real
structure in the labels (segment D is genuinely recognisable), but it is weak.

**Is it practically meaningful?** No. The best model is ~2-3 percentage points above always
predicting "A", i.e. about 15-25 extra correct customers out of 789, while macro-F1 (~0.32) says the
segments are identified only slightly better than chance. The practical advice (<=150 words) is in
the report.
"""

# %%
RESULTS["cv_summary"] = {n: dict(acc=float(r["acc"]), macro_f1=float(r["macro_f1"]), train_acc=float(r["train_acc"])) for n, r in OOF.items()}
RESULTS["best_params"] = dict(ovo=OVO_P, ova=OVA_P, rf=dict(n_estimators=200, max_depth=str(BEST_DEPTH), max_features="sqrt"))
RESULTS["grid_best"] = {m: {k: (float(v) if isinstance(v, (np.floating, float)) else str(v)) for k, v in best[m].items()} for m in best}
RESULTS["class_counts"] = {c: int(np.sum(y == c)) for c in CLASSES}
pd.DataFrame({n: r["oof"] for n, r in OOF.items()}).assign(y=y).to_csv("build/oof_predictions.csv", index=False)
json.dump(RESULTS, open("build/section1_results.json", "w"), indent=1, default=float)
print("saved build/section1_results.json")
