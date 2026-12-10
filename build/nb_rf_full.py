# %% [markdown]
"""
# Section 1, Task 2: Random Forest Classifier

**Goal.** Build a random forest *from scratch* (bootstrap sampling of rows, random feature
sub-sampling at every split, majority-vote aggregation, out-of-bag accuracy) to predict the
customer `Segmentation` (A/B/C/D) and produce `rf.csv` for the 789 potential customers.

**Rules respected.** No `RandomForestClassifier`, `ExtraTreesClassifier` or `BaggingClassifier`.
The decision tree itself is also written from scratch (CART / Gini) so that the *per-split*
random feature sub-sampling is genuinely ours. `sklearn` is used only for preprocessing helpers,
metrics and cross-validation splitting.

**Preprocessing (learned from the training data only)** is the same as for the SVM scripts:

| role | columns | treatment |
|---|---|---|
| numerical | Age, Work_Experience, Family_Size | median imputation, standardisation |
| ordinal | Spending_Score (Low < Average < High) | mode imputation, ordinal codes 0/1/2, standardisation |
| nominal | Gender, Ever_Married, Graduated, Profession, Var_1 | mode imputation, one-hot (unknown -> all zeros) |
| dropped | ID | identifier only |

(Scaling is irrelevant for trees but harmless; we keep one shared pipeline so all three models in
Task 3 see identical inputs.)
"""

# %%
import json, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from preprocess_common import build_preprocessor, feature_names, FEATURE_COLS, TARGET, NUM_COLS, ORD_COLS, NOM_COLS
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
RNG = 42

train = pd.read_csv("Customer_train.csv")
test = pd.read_csv("Customer_test.csv")
print(train.shape, test.shape)
print("Class distribution:\n", train[TARGET].value_counts())
print("\nMissing values (train):\n", train.isna().sum()[train.isna().sum() > 0])

# %%
pre = build_preprocessor()
X_raw, y = train[FEATURE_COLS], train[TARGET].values
X = pre.fit_transform(X_raw)
X_test = pre.transform(test[FEATURE_COLS])
fnames = feature_names(pre)
print(X.shape, X_test.shape)
print(fnames)

# %% [markdown]
"""
## 2(a) Random forest implementation

The full implementation lives in `rf_from_scratch.py` (a separate, importable module) and is
reproduced below so that the notebook is self-contained. Key design points:

* **Bootstrap sampling of rows:** for every tree we draw *n* row indices with replacement; the
  rows that were not drawn (about 36.8 % = e^-1 of the data) form the tree's *out-of-bag* set.
* **Random feature sub-sampling at every split:** at each node the tree draws `max_features`
  (default sqrt(p) = 5 of the 26 encoded columns) candidate features *without* replacement and
  only searches those for the best Gini split. This de-correlates the trees.
* **Split search:** for each candidate feature the rows are sorted once and the weighted Gini of
  every possible threshold is evaluated in a vectorised cumulative-count sweep (O(n log n)).
* **Stopping rules:** `max_depth`, `min_samples_leaf`, `min_samples_split`, pure node, no
  improving split.
* **Aggregation:** each tree casts one hard vote (its leaf majority); the class with most votes
  wins. Ties are broken by the mean leaf class-probability (a continuous quantity) so the result
  is deterministic and essentially never depends on label order.
* **OOB accuracy:** each training row is predicted only by the trees for which it was out of bag
  (on average ~37 % of the trees); the OOB accuracy is the accuracy of those predictions. This is
  a free, nearly unbiased estimate of test error, comparable to cross-validation.
* The bootstrap masks and per-tree OOB probabilities are cached, so OOB accuracy for the *first n*
  trees can be computed for every n without retraining.
"""

# %%
# ---- rf_from_scratch.py (verbatim) ----
"""Random forest implemented from scratch (NumPy only).

Everything implemented from scratch is here:
  * DecisionTree   - CART tree, Gini impurity, *random feature sub-sampling at
                     every split* (max_features), max_depth, min_samples_leaf.
  * RandomForest   - bootstrap sampling of rows for every tree, majority-vote
                     aggregation (ties broken by the averaged leaf class
                     probabilities, then by the smallest class index -> fully
                     deterministic), out-of-bag (OOB) predictions and accuracy.
The forest stores the bootstrap mask of every tree, so OOB predictions for any
prefix of the trees (first n trees) can be computed without re-training; this
is what makes the "accuracy vs. number of trees" experiment cheap.
"""
import numpy as np


# --------------------------------------------------------------------------- #
# Decision tree
# --------------------------------------------------------------------------- #
class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "proba", "n")

    def __init__(self, proba, n):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.proba = proba        # class distribution in this node (leaf value)
        self.n = n


class DecisionTree:
    """CART classification tree with random feature sub-sampling at each split."""

    def __init__(self, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                 min_samples_split=2, random_state=None):
        self.max_depth = np.inf if max_depth is None else max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    # -- helpers ------------------------------------------------------------ #
    def _n_features_to_try(self, p):
        mf = self.max_features
        if mf is None or mf == "all":
            return p
        if mf == "sqrt":
            return max(1, int(np.sqrt(p)))
        if mf == "log2":
            return max(1, int(np.log2(p)))
        if isinstance(mf, float):
            return max(1, int(mf * p))
        return max(1, min(int(mf), p))

    @staticmethod
    def _gini_from_counts(counts):
        """counts: (..., K) -> Gini impurity along the last axis."""
        tot = counts.sum(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(tot > 0, counts / tot, 0)
        return 1.0 - (p ** 2).sum(axis=-1)

    def _best_split(self, X, Y, rng):
        """Y is one-hot (n, K).  Returns (feature, threshold, gain) or None."""
        n, p = X.shape
        k = self._n_features_to_try(p)
        feats = rng.choice(p, size=k, replace=False)        # random sub-sampling
        parent_counts = Y.sum(axis=0)
        parent_gini = self._gini_from_counts(parent_counts)
        best = (None, None, 0.0)
        msl = self.min_samples_leaf
        for f in feats:
            x = X[:, f]
            order = np.argsort(x, kind="stable")
            xs, Ys = x[order], Y[order]
            left_counts = np.cumsum(Ys, axis=0)[:-1]          # split after i
            right_counts = parent_counts - left_counts
            n_left = np.arange(1, n)
            n_right = n - n_left
            valid = (xs[1:] != xs[:-1]) & (n_left >= msl) & (n_right >= msl)
            if not valid.any():
                continue
            g = (n_left * self._gini_from_counts(left_counts)
                 + n_right * self._gini_from_counts(right_counts)) / n
            g = np.where(valid, g, np.inf)
            i = int(np.argmin(g))
            gain = parent_gini - g[i]
            if gain > best[2] + 1e-12:
                best = (int(f), float((xs[i] + xs[i + 1]) / 2.0), float(gain))
        return best if best[0] is not None else None

    def _grow(self, X, Y, depth, rng):
        n = X.shape[0]
        counts = Y.sum(axis=0)
        node = _Node(counts / n, n)
        if (depth >= self.max_depth or n < self.min_samples_split
                or n < 2 * self.min_samples_leaf or counts.max() == n):
            return node
        split = self._best_split(X, Y, rng)
        if split is None:
            return node
        f, t, _ = split
        mask = X[:, f] <= t
        node.feature, node.threshold = f, t
        node.left = self._grow(X[mask], Y[mask], depth + 1, rng)
        node.right = self._grow(X[~mask], Y[~mask], depth + 1, rng)
        return node

    # -- public API --------------------------------------------------------- #
    def fit(self, X, y, classes=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y) if classes is None else np.asarray(classes)
        Y = (y[:, None] == self.classes_[None, :]).astype(float)   # one-hot
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._grow(X, Y, 0, rng)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty((X.shape[0], len(self.classes_)))
        # iterative traversal, vectorised by node
        stack = [(self.root_, np.arange(X.shape[0]))]
        while stack:
            node, idx = stack.pop()
            if node.feature is None or len(idx) == 0:
                out[idx] = node.proba
                continue
            go_left = X[idx, node.feature] <= node.threshold
            stack.append((node.left, idx[go_left]))
            stack.append((node.right, idx[~go_left]))
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def depth(self):
        def d(node):
            return 0 if node.feature is None else 1 + max(d(node.left), d(node.right))
        return d(self.root_)

    def n_leaves(self):
        def c(node):
            return 1 if node.feature is None else c(node.left) + c(node.right)
        return c(self.root_)


# --------------------------------------------------------------------------- #
# Random forest
# --------------------------------------------------------------------------- #
class RandomForest:
    """Bagging of DecisionTree objects with per-split random feature sub-sampling."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1,
                 max_features="sqrt", random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def get_params(self, deep=True):
        return dict(n_estimators=self.n_estimators, max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features, random_state=self.random_state)

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = X.shape[0]
        self.classes_ = np.unique(y)
        self.y_train_ = y
        rng = np.random.default_rng(self.random_state)
        self.trees_, self.oob_masks_ = [], []
        for _ in range(self.n_estimators):
            boot = rng.integers(0, n, size=n)                     # bootstrap rows
            oob = np.ones(n, dtype=bool)
            oob[boot] = False
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_leaf=self.min_samples_leaf,
                                max_features=self.max_features,
                                random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[boot], y[boot], classes=self.classes_)
            self.trees_.append(tree)
            self.oob_masks_.append(oob)
        self.oob_masks_ = np.array(self.oob_masks_)
        # cache per-tree OOB probabilities on the training rows (for OOB score)
        self._oob_proba_ = np.zeros((self.n_estimators, n, len(self.classes_)))
        for t, (tree, oob) in enumerate(zip(self.trees_, self.oob_masks_)):
            if oob.any():
                self._oob_proba_[t, oob] = tree.predict_proba(X[oob])
        return self

    # -- aggregation -------------------------------------------------------- #
    def _aggregate(self, probas):
        """probas: (T, n, K) per-tree class distributions -> predicted class index.
        Majority vote over the trees' argmax; ties broken by mean probability,
        then by the smallest class index (deterministic, label-order independent
        up to the final fallback which is essentially never reached)."""
        T = probas.shape[0]
        votes = np.zeros(probas.shape[1:])
        hard = probas.argmax(axis=2)                     # (T, n)
        for t in range(T):
            votes[np.arange(votes.shape[0]), hard[t]] += 1
        mean_p = probas.mean(axis=0)
        score = votes + mean_p * 1e-3                    # tiny tie-breaking term
        return score.argmax(axis=1), votes / T, mean_p

    def predict_proba(self, X, n_trees=None):
        X = np.asarray(X, dtype=float)
        trees = self.trees_[:n_trees] if n_trees else self.trees_
        probas = np.stack([t.predict_proba(X) for t in trees])
        _, vote_frac, _ = self._aggregate(probas)
        return vote_frac

    def predict(self, X, n_trees=None):
        X = np.asarray(X, dtype=float)
        trees = self.trees_[:n_trees] if n_trees else self.trees_
        probas = np.stack([t.predict_proba(X) for t in trees])
        idx, _, _ = self._aggregate(probas)
        return self.classes_[idx]

    def oob_predict(self, n_trees=None):
        """OOB prediction of every training row using only the trees for which
        the row was out of bag (first n_trees trees if given).  Rows that were
        never OOB (possible for tiny n_trees) get NaN probabilities -> excluded."""
        T = n_trees or self.n_estimators
        masks = self.oob_masks_[:T]                      # (T, n)
        probas = self._oob_proba_[:T]                    # (T, n, K)
        n, K = probas.shape[1:]
        votes = np.zeros((n, K))
        hard = probas.argmax(axis=2)
        for t in range(T):
            m = masks[t]
            votes[np.flatnonzero(m), hard[t, m]] += 1
        cnt = masks.sum(axis=0)                          # trees voting per row
        mean_p = probas.sum(axis=0) / np.maximum(cnt, 1)[:, None]
        score = votes + mean_p * 1e-3
        pred = self.classes_[score.argmax(axis=1)]
        covered = cnt > 0
        return pred, covered, votes / np.maximum(cnt, 1)[:, None]

    def oob_score(self, n_trees=None):
        pred, covered, _ = self.oob_predict(n_trees)
        return float(np.mean(pred[covered] == self.y_train_[covered]))


# %%
from rf_from_scratch import RandomForest, DecisionTree   # same code as above, importable
t0 = time.time()
rf = RandomForest(n_estimators=100, max_depth=None, max_features="sqrt", random_state=RNG).fit(X, y)
print(f"Fitted 100 unrestricted trees in {time.time()-t0:.1f}s")
print("Mean tree depth: %.1f, mean leaves: %.0f" % (np.mean([t.depth() for t in rf.trees_]),
                                                      np.mean([t.n_leaves() for t in rf.trees_])))
print("Training accuracy (in-bag, optimistic):", round(accuracy_score(y, rf.predict(X)), 4))
print("Out-of-bag accuracy                  :", round(rf.oob_score(), 4))
pred_oob, covered, _ = rf.oob_predict()
print("Rows with at least one OOB vote      :", covered.sum(), "of", len(y))

# %% [markdown]
"""
Sanity check: a *single* tree we grow with all features reproduces the structure of
`sklearn.tree.DecisionTreeClassifier` (same depth and almost identical leaf count), which confirms
the split search is correct.
"""

# %%
from sklearn.tree import DecisionTreeClassifier
ours = DecisionTree(max_features=None, random_state=0).fit(X, y)
sk = DecisionTreeClassifier(random_state=0).fit(X, y)
print(f"our tree: depth={ours.depth()}, leaves={ours.n_leaves()}, train acc={accuracy_score(y, ours.predict(X)):.4f}")
print(f"sklearn : depth={sk.get_depth()}, leaves={sk.get_n_leaves()}, train acc={accuracy_score(y, sk.predict(X)):.4f}")

# %% [markdown]
"""
## 2(b) OOB accuracy and 5-fold CV accuracy vs. number of trees

We try n in {1, 5, 10, 25, 50, 100, 200} for three values of `max_depth`: **unrestricted**,
**10** and **5**. The same stratified 5-fold split (`random_state=42`) is used everywhere in
Section 1 so that all models are compared on identical folds. For efficiency we train 200 trees
once per fold/depth and evaluate the forest formed by the first *n* of them (the trees are
i.i.d. given the data, so a prefix of the forest *is* a forest with n trees).
"""

# %%
N_LIST = [1, 5, 10, 25, 50, 100, 200]
DEPTHS = [None, 10, 5]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
folds = list(skf.split(X_raw, y))

curve_rows = []
t0 = time.time()
for depth in DEPTHS:
    full = RandomForest(n_estimators=200, max_depth=depth, random_state=RNG).fit(X, y)
    oob = {n: full.oob_score(n) for n in N_LIST}
    oob_f1 = {}
    for n in N_LIST:
        pr, cov, _ = full.oob_predict(n); oob_f1[n] = f1_score(y[cov], pr[cov], average="macro")
    train_acc = {n: accuracy_score(y, full.predict(X, n)) for n in N_LIST}
    cv = {n: [] for n in N_LIST}; cv_f1 = {n: [] for n in N_LIST}
    for k, (tr, va) in enumerate(folds):
        p = build_preprocessor()
        Xtr, Xva = p.fit_transform(X_raw.iloc[tr]), p.transform(X_raw.iloc[va])
        f = RandomForest(n_estimators=200, max_depth=depth, random_state=RNG + k).fit(Xtr, y[tr])
        for n in N_LIST:
            pv = f.predict(Xva, n)
            cv[n].append(accuracy_score(y[va], pv)); cv_f1[n].append(f1_score(y[va], pv, average="macro"))
    for n in N_LIST:
        curve_rows.append(dict(max_depth="None" if depth is None else depth, n_trees=n,
                               oob_acc=oob[n], cv_acc=np.mean(cv[n]), cv_std=np.std(cv[n]),
                               train_acc=train_acc[n], oob_macro_f1=oob_f1[n], cv_macro_f1=np.mean(cv_f1[n])))
    print(f"max_depth={depth}: done ({time.time()-t0:.0f}s)")
curves = pd.DataFrame(curve_rows)
curves.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, (d, g) in zip(axes, curves.groupby("max_depth", sort=False)):
    ax.plot(g.n_trees, g.oob_acc, "o-", label="OOB accuracy")
    ax.errorbar(g.n_trees, g.cv_acc, yerr=g.cv_std, fmt="s--", capsize=3, label="5-fold CV accuracy")
    ax.plot(g.n_trees, g.train_acc, "^:", color="grey", label="training (in-bag) accuracy")
    ax.axhline((y == "A").mean(), color="red", lw=0.8, ls=":", label="majority baseline")
    ax.set_xscale("log"); ax.set_xlabel("number of trees n"); ax.set_title(f"max_depth = {d}")
    ax.grid(alpha=.3)
axes[0].set_ylabel("accuracy"); axes[0].legend(fontsize=8, loc="center right")
plt.tight_layout(); plt.savefig("figures/section1/rf_accuracy_vs_n.png"); plt.show()

fig, ax = plt.subplots(figsize=(6, 4))
for d, g in curves.groupby("max_depth", sort=False):
    ax.plot(g.n_trees, g.cv_macro_f1, "s-", label=f"CV macro-F1, depth={d}")
    ax.plot(g.n_trees, g.oob_macro_f1, "o:", alpha=.6, label=f"OOB macro-F1, depth={d}")
ax.set_xscale("log"); ax.set_xlabel("number of trees n"); ax.set_ylabel("macro-F1"); ax.set_title("Macro-F1 vs n (class-imbalance view)")
ax.grid(alpha=.3); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig("figures/section1/rf_macrof1_vs_n.png"); plt.show()

# %% [markdown]
"""
**Shape of the curves.**

* **OOB and CV accuracy rise steeply from n = 1 to about n = 25-50 and then flatten.** A single
  deep tree is a high-variance estimator (it fits its own bootstrap sample almost perfectly, yet its
  OOB accuracy is only ~29 %).
  Averaging *n* de-correlated trees reduces the variance of the ensemble roughly like 1/n
  (plus the irreducible correlated part), so most of the benefit is obtained with the first few
  dozen trees and adding more trees cannot hurt, only stops helping. The forest does **not**
  overfit as n grows: the training accuracy stays flat/high while OOB/CV stay flat, i.e. more
  trees are not more capacity, they are more averaging.
* **For n = 1 the OOB curve is pessimistic:** with one tree each row is OOB for one tree only
  (or not at all), so the OOB estimate is noisy and based on ~37 % of the rows.
* **OOB and CV agree once n >= 25.** Both are estimates of generalisation accuracy; OOB uses a
  smaller "forest" per row (only ~37 % of the trees vote for a given row), so it is slightly
  lower for small n and converges to the CV value as n grows.
* **Depth-limited forests (5 and 10) reach a slightly *higher* plateau than the unrestricted
  forest** here. With such weak signal (all models are only a few points above the 31.6 %
  majority rate) fully grown trees mostly memorise noise; shallow trees have more bias but much
  less variance, and bagging cannot remove all the variance of fully grown trees because the trees
  remain correlated through the data. The gap between in-bag training accuracy (~86 % for the
  unrestricted forest, ~38 % for depth 5; the forest's vote is below the ~98 % a single tree reaches
  on its own bootstrap sample because every row is in-bag for only ~63 % of the trees) and OOB
  accuracy visualises this over-fitting directly.
* **Accuracy is not the whole story.** The depth-5 forest has the highest accuracy but the lowest
  macro-F1 (second figure): shallow trees can only afford splits on the dominant patterns, so they
  mostly predict the two big classes A and D and almost never B or C. The unrestricted and depth-10
  forests trade ~2 accuracy points for a clearly better macro-F1. Consistently with the SVM
  selection in Task 1(c), we select the final forest by **CV macro-F1** (the sales team needs all
  four segments), and report accuracy alongside.
"""

# %% [markdown]
"""
## 2(c) Final forest, test predictions, metrics

We select the depth with the best 5-fold CV **macro-F1** at n = 200 trees (see the discussion
above; accuracy alone would pick the degenerate depth-5 forest) and also report its OOB-based metrics. Both OOB and CV are "held-out" estimates; we report
the per-class precision / recall / F1 and macro-F1 computed from the **OOB predictions** of the
final forest (every training row is predicted only by trees that never saw it) and from the
**5-fold cross-validated** out-of-fold predictions.
"""

# %%
best_row = curves[curves.n_trees == 200].sort_values("cv_macro_f1", ascending=False).iloc[0]
BEST_DEPTH = None if best_row.max_depth == "None" else int(best_row.max_depth)
print("Selected configuration:", best_row.to_dict())
rf_final = RandomForest(n_estimators=200, max_depth=BEST_DEPTH, max_features="sqrt", min_samples_leaf=1,
                        random_state=RNG).fit(X, y)
pred_test = rf_final.predict(X_test)
pd.DataFrame({"predicted": pred_test}).to_csv("rf.csv", index=False)
print("Saved rf.csv with", len(pred_test), "rows")
print("Predicted segment counts:", dict(zip(*np.unique(pred_test, return_counts=True))))
print("\nPredictions for the 789 test customers (ID -> predicted segment):")
print(pd.DataFrame({"ID": test.ID, "predicted": pred_test}).to_string())

# %%
# --- OOB-based evaluation ---
oob_pred, covered, _ = rf_final.oob_predict()
print("OOB accuracy :", round(accuracy_score(y[covered], oob_pred[covered]), 4))
print("OOB macro-F1 :", round(f1_score(y[covered], oob_pred[covered], average="macro"), 4))
print(classification_report(y[covered], oob_pred[covered], digits=3))

# --- 5-fold CV out-of-fold evaluation (same folds as the SVMs) ---
oof = np.empty(len(y), dtype=object)
for k, (tr, va) in enumerate(folds):
    p = build_preprocessor()
    f = RandomForest(n_estimators=200, max_depth=BEST_DEPTH, random_state=RNG + k).fit(p.fit_transform(X_raw.iloc[tr]), y[tr])
    oof[va] = f.predict(p.transform(X_raw.iloc[va]))
print("CV accuracy  :", round(accuracy_score(y, oof), 4))
print("CV macro-F1  :", round(f1_score(y, oof, average="macro"), 4))
print(classification_report(y, oof, digits=3))
pd.DataFrame({"rf_oof": oof}).to_csv("build/rf_oof_predictions.csv", index=False)

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y, oof, labels=list("ABCD")), display_labels=list("ABCD")).plot(ax=ax, colorbar=False)
ax.set_title("Random forest - 5-fold CV confusion matrix"); plt.tight_layout(); plt.savefig("figures/section1/rf_confusion.png"); plt.show()

# %% [markdown]
"""
## 2(d) Permutation feature importance on held-out data

For each of the 5 cross-validation folds we fit the forest on the training part and then
**permute one original attribute at a time in the held-out fold** (before the encoding, so a
one-hot-encoded nominal attribute is permuted as a whole) and measure the drop in held-out
accuracy, averaged over 10 random permutations x 5 folds (error bars: standard error). Permuting on held-out rather than training data
matters: on training data a fully grown forest can look "important" on noise features it has
memorised.
"""

# %%
# Cross-validated permutation importance: every row is "held out" exactly once (5 folds), 10 permutations per fold.
# (A single 25 % hold-out of ~460 rows gave estimates whose noise (+-0.01) was as large as the effects with this weak signal.)
rng = np.random.default_rng(RNG)
imp_folds = {col: [] for col in FEATURE_COLS}
base_accs = []
for k, (tr, va) in enumerate(folds):
    p_k = build_preprocessor()
    rf_k = RandomForest(n_estimators=200, max_depth=BEST_DEPTH, random_state=RNG + k).fit(p_k.fit_transform(X_raw.iloc[tr]), y[tr])
    Xva_raw = X_raw.iloc[va]
    base_k = accuracy_score(y[va], rf_k.predict(p_k.transform(Xva_raw))); base_accs.append(base_k)
    for col in FEATURE_COLS:
        for r in range(10):
            Xp = Xva_raw.copy(); Xp[col] = rng.permutation(Xp[col].values)
            imp_folds[col].append(base_k - accuracy_score(y[va], rf_k.predict(p_k.transform(Xp))))
base = float(np.mean(base_accs))
print("Held-out (out-of-fold) accuracy of the forest:", round(base, 4))
imp_df = pd.DataFrame({c: (np.mean(v), np.std(v) / np.sqrt(len(v))) for c, v in imp_folds.items()}, index=["mean_drop", "std"]).T.sort_values("mean_drop", ascending=False)
imp_df.round(4)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(imp_df.index[::-1], imp_df.mean_drop[::-1], xerr=imp_df["std"][::-1], color="#4C72B0", capsize=3)
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("drop in held-out accuracy when the attribute is permuted")
ax.set_title("Permutation feature importance (random forest, out-of-fold, 5 x 10 permutations)")
plt.tight_layout(); plt.savefig("figures/section1/rf_permutation_importance.png"); plt.show()

# %% [markdown]
"""
**Which attributes drive the segmentation, and do they make business sense?**

The attributes with a clearly positive accuracy drop are the ones the forest actually relies on
(see the bar chart; the ranking printed above is the one to quote). On this data **Age** is the only
attribute whose drop (~3 points) is clearly larger than its standard error; **Ever_Married** and
**Work_Experience** give small but positive drops (~1-1.5 points and ~1 point), **Graduated**,
**Gender**, **Profession** and **Var_1** are within noise of zero, and **Spending_Score** and
**Family_Size** are even slightly negative (permuting them does not hurt, i.e. the forest's splits on
them fit noise rather than signal). All effects are small because the whole model is only a few
points above the majority baseline - the labels in this version of the data carry little signal.

Does this make business sense for an automobile company?
* **Age** is the dominant driver and it should be: age proxies life stage and purchasing power.
  Segment D is markedly younger (median 33 vs 40-47 for the others) - a first-car / entry-model
  audience - whereas B and C are older.
* **Ever_Married** and **Work_Experience** are also life-stage variables (household formation,
  career stage) and plausibly separate the family-car buyers from the single commuters.
* **Spending_Score** *should* matter for a sales segmentation (Low spenders are over-represented
  in A and D in the cross-tabulation), yet the forest does not gain from it: its information is
  largely redundant with Age/Ever_Married (married, older customers are the Average/High spenders),
  so permuting it alone changes little - a reminder that permutation importance of correlated
  attributes is shared/under-stated.
* **Gender** carries no information, which is reassuring from a fairness perspective, and the
  anonymised **Var_1** contributes nothing.

A caveat for the sales team: with accuracy this low, these attributes should be read as
tendencies that tilt the odds, not as rules that determine the segment.
"""

# %%
summary = dict(best_depth=str(BEST_DEPTH), cv_acc=float(accuracy_score(y, oof)), cv_macro_f1=float(f1_score(y, oof, average="macro")),
               oob_acc=float(accuracy_score(y[covered], oob_pred[covered])), oob_macro_f1=float(f1_score(y[covered], oob_pred[covered], average="macro")),
               holdout_acc=float(base), importance=imp_df.mean_drop.round(4).to_dict(), curves=curves.round(4).to_dict(orient="records"))
json.dump(summary, open("build/rf_summary.json", "w"), indent=1)
curves.to_csv("build/rf_curves.csv", index=False)
print(json.dumps({k: v for k, v in summary.items() if k != "curves"}, indent=1))
