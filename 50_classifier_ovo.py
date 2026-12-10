"""One-vs-One multiclass SVM classifier.

Usage:  python 50_classifier_ovo.py <path to test file>
Output: ovo.csv (column 'predicted', one row per test row, same order).

Rules followed:
  * K(K-1)/2 binary SVMs (sklearn.svm.SVC with a *binary* target), one per class
    pair, each trained ONLY on the rows of those two classes.
  * Prediction = majority vote; ties are broken by the summed signed margins
    (sum of decision-function values in favour of each tied class), which does
    not depend on the order of the class labels.  A residual exact tie (measure
    zero with real-valued margins) falls back to the larger training prior.
  * All preprocessing (imputation, ordinal / one-hot encoding, scaling) is
    learned from Customer_train.csv only.
Hyper-parameters below were chosen by stratified 5-fold CV (see
50_classification_analysis.ipynb for the full grid and the CV mean/std).
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC

# ----------------------------------------------------------------------------
# Hyper-parameters selected by stratified 5-fold cross-validation
# ----------------------------------------------------------------------------
BEST_PARAMS = dict(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced")
RANDOM_STATE = 42

TARGET = "Segmentation"
NUM_COLS = ["Age", "Work_Experience", "Family_Size"]
ORD_COLS = ["Spending_Score"]
ORD_ORDER = [["Low", "Average", "High"]]
NOM_COLS = ["Gender", "Ever_Married", "Graduated", "Profession", "Var_1"]
FEATURE_COLS = NUM_COLS + ORD_COLS + NOM_COLS


def build_preprocessor():
    """Impute -> encode -> scale, fitted on training data only."""
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())])
    ord_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("encode", OrdinalEncoder(categories=ORD_ORDER)),
                         ("scale", StandardScaler())])
    nom_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                  sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, NUM_COLS),
                              ("ord", ord_pipe, ORD_COLS),
                              ("nom", nom_pipe, NOM_COLS)])


class OneVsOneSVM:
    """Multiclass classifier built from K(K-1)/2 binary SVMs."""

    def __init__(self, kernel="rbf", C=1.0, gamma="scale", class_weight=None,
                 random_state=RANDOM_STATE):
        self.kernel, self.C, self.gamma = kernel, C, gamma
        self.class_weight = class_weight
        self.random_state = random_state

    # sklearn-style API so the model can be used inside cross_val_* helpers
    def get_params(self, deep=True):
        return dict(kernel=self.kernel, C=self.C, gamma=self.gamma,
                    class_weight=self.class_weight, random_state=self.random_state)

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.prior_ = {c: np.mean(y == c) for c in self.classes_}
        self.models_ = {}
        for a, b in combinations(self.classes_, 2):
            mask = (y == a) | (y == b)
            Xab, yab = X[mask], y[mask]
            svm = SVC(kernel=self.kernel, C=self.C, gamma=self.gamma,
                      class_weight=self.class_weight, random_state=self.random_state)
            svm.fit(Xab, (yab == b).astype(int))   # binary target: 1 == class b
            self.models_[(a, b)] = svm
        return self

    def _votes_and_margins(self, X):
        n, K = X.shape[0], len(self.classes_)
        idx = {c: i for i, c in enumerate(self.classes_)}
        votes = np.zeros((n, K))
        margins = np.zeros((n, K))
        for (a, b), svm in self.models_.items():
            d = svm.decision_function(X)      # >0 favours b, <0 favours a
            votes[:, idx[b]] += (d > 0)
            votes[:, idx[a]] += (d <= 0)
            margins[:, idx[b]] += d
            margins[:, idx[a]] -= d
        return votes, margins

    def predict(self, X):
        votes, margins = self._votes_and_margins(X)
        preds = []
        for v, m in zip(votes, margins):
            tied = np.flatnonzero(v == v.max())
            if len(tied) > 1:                       # tie-break 1: summed margins
                best = m[tied].max()
                tied = tied[np.isclose(m[tied], best)]
            if len(tied) > 1:                       # tie-break 2: training prior
                tied = [max(tied, key=lambda i: self.prior_[self.classes_[i]])]
            preds.append(self.classes_[tied[0]])
        return np.array(preds)

    def decision_function(self, X):
        """Vote count plus a small margin-based term (for diagnostics)."""
        votes, margins = self._votes_and_margins(X)
        return votes + margins / (1 + np.abs(margins).max(axis=1, keepdims=True)) / 10


def main(test_path, train_path=None, out_path="ovo.csv"):
    here = os.path.dirname(os.path.abspath(__file__))
    if train_path is None:
        cand = [os.path.join(here, "Customer_train.csv"), "Customer_train.csv"]
        train_path = next(p for p in cand if os.path.exists(p))
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    pre = build_preprocessor()
    X_train = pre.fit_transform(train[FEATURE_COLS])
    y_train = train[TARGET].values
    X_test = pre.transform(test[FEATURE_COLS])

    clf = OneVsOneSVM(**BEST_PARAMS).fit(X_train, y_train)
    pred = clf.predict(X_test)
    pd.DataFrame({"predicted": pred}).to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {len(pred)} predictions "
          f"({dict(zip(*np.unique(pred, return_counts=True)))})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python 50_classifier_ovo.py <path to test file>")
    main(sys.argv[1])
