"""One-vs-All (one-vs-rest) multiclass SVM classifier.

Usage:  python 50_classifier_ova.py <path to test file>
Output: ova.csv (column 'predicted', one row per test row, same order).

Rules followed:
  * K binary SVMs (sklearn.svm.SVC with a *binary* target), each separating one
    class (positive) from all the others (negative).
  * Prediction = class whose SVM gives the highest decision score.
  * All preprocessing is learned from Customer_train.csv only.
Hyper-parameters below were chosen by stratified 5-fold CV (see
50_classification_analysis.ipynb for the full grid and the CV mean/std).
"""
import os
import sys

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
BEST_PARAMS = dict(kernel="rbf", C=1.0, gamma=0.1, class_weight="balanced")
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


class OneVsAllSVM:
    """Multiclass classifier built from K binary (class vs. rest) SVMs."""

    def __init__(self, kernel="rbf", C=1.0, gamma="scale", class_weight=None,
                 random_state=RANDOM_STATE):
        self.kernel, self.C, self.gamma = kernel, C, gamma
        self.class_weight = class_weight
        self.random_state = random_state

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
        self.models_ = []
        for c in self.classes_:
            svm = SVC(kernel=self.kernel, C=self.C, gamma=self.gamma,
                      class_weight=self.class_weight, random_state=self.random_state)
            svm.fit(X, (y == c).astype(int))     # binary target: 1 == class c
            self.models_.append(svm)
        return self

    def decision_function(self, X):
        return np.column_stack([m.decision_function(X) for m in self.models_])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]


def main(test_path, train_path=None, out_path="ova.csv"):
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

    clf = OneVsAllSVM(**BEST_PARAMS).fit(X_train, y_train)
    pred = clf.predict(X_test)
    pd.DataFrame({"predicted": pred}).to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {len(pred)} predictions "
          f"({dict(zip(*np.unique(pred, return_counts=True)))})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python 50_classifier_ova.py <path to test file>")
    main(sys.argv[1])
