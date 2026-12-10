"""Shared preprocessing for Section 1 (customer segmentation).

All transformations are *learned from the training data only* (fit) and then
applied to any new data (transform).  Column roles:
  numerical : Age, Work_Experience, Family_Size
  ordinal   : Spending_Score (Low < Average < High)
  nominal   : Gender, Ever_Married, Graduated, Profession, Var_1
  dropped   : ID (identifier, carries no information)
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "Segmentation"
NUM_COLS = ["Age", "Work_Experience", "Family_Size"]
ORD_COLS = ["Spending_Score"]
ORD_ORDER = [["Low", "Average", "High"]]
NOM_COLS = ["Gender", "Ever_Married", "Graduated", "Profession", "Var_1"]
FEATURE_COLS = NUM_COLS + ORD_COLS + NOM_COLS


def load(path):
    df = pd.read_csv(path)
    return df


def build_preprocessor():
    """ColumnTransformer: impute -> encode -> scale.  Fit on train only."""
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    ord_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=ORD_ORDER)),
        ("scale", StandardScaler()),
    ])
    nom_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("ord", ord_pipe, ORD_COLS),
        ("nom", nom_pipe, NOM_COLS),
    ])


def feature_names(pre):
    """Human readable names of the transformed columns (after fit)."""
    names = list(NUM_COLS) + list(ORD_COLS)
    oh = pre.named_transformers_["nom"].named_steps["onehot"]
    names += list(oh.get_feature_names_out(NOM_COLS))
    return names
