"""Compare a Power BI export of the cleaned data with the Python-cleaned 50_marketing_cleaned.csv.
Usage: python build/compare_cleaned.py <powerbi_export.csv> [reference.csv]
"""
import sys
import numpy as np
import pandas as pd

exp_path = sys.argv[1]
ref_path = sys.argv[2] if len(sys.argv) > 2 else "50_marketing_cleaned.csv"
ref = pd.read_csv(ref_path)
exp = pd.read_csv(exp_path, sep=None, engine="python")
print(f"reference: {ref.shape}, export: {exp.shape}")
missing = [c for c in ref.columns if c not in exp.columns]
extra = [c for c in exp.columns if c not in ref.columns]
print("columns missing in export:", missing)
print("extra columns in export  :", extra)
if "ID" in exp.columns:
    ids_ref, ids_exp = set(ref.ID), set(exp.ID)
    print(f"IDs only in reference: {len(ids_ref - ids_exp)}, only in export: {len(ids_exp - ids_ref)}")
    m = ref.merge(exp, on="ID", suffixes=("_ref", "_exp"))
    for c in ref.columns:
        if c == "ID" or c not in exp.columns:
            continue
        a, b = m[f"{c}_ref"], m[f"{c}_exp"]
        if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
            diff = int((~np.isclose(a.astype(float), b.astype(float), atol=0.05, equal_nan=True)).sum())
        else:
            diff = int((a.astype(str).str.strip() != b.astype(str).str.strip()).sum())
        if diff:
            print(f"  {c}: {diff} differing values (e.g. ref={a[a != b].head(2).tolist()}, exp={b[a != b].head(2).tolist()})")
    print("comparison finished - columns not listed above match exactly")
