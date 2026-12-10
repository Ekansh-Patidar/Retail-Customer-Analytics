"""Stratified 5-fold grid search for OvO and OvA SVMs. Writes build/svm_grid_results.csv"""
import importlib.util, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ovo = load_mod("50_classifier_ovo.py", "ovo")
ova = load_mod("50_classifier_ova.py", "ova")
train = pd.read_csv("Customer_train.csv")
X_raw, y = train[ovo.FEATURE_COLS], train[ovo.TARGET].values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(X_raw, y))

grid = []
for cw in [None, "balanced"]:
    for C in [0.1, 1, 10]:
        grid.append(dict(kernel="linear", C=C, gamma="scale", class_weight=cw))
        for g in ["scale", 0.01, 0.1, 1.0]:
            grid.append(dict(kernel="rbf", C=C, gamma=g, class_weight=cw))
        grid.append(dict(kernel="poly", C=C, gamma="scale", class_weight=cw))
print(len(grid), "configs")
rows = []
for method, cls in [("ovo", ovo.OneVsOneSVM), ("ova", ova.OneVsAllSVM)]:
    for p in grid:
        accs, f1s = [], []
        t = time.time()
        for tr, va in folds:
            pre = ovo.build_preprocessor()
            Xtr = pre.fit_transform(X_raw.iloc[tr])
            Xva = pre.transform(X_raw.iloc[va])
            m = cls(**p).fit(Xtr, y[tr])
            pr = m.predict(Xva)
            accs.append(accuracy_score(y[va], pr))
            f1s.append(f1_score(y[va], pr, average="macro"))
        rows.append(dict(method=method, **p, acc_mean=np.mean(accs), acc_std=np.std(accs),
                         f1_mean=np.mean(f1s), f1_std=np.std(f1s), secs=time.time() - t))
        print(rows[-1])
res = pd.DataFrame(rows)
res["class_weight"] = res["class_weight"].fillna("none")
res.to_csv("build/svm_grid_results.csv", index=False)
pd.set_option("display.width", 200)
print(res.sort_values(["method", "f1_mean"], ascending=[True, False]).groupby("method").head(6))
