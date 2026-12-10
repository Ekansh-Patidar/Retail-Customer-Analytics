# %% [markdown]
"""
# Section 3: Case study - Turning a loss-making campaign around

Inputs: `50_marketing_cleaned.csv` (Section 2, Task 1) and the K-Means clusters of Section 2, Task 2
(`build/cluster_labels.csv`, k = 3). Economics: each contact costs **3 MU**, each acceptance brings
**11 MU** (the constant columns `Z_CostContact` / `Z_Revenue` of the raw data).

Structure: (a) diagnosing the pilot, (b) who responds, (c) segment-level view, (d) response model
and targeting, (e) the memo (`50_case_study_memo.pdf`, generated from the numbers saved here).
"""

# %%
import json, warnings, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, brier_score_loss
from sklearn.calibration import calibration_curve
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 50)
RNG = 42
COST, REV = 3.0, 11.0
df = pd.read_csv("50_marketing_cleaned.csv").merge(pd.read_csv("build/cluster_labels.csv"), on="ID", how="left")
assert df.Cluster.notna().all()
y = df.Response.values
N = len(df)
print(df.shape, "| responders:", y.sum(), "| clusters:", df.Cluster.value_counts().sort_index().to_dict())
R = {}

# %% [markdown]
"""
## (a) Diagnosing the pilot

**Wilson interval** for a proportion p̂ = k/n at confidence 1-α (z = 1.96):
centre = (p̂ + z²/2n) / (1 + z²/n), half-width = z·sqrt(p̂(1-p̂)/n + z²/4n²) / (1 + z²/n).
Unlike the Wald interval it never leaves [0, 1] and has correct coverage for small p̂ or n.
"""

# %%
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, centre - half, centre + half


k = int(y.sum()); p_hat, lo, hi = wilson(k, N)
cost, revenue = COST * N, REV * k
print(f"Pilot (cleaned data): contacted {N}, responders {k}, response rate {p_hat:.4f} (95% Wilson CI {lo:.4f} - {hi:.4f})")
print(f"total cost = {cost:,.0f} MU, revenue = {revenue:,.0f} MU, profit = {revenue - cost:,.0f} MU  (= {(revenue-cost)/N:.3f} MU per contact)")
raw = pd.read_csv("datasets/Dataset1/marketing_campaign.csv", sep="\t")
kr, nr = int(raw.Response.sum()), len(raw)
print(f"For reference, raw file (incl. duplicates/outliers): {nr} contacts, {kr} responders, rate {kr/nr:.4f}, profit {REV*kr - COST*nr:,.0f} MU")
p_star = COST / REV
print(f"break-even response probability p* = cost/revenue = {COST}/{REV} = {p_star:.4f}")
R["pilot"] = dict(n=N, k=k, rate=p_hat, ci=[lo, hi], cost=cost, revenue=revenue, profit=revenue - cost, p_star=p_star, raw=dict(n=nr, k=kr, profit=REV * kr - COST * nr))

# %% [markdown]
"""
**Break-even.** Contacting a customer with response probability p has expected profit
E[π] = 11·p − 3, which is positive iff **p > p\* = 3/11 ≈ 0.273**. The pilot's overall response rate
(~15 %, CI well below 27 %) is far under p\*, so the *average* customer is unprofitable to contact:
every 100 contacts cost 300 MU and returned ~15 × 11 = 168 MU. Contacting everyone therefore lost
money - not because the product is bad, but because the cost of contacting the ~85 % who do not
respond is not covered by the 11 MU earned on the ~15 % who do. A profitable campaign must
contact only customers whose individual probability exceeds 27 %.
"""

# %% [markdown]
"""
## (b) Who responds?

**Attributes tested** (8 numerical, 4 categorical).
* Categorical -> **chi-square test of independence** on the contingency table (Response x attribute);
  effect size **Cramer's V**.
* Numerical -> the spending, income, purchase and web-visit variables are strongly right-skewed with
  outliers (see histograms in Task 1), so we use the **Mann-Whitney U test** (distribution-free, tests
  whether one group tends to have larger values) with the **rank-biserial correlation**
  r = 1 − 2U/(n₁n₂) as effect size. For approximately symmetric variables (Age, Recency, tenure) we
  also report **Welch's t-test** (unequal variances, unequal group sizes: 313 responders vs 1 741) with
  **Cohen's d** (pooled SD); with n > 300 per group the CLT makes the t-test valid even for mild
  non-normality. We report both for every numerical attribute; conclusions do not depend on the choice.
* **Multiple comparisons - Holm-Bonferroni**: sort the m p-values ascending; the i-th smallest is
  compared with α/(m−i+1); stop at the first non-rejection. It controls the family-wise error rate
  at α like Bonferroni but is uniformly more powerful. (Adjusted p-values: p_(i)·(m−i+1), made
  monotone.)
"""

# %%
def holm(pvals):
    p = np.asarray(pvals); m = len(p); order = np.argsort(p)
    adj = np.empty(m); running = 0
    for rank, idx in enumerate(order):
        running = max(running, p[idx] * (m - rank))
        adj[idx] = min(1, running)
    return adj


def cramers_v(ct):
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum(); return chi2, p, dof, np.sqrt(chi2 / (n * (min(ct.shape) - 1)))


cat_attrs = ["Education", "Marital_Status", "Has_Children", "Total_Children"]
num_attrs = ["Income", "Recency", "Total_Spending", "NumWebVisitsMonth", "Age", "Customer_Tenure_Days", "Total_Purchases", "NumDealsPurchases"]
rows = []
g1, g0 = df[df.Response == 1], df[df.Response == 0]
for a in cat_attrs:
    ct = pd.crosstab(df[a], df.Response)
    chi2, p, dof, v = cramers_v(ct)
    rows.append(dict(attribute=a, type="categorical", test="chi-square", statistic=chi2, dof=dof, p=p, effect="Cramer's V", effect_size=v,
                     detail="response rate by level: " + ", ".join(f"{i}: {r:.1%}" for i, r in df.groupby(a).Response.mean().items())))
for a in num_attrs:
    x1, x0 = g1[a].values, g0[a].values
    U = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    rb = 2 * U.statistic / (len(x1) * len(x0)) - 1           # rank-biserial (positive: responders have larger values)
    t = stats.ttest_ind(x1, x0, equal_var=False)
    sp = np.sqrt(((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1)) / (len(x1) + len(x0) - 2))
    d = (x1.mean() - x0.mean()) / sp
    rows.append(dict(attribute=a, type="numerical", test="Mann-Whitney U", statistic=U.statistic, dof=np.nan, p=U.pvalue, effect="rank-biserial r", effect_size=rb,
                     detail=f"median responders {np.median(x1):,.0f} vs non-responders {np.median(x0):,.0f}; Welch t={t.statistic:.2f}, p={t.pvalue:.2g}, Cohen d={d:.2f}; skew={stats.skew(df[a]):.2f}"))
tests = pd.DataFrame(rows)
tests["p_holm"] = holm(tests.p.values)
tests["significant_holm_0.05"] = tests.p_holm < 0.05
tests = tests.sort_values("p").reset_index(drop=True)
display(tests[["attribute", "type", "test", "statistic", "p", "p_holm", "significant_holm_0.05", "effect", "effect_size"]].round(4))
for _, r in tests.iterrows():
    print(f"{r.attribute:22s} {r.detail}")
R["assoc_tests"] = tests.drop(columns="detail").round(5).to_dict(orient="records")

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for ax, a in zip(axes.ravel(), num_attrs):
    ax.boxplot([g0[a], g1[a]], labels=["no (0)", "yes (1)"], showfliers=False); ax.set_title(a); ax.set_xlabel("Response")
plt.suptitle("Numerical attributes by pilot response (outliers hidden)"); plt.tight_layout(); plt.savefig("figures/section3/response_boxplots.png"); plt.show()
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
for ax, a in zip(axes, cat_attrs):
    rr = df.groupby(a).Response.agg(["mean", "size"])
    ax.bar(rr.index.astype(str), rr["mean"] * 100, color="#55A868"); ax.axhline(p_star * 100, color="red", ls="--", label="break-even 27.3 %"); ax.axhline(p_hat * 100, color="grey", ls=":", label=f"overall {p_hat:.1%}")
    for i, (m, n) in enumerate(zip(rr["mean"], rr["size"])):
        ax.text(i, m * 100, f"n={n}", ha="center", va="bottom", fontsize=7)
    ax.set_title(f"Response rate by {a}"); ax.set_ylabel("%"); ax.tick_params(axis="x", rotation=20); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/section3/response_by_category.png"); plt.show()

# %% [markdown]
"""
**Statistically significant vs. practically important.** After Holm-Bonferroni nine of the twelve
attributes remain significant (p_holm < 0.01) - with n ≈ 2 000 even modest differences produce tiny
p-values, so significance alone says little. Three are *not* significant: **Age**, **NumWebVisitsMonth**
and (marginally) **NumDealsPurchases**. The effect sizes separate the useful findings:

* **Medium effects (practically important):** *Total_Spending* (rank-biserial r ≈ 0.38: responders'
  median spend is several times that of non-responders), *Recency* (r ≈ −0.33: responders bought
  more recently), *Customer_Tenure_Days* (r ≈ 0.30: longer-standing customers respond more),
  *Total_Purchases* and *Income* (r ≈ 0.26), *children at home* (Cramer's V ≈ 0.21: customers
  without children respond ~28 % vs ~10 % for parents), *Marital_Status* (V ≈ 0.15: singles,
  divorced and widowed respond at 20-27 %, married/together at ~11 %).
* **Small effects (significant but of limited use on their own):** *Education* (V ≈ 0.10; Basic
  education responds rarely, PhD most).
* **No effect:** Age, web visits, deal purchases.

**Two attributes for the CMO:** (1) **Total spending** - the single strongest predictor, directly
actionable (contact the high-value customers), already a KPI the business tracks and the backbone
of the segmentation; (2) **Household composition - children at home / living with a partner** - a
large, easily explained effect that immediately defines an understandable persona (a single
customer without children responds about three times as often as a parent in a couple), and it is
available for every customer without any transaction history. Recency is a close third and is
the lever the CMO can *time* (contact soon after a purchase); income adds little once spending is
known and is partly imputed.
"""

# %% [markdown]
"""
## (c) Segment-level view (clusters from Section 2, Task 2)
"""

# %%
seg = []
for c, g in df.groupby("Cluster"):
    kc, nc = int(g.Response.sum()), len(g)
    p, lo, hi = wilson(kc, nc)
    seg.append(dict(cluster=c, persona=g.Persona.iloc[0], size=nc, responders=kc, response_rate=p, ci_low=lo, ci_high=hi,
                    expected_profit_if_only_this_segment=REV * kc - COST * nc, profit_per_contact=(REV * kc - COST * nc) / nc, above_break_even=p > p_star))
seg = pd.DataFrame(seg).sort_values("response_rate", ascending=False).reset_index(drop=True)
display(seg.round(4))
ct = pd.crosstab(df.Cluster, df.Response)
chi2, p, dof, v = cramers_v(ct)
print(f"chi-square test of response rate across clusters: chi2={chi2:.2f}, dof={dof}, p={p:.3g}, Cramer's V={v:.3f}")
# pairwise z-tests (two-proportion) with Holm
pairs = []
for a, b in itertools.combinations(seg.cluster, 2):
    ka, na = seg.set_index("cluster").loc[a, ["responders", "size"]]; kb, nb = seg.set_index("cluster").loc[b, ["responders", "size"]]
    pp = (ka + kb) / (na + nb); z = (ka / na - kb / nb) / np.sqrt(pp * (1 - pp) * (1 / na + 1 / nb)); pz = 2 * (1 - stats.norm.cdf(abs(z)))
    pairs.append(dict(pair=f"{a} vs {b}", z=z, p=pz))
pairs = pd.DataFrame(pairs); pairs["p_holm"] = holm(pairs.p.values); display(pairs.round(4))
best_segments = seg.loc[seg.profit_per_contact > 0, "cluster"].tolist()
if not best_segments:                                  # no segment is profitable on its own: take the least unprofitable
    best_segments = [int(seg.iloc[0].cluster)]
mask_best = df.Cluster.isin(best_segments)
profit_all = REV * k - COST * N
profit_best = REV * y[mask_best].sum() - COST * mask_best.sum()
print(f"\nbest segments (profit per contact > 0): {best_segments} -> contacts {mask_best.sum()}, responders {y[mask_best].sum()}, profit {profit_best:,.0f} MU")
print(f"contact everyone: profit {profit_all:,.0f} MU  ->  segment targeting improves profit by {profit_best - profit_all:,.0f} MU")
R["segments"] = dict(table=seg.round(4).to_dict(orient="records"), chi2=chi2, p=p, cramers_v=v, best_segments=best_segments, profit_best=profit_best, profit_all=profit_all,
                     contacts_best=int(mask_best.sum()), responders_best=int(y[mask_best].sum()), pairwise=pairs.round(4).to_dict(orient="records"))

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(seg.persona, seg.response_rate * 100, yerr=[(seg.response_rate - seg.ci_low) * 100, (seg.ci_high - seg.response_rate) * 100], capsize=5, color=["#55A868" if b else "#C44E52" for b in seg.above_break_even])
ax.axhline(p_star * 100, color="red", ls="--", label="break-even p* = 27.3 %"); ax.set_ylabel("pilot response rate (%)"); ax.set_title("Response rate per segment with 95 % Wilson CI"); ax.legend(); ax.tick_params(axis="x", rotation=10)
plt.tight_layout(); plt.savefig("figures/section3/segment_response.png"); plt.show()

# %% [markdown]
"""
**Reading (c).** The response rate differs strongly across the three segments (chi-square p ≈ 10⁻¹²,
Cramer's V ≈ 0.16): the **affluent big spenders** (21 %) and the **deal-seeking families** (18 %) respond
about twice as often as the **budget-constrained low spenders** (9 %); the first two do not differ
significantly from each other (Holm-adjusted p = 0.12). But **no segment is above break-even**: even the
affluent segment's 95 % CI (18.6-24.6 %) lies entirely below p\* = 27.3 %, so contacting any whole
segment still loses money. Contacting only the affluent segment reduces the loss from −2 719 MU to
−458 MU (an improvement of ~2 260 MU, with 65 % fewer contacts) but does not make the campaign
profitable. The lesson is that a coarse 3-segment rule leaves too many non-responders inside each
segment; a customer-level model (d) is needed to find the ~27 %+ customers.
"""

# %% [markdown]
"""
## (d) Response model and targeting

### (d-i) Feature availability and leakage

| feature(s) | available before the next campaign? | decision |
|---|---|---|
| Year_Birth, Age, Education, Marital_Status, Living_With, Kidhome, Teenhome, Total_Children, Has_Children, Household_Size | yes - master data | keep |
| Income, Income_Band, Income_Imputed | yes (snapshot) | keep |
| Dt_Customer, Customer_Tenure_Days/Months | yes | keep (tenure) |
| Recency, Mnt* (6), Num*Purchases (4), NumWebVisitsMonth, Total_Spending, Total_Purchases, Spend_per_Purchase | yes - transaction history up to the snapshot | keep |
| AcceptedCmp1-5, Total_Accepted_Cmp | yes - outcomes of *earlier* campaigns, known before the pilot | keep (strong, legitimate predictors) |
| Complain | yes | keep |
| Cluster / Persona | yes - computed from the features above only | keep |
| Z_CostContact, Z_Revenue | constants | already dropped |
| **Response** | **no - it is the target** | exclude |
| **"Total campaigns accepted incl. the pilot"** (= Total_Accepted_Cmp + Response, a feature many Power BI users create as *TotalAccepted*) | **no - contains the target** | leaks: demonstrated below and removed |
| ID | identifier | exclude |

We demonstrate the leak by building the "all campaigns accepted" count including the pilot response
(a natural-looking engineered column), measuring the cross-validated ROC-AUC with and without it,
and then removing it. We also list every feature's univariate AUC: a legitimate feature has a
moderate AUC, a leaking one an AUC close to 1.
"""

# %%
df["Total_Accepted_incl_pilot"] = df.Total_Accepted_Cmp + df.Response       # the leaky feature
cat_cols = ["Education", "Marital_Status", "Cluster"]
num_cols = ["Age", "Income", "Income_Imputed", "Kidhome", "Teenhome", "Total_Children", "Recency", "Customer_Tenure_Days", "MntWines", "MntFruits", "MntMeatProducts",
            "MntFishProducts", "MntSweetProducts", "MntGoldProds", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth",
            "Total_Spending", "Total_Purchases", "Spend_per_Purchase", "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5", "Total_Accepted_Cmp", "Complain"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)


def make_pipe(model, num, cat):
    pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("pre", pre), ("model", model)])


def cv_auc(num, cat, model=None):
    model = model if model is not None else LogisticRegression(max_iter=2000, C=1.0)
    p = cross_val_predict(make_pipe(model, num, cat), df[num + cat], y, cv=skf, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), average_precision_score(y, p), p


auc_clean, ap_clean, _ = cv_auc(num_cols, cat_cols)
auc_leak, ap_leak, _ = cv_auc(num_cols + ["Total_Accepted_incl_pilot"], cat_cols)
print(f"Logistic regression CV ROC-AUC without the leaky feature: {auc_clean:.4f} (PR-AUC {ap_clean:.4f})")
print(f"Logistic regression CV ROC-AUC WITH 'Total_Accepted_incl_pilot': {auc_leak:.4f} (PR-AUC {ap_leak:.4f})  <- leakage")
uni = {c: roc_auc_score(y, df[c]) for c in num_cols + ["Total_Accepted_incl_pilot"]}
uni = pd.Series(uni).apply(lambda a: max(a, 1 - a)).sort_values(ascending=False)
print("\nUnivariate |AUC| of each numeric feature (leaking features stand out):"); print(uni.round(3).head(12).to_string())
R["leak"] = dict(auc_clean=auc_clean, auc_leak=auc_leak, ap_clean=ap_clean, ap_leak=ap_leak, univariate=uni.round(4).to_dict())
df = df.drop(columns="Total_Accepted_incl_pilot")          # removed

# %% [markdown]
"""
### (d-ii) Logistic regression and random forest (stratified 5-fold CV, preprocessing inside folds)

Both models are wrapped in a `Pipeline` (scaling + one-hot encoding are fitted on the training part
of each fold only). The random forest is the Section 1 model family (library implementation allowed
here). A **random classifier** has ROC-AUC 0.5 and PR-AUC equal to the prevalence (≈ 0.15).
"""

# %%
models = {
    "Logistic regression": LogisticRegression(max_iter=5000, C=0.5),
    "Random forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt", random_state=RNG, n_jobs=-1),
}
OOF = {}
perf = []
for name, m in models.items():
    auc, ap, p = cv_auc(num_cols, cat_cols, m)
    OOF[name] = p
    perf.append(dict(model=name, roc_auc=auc, pr_auc=ap, pr_auc_random=y.mean(), lift_over_random=ap / y.mean(), brier=brier_score_loss(y, p)))
perf = pd.DataFrame(perf); display(perf.round(4))
R["models"] = perf.round(4).to_dict(orient="records")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
for name, p in OOF.items():
    fpr, tpr, _ = roc_curve(y, p); axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    pr, rc, _ = precision_recall_curve(y, p); axes[1].plot(rc, pr, label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})")
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile"); axes[2].plot(mean_pred, frac_pos, "o-", label=name)
axes[0].plot([0, 1], [0, 1], "k:", label="random"); axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate"); axes[0].set_title("ROC (out-of-fold)")
axes[1].axhline(y.mean(), color="k", ls=":", label=f"random (prevalence {y.mean():.3f})"); axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("Precision-recall (out-of-fold)")
axes[2].plot([0, 1], [0, 1], "k:", label="perfect calibration"); axes[2].axvline(p_star, color="red", ls="--", lw=.8, label="p*"); axes[2].set_xlabel("mean predicted probability"); axes[2].set_ylabel("observed response rate"); axes[2].set_title("Reliability diagram")
for ax in axes: ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/section3/roc_pr_calibration.png"); plt.show()

# %% [markdown]
"""
### (d-iii) Cumulative gains and profit curve (out-of-fold probabilities)

Customers are sorted by predicted probability (highest first). The **cumulative gains** curve shows
the share of all responders captured when the top x % are contacted; the **profit curve** shows
11 × (responders captured) − 3 × (customers contacted) as a function of the fraction contacted. The
profit-maximising point gives both the optimal fraction and the probability threshold at that point.
"""

# %%
best_model = perf.sort_values("pr_auc", ascending=False).iloc[0].model
curves = {}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, p in OOF.items():
    order = np.argsort(-p); cum_resp = np.cumsum(y[order]); n_cont = np.arange(1, N + 1)
    gains = cum_resp / y.sum(); profit = REV * cum_resp - COST * n_cont
    i_opt = int(np.argmax(profit))
    curves[name] = dict(frac=n_cont / N, gains=gains, profit=profit, i_opt=i_opt, thr=float(p[order][i_opt]), profit_opt=float(profit[i_opt]), contacts_opt=int(n_cont[i_opt]), resp_opt=int(cum_resp[i_opt]),
                        profit_at_pstar=float(REV * y[p >= p_star].sum() - COST * (p >= p_star).sum()), contacts_at_pstar=int((p >= p_star).sum()), resp_at_pstar=int(y[p >= p_star].sum()))
    axes[0].plot(n_cont / N, gains, label=name); axes[1].plot(n_cont / N, profit, label=name)
    axes[1].scatter([n_cont[i_opt] / N], [profit[i_opt]], zorder=5)
axes[0].plot([0, 1], [0, 1], "k:", label="random"); axes[0].set_xlabel("fraction of customers contacted"); axes[0].set_ylabel("fraction of responders captured"); axes[0].set_title("Cumulative gains (lift) chart"); axes[0].legend()
axes[1].axhline(0, color="k", lw=.8); axes[1].axhline(profit_all, color="red", ls="--", label=f"contact everyone ({profit_all:,.0f} MU)"); axes[1].set_xlabel("fraction of customers contacted"); axes[1].set_ylabel("expected profit (MU)"); axes[1].set_title("Profit curve"); axes[1].legend()
plt.tight_layout(); plt.savefig("figures/section3/gains_profit.png"); plt.show()
for name, cv_ in curves.items():
    print(f"{name:20s}: max profit {cv_['profit_opt']:,.0f} MU at {cv_['contacts_opt']} contacts ({cv_['contacts_opt']/N:.1%}), {cv_['resp_opt']} responders, threshold p̂ >= {cv_['thr']:.3f} | "
          f"policy p̂ >= p* ({p_star:.3f}): {cv_['contacts_at_pstar']} contacts, {cv_['resp_at_pstar']} responders, profit {cv_['profit_at_pstar']:,.0f} MU")
print("best model by PR-AUC:", best_model)
R["curves"] = {n: {k2: v for k2, v in c.items() if k2 not in ("frac", "gains", "profit")} for n, c in curves.items()}
R["best_model"] = best_model

# %% [markdown]
"""
**Threshold vs. p\*.** Decision theory says: contact exactly the customers with p > p\* = 0.273. If the
model's probabilities were perfectly calibrated, the empirical profit-maximising threshold on the
out-of-fold predictions would coincide with 0.273. For the logistic regression the empirical optimum
(≈ 0.26) is very close to p\* and the two policies differ by only a handful of contacts and ~20 MU:
its probabilities are well calibrated (Brier ≈ 0.084, reliability curve close to the diagonal),
which is expected for a regularised logistic model fitted by maximum likelihood. The random forest's
optimum lies lower (≈ 0.25) and its profit at p\* is clearly below its optimum: the reliability diagram
shows its probabilities are **compressed towards the base rate** (an average of votes with
`min_samples_leaf` smoothing rarely outputs values above 0.6 and under-states the true rate of its
top-ranked customers), so a nominal "0.25" corresponds to an observed rate above 0.27. Ranking
quality (AUC) and calibration are different properties: a model can rank well and still be
miscalibrated; one would calibrate it (Platt / isotonic on held-out folds) and then use p\*
directly, or - as here - pick the threshold on the empirical profit curve. The expected profit at the
empirical optimum is slightly optimistic because the threshold was chosen on the same out-of-fold data;
the bootstrap CI below quantifies sampling uncertainty but not this selection effect.
"""

# %% [markdown]
"""
### (d-iv) Four policies and a bootstrap CI for the recommended one
"""

# %%
p_best = OOF[best_model]; thr = curves[best_model]["thr"]
policies = {
    "1. contact everyone": np.ones(N, bool),
    "2. contact no one": np.zeros(N, bool),
    f"3. best segment(s) {best_segments}": mask_best.values,
    f"4. model ({best_model}, p̂ >= {thr:.3f})": p_best >= thr,
    f"4b. model ({best_model}, p̂ >= p* = {p_star:.3f})": p_best >= p_star,
}
pol = pd.DataFrame([dict(policy=n, contacts=int(m.sum()), responders=int(y[m].sum()), response_rate=(y[m].mean() if m.sum() else np.nan),
                         expected_profit=REV * y[m].sum() - COST * m.sum()) for n, m in policies.items()])
display(pol.round(3))
rng = np.random.default_rng(RNG)
rec_mask = p_best >= thr
boot = np.array([REV * y[idx][rec_mask[idx]].sum() - COST * rec_mask[idx].sum() for idx in (rng.integers(0, N, N) for _ in range(5000))])
ci_rec = np.percentile(boot, [2.5, 97.5])
boot_seg = np.array([REV * y[idx][mask_best.values[idx]].sum() - COST * mask_best.values[idx].sum() for idx in (rng.integers(0, N, N) for _ in range(5000))])
ci_seg = np.percentile(boot_seg, [2.5, 97.5])
print(f"recommended policy (model, threshold {thr:.3f}): profit {pol.iloc[3].expected_profit:,.0f} MU, 95% bootstrap CI [{ci_rec[0]:,.0f}, {ci_rec[1]:,.0f}] MU")
print(f"segment policy: profit {profit_best:,.0f} MU, 95% bootstrap CI [{ci_seg[0]:,.0f}, {ci_seg[1]:,.0f}] MU")
R["policies"] = pol.round(3).to_dict(orient="records"); R["ci_recommended"] = [float(ci_rec[0]), float(ci_rec[1])]; R["ci_segment"] = [float(ci_seg[0]), float(ci_seg[1])]
R["threshold"] = thr

# personas of the targeted customers (for the memo)
tgt = df[rec_mask]
R["target_profile"] = dict(n=int(len(tgt)), share=float(len(tgt) / N), by_cluster=tgt.Persona.value_counts().to_dict(), by_cluster_share=(tgt.Persona.value_counts() / df.Persona.value_counts()).round(3).to_dict(),
                           median_income=float(tgt.Income.median()), median_spend=float(tgt.Total_Spending.median()), share_no_children=float((tgt.Total_Children == 0).mean()),
                           share_alone=float((tgt.Living_With == "Alone").mean()), median_recency=float(tgt.Recency.median()), share_prev_cmp=float((tgt.Total_Accepted_Cmp > 0).mean()),
                           overall=dict(median_income=float(df.Income.median()), median_spend=float(df.Total_Spending.median()), share_no_children=float((df.Total_Children == 0).mean()),
                                        share_alone=float((df.Living_With == "Alone").mean()), share_prev_cmp=float((df.Total_Accepted_Cmp > 0).mean())))
print(json.dumps(R["target_profile"], indent=1))
# logistic regression coefficients (interpretability for the memo)
lr_pipe = make_pipe(LogisticRegression(max_iter=5000, C=0.5), num_cols, cat_cols).fit(df[num_cols + cat_cols], y)
names = num_cols + list(lr_pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_cols))
coef = pd.Series(lr_pipe.named_steps["model"].coef_[0], index=names).sort_values()
print("\nLogistic regression: strongest standardised coefficients\n", pd.concat([coef.head(8), coef.tail(8)]).round(3).to_string())
R["lr_coef"] = coef.round(4).to_dict()
fig, ax = plt.subplots(figsize=(7, 5)); pd.concat([coef.head(10), coef.tail(10)]).plot.barh(ax=ax, color="#4C72B0"); ax.set_title("Logistic regression coefficients (standardised features)"); ax.axvline(0, color="k", lw=.8)
plt.tight_layout(); plt.savefig("figures/section3/lr_coefficients.png"); plt.show()

# %% [markdown]
"""
**Comparison of the policies.** Contacting everyone reproduces the pilot's loss (−2 719 MU); contacting
no one earns nothing; contacting only the affluent segment cuts the loss to −458 MU but stays negative;
the model-based policy contacts about 18 % of the customers, captures two thirds of all responders and
yields a clearly positive expected profit (~+1 170 MU) whose bootstrap CI excludes zero and, a fortiori,
the "contact everyone" result. The model beats the segment rule because it ranks *within* segments too:
the targeted customers come from all three clusters (about a quarter of the affluent and of the
deal-seeking families, but only ~9 % of the budget segment) and are characterised by recent purchases,
high spending, no children, living alone and - above all - having accepted an earlier campaign.

**Caveats carried into the memo.** (1) The profit estimates assume the next campaign behaves like
the pilot (same product, same 15 % base rate, same 3/11 economics). (2) The threshold was selected
on the same out-of-fold predictions it is evaluated on - a mild optimism. (3) The model predicts who
*responds*, not who responds *because of* the campaign (some top-ranked customers would have bought
anyway); only a randomised hold-out group can measure the incremental effect. (4) Features such as
marital status and children at home drive the targeting - see the ethics point in the memo.
"""

# %%
json.dump(R, open("build/case_results.json", "w"), indent=1, default=float)
print("saved build/case_results.json")
