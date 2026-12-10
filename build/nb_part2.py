# %% [markdown]
"""
# Section 2, Task 2: K-Means clustering from scratch

Input: `50_marketing_cleaned.csv` (the cleaned Dataset1 produced by the Power Query steps of
Task 1; the Python replica of those steps is `build/clean_marketing.py`).

Contents
1. K-Means implementation (k-means++ initialisation, convergence criterion, empty-cluster
   handling, multiple random restarts) and verification against `sklearn.cluster.KMeans`
   (inertia and adjusted Rand index).
2. Choice of features and scaling, and why unscaled / one-hot features are a problem.
3. k = 2 ... 10: elbow, silhouette and stability (ARI across seeds and bootstrap samples).
4. Cluster profiles in original units, personas, chi-square / Cramer's V tests on `Education` and
   `Complain` (not used for clustering), and why tests on the clustering features prove nothing.

`Response` and `AcceptedCmp1-5` (and `Total_Accepted_Cmp`) are **not** used - they are reserved for
Section 3.
"""

# %%
import json, time, warnings, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
RNG = 42
df = pd.read_csv("50_marketing_cleaned.csv")
print(df.shape); df.head(3)

# %% [markdown]
"""
## 1. K-Means implementation

* **k-means++ initialisation**: the first centroid is a uniformly random point; each further
  centroid is sampled with probability proportional to D(x)^2, the squared distance to the nearest
  centroid already chosen. This spreads the seeds out and gives an O(log k) approximation
  guarantee in expectation, removing most of the bad local optima of random initialisation.
* **Lloyd iterations**: assign every point to the nearest centroid (squared Euclidean distance),
  then move every centroid to the mean of its points. Each step cannot increase the inertia
  (sum of squared distances to the assigned centroid), so the algorithm converges.
* **Convergence criterion**: stop when the labels do not change *or* the largest centroid
  movement is below `tol` (relative to the data scale), or after `max_iter` iterations.
* **Empty clusters**: if a centroid loses all its points, it is re-seeded at the point that is
  currently farthest from its own centroid (the largest contributor to the inertia). This keeps
  exactly k clusters and always lowers the inertia.
* **Multiple restarts** (`n_init`): the whole procedure is repeated with different seeds and the
  solution with the lowest inertia is kept - K-Means only finds a local optimum of a non-convex
  objective.
"""

# %%
class KMeansScratch:
    def __init__(self, n_clusters=3, n_init=10, max_iter=300, tol=1e-6, random_state=None, init="k-means++"):
        self.k, self.n_init, self.max_iter, self.tol = n_clusters, n_init, max_iter, tol
        self.random_state, self.init = random_state, init

    # ---- initialisation ------------------------------------------------- #
    def _init_centroids(self, X, rng):
        n = X.shape[0]
        if self.init == "random":
            return X[rng.choice(n, self.k, replace=False)].copy()
        centroids = np.empty((self.k, X.shape[1]))
        centroids[0] = X[rng.integers(n)]
        d2 = ((X - centroids[0]) ** 2).sum(axis=1)
        for j in range(1, self.k):
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
            centroids[j] = X[rng.choice(n, p=probs)]
            d2 = np.minimum(d2, ((X - centroids[j]) ** 2).sum(axis=1))
        return centroids

    @staticmethod
    def _sqdist(X, C):
        # ||x||^2 - 2 x.c + ||c||^2, clipped at 0 for numerical safety
        return np.maximum((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :], 0)

    # ---- one run -------------------------------------------------------- #
    def _run(self, X, rng):
        C = self._init_centroids(X, rng)
        labels = np.full(X.shape[0], -1)
        scale = np.sqrt(X.var(axis=0).sum())           # tol is relative to the data spread
        n_empty = 0
        for it in range(1, self.max_iter + 1):
            D = self._sqdist(X, C)
            new_labels = D.argmin(axis=1)
            new_C = C.copy()
            for j in range(self.k):
                members = X[new_labels == j]
                if len(members) == 0:                       # ---- empty cluster ----
                    n_empty += 1
                    far = np.argmax(D[np.arange(len(X)), new_labels])
                    new_C[j] = X[far]; new_labels[far] = j
                else:
                    new_C[j] = members.mean(axis=0)
            shift = np.sqrt(((new_C - C) ** 2).sum(axis=1)).max()
            converged = np.array_equal(new_labels, labels) or shift <= self.tol * scale
            C, labels = new_C, new_labels
            if converged:
                break
        inertia = self._sqdist(X, C)[np.arange(len(X)), labels].sum()
        return C, labels, inertia, it, n_empty

    # ---- public API ----------------------------------------------------- #
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best = None
        for r in range(self.n_init):
            res = self._run(X, rng)
            if best is None or res[2] < best[2]:
                best = res
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_, self.n_empty_events_ = best
        return self

    def predict(self, X):
        return self._sqdist(np.asarray(X, dtype=float), self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_

# %% [markdown]
"""
## 2. Features and scaling

**Clustering features** (behavioural + demographic, all numeric, none derived from campaign
responses):

| feature | why |
|---|---|
| Income | purchasing power |
| Total_Spending (log1p) | value of the customer; heavily right-skewed so log-transformed |
| Total_Purchases | activity across web, catalogue and store |
| NumWebVisitsMonth | digital engagement (also anti-correlated with spending) |
| NumDealsPurchases | price sensitivity |
| Recency | days since last purchase (engagement freshness) |
| Age | life stage |
| Total_Children | household composition |
| Customer_Tenure_Days | relationship length |

Excluded: `Response`, `AcceptedCmp1-5`, `Total_Accepted_Cmp` (reserved for Section 3), `Education`
and `Complain` (held out for the chi-square validation), `Marital_Status` (nominal), the individual
`Mnt*` and `Num*` columns (they are components of the totals and would over-weight spending in the
distance), identifiers and flags.

**Scaling: z-score standardisation** (fit on the same data, since clustering is unsupervised there is
no leakage issue). K-Means minimises squared Euclidean distance, so a feature's influence is
proportional to its variance. Unscaled, `Income` (sd ~21 000) would dominate every other feature
(`Total_Children` sd ~0.7, `Recency` sd ~29) by a factor of 10^6 in squared distance - the result
would simply be an income binning. After standardisation every feature contributes comparably.

**Why not one-hot encode categoricals for K-Means?** A one-hot column is binary; the Euclidean
distance between two customers differing in one category is always sqrt(2) regardless of meaning,
the "mean" of a one-hot column is a proportion (the centroid is not a valid category), and a
nominal variable with m levels injects m dimensions each with tiny variance that all point in
orthogonal directions - the geometry K-Means assumes (spherical, continuous clusters around a
mean) does not hold. Mixed data is better handled by k-prototypes / Gower distance, or, as here,
by clustering on the numeric features and *validating* the categoricals afterwards.
"""

# %%
FEATS = ["Income", "Total_Spending", "Total_Purchases", "NumWebVisitsMonth", "NumDealsPurchases",
         "Recency", "Age", "Total_Children", "Customer_Tenure_Days"]
Xorig = df[FEATS].copy()
Xt = Xorig.copy(); Xt["Total_Spending"] = np.log1p(Xt["Total_Spending"])
scaler = StandardScaler().fit(Xt)
X = scaler.transform(Xt)
print(X.shape); pd.DataFrame(X, columns=FEATS).describe().loc[["mean", "std"]].round(2)

# %% [markdown]
"""
### Verification against `sklearn.cluster.KMeans`
Same k, both with k-means++ and 10 restarts. Inertia should agree to within the randomness of the
restarts and the two labelings should have an adjusted Rand index close to 1 (ARI = 1 means
identical partitions up to relabelling).
"""

# %%
ver = []
for k in [3, 4, 5, 6]:
    ours = KMeansScratch(n_clusters=k, n_init=10, random_state=RNG).fit(X)
    sk = KMeans(n_clusters=k, n_init=10, random_state=RNG).fit(X)
    ver.append(dict(k=k, inertia_ours=ours.inertia_, inertia_sklearn=sk.inertia_,
                    rel_diff=(ours.inertia_ - sk.inertia_) / sk.inertia_, ARI=adjusted_rand_score(ours.labels_, sk.labels_),
                    iters=ours.n_iter_, empty_events=ours.n_empty_events_))
ver = pd.DataFrame(ver); ver.round(4)

# %%
# demonstrate the empty-cluster handling on an adversarial case: k larger than the number of distinct points
toy = np.array([[0, 0], [0, 0], [0, 0], [10, 10], [10, 10]], dtype=float)
km_toy = KMeansScratch(n_clusters=4, n_init=1, random_state=0, init="random").fit(toy)
print("toy labels:", km_toy.labels_, "| empty-cluster re-seed events:", km_toy.n_empty_events_, "| inertia:", km_toy.inertia_)
# and random vs k-means++ initialisation on the real data (single run each, 20 seeds)
rand_in = [KMeansScratch(n_clusters=5, n_init=1, random_state=s, init="random").fit(X).inertia_ for s in range(20)]
pp_in = [KMeansScratch(n_clusters=5, n_init=1, random_state=s).fit(X).inertia_ for s in range(20)]
print(f"k=5, single run: random init inertia mean={np.mean(rand_in):.0f} sd={np.std(rand_in):.0f} | k-means++ mean={np.mean(pp_in):.0f} sd={np.std(pp_in):.0f}")

# %% [markdown]
"""
*Reading the two checks above.* The toy example shows that a cluster that becomes empty is re-seeded
(the `empty-cluster re-seed events` counter is > 0) and the run still returns exactly k clusters.
For the real data the single-run inertias of random and k-means++ initialisation overlap: k-means++
reduces the *worst case* (it never starts with two seeds in the same blob) but, because the D^2
sampling favours far-away points, it sometimes seeds on the isolated high-income / high-spend
customers, which costs a little inertia on average on this outlier-rich data. With 10 restarts both
schemes converge to the same best solution, which is exactly why the restarts are kept.
"""

# %% [markdown]
"""
## 3. Choosing k (2 ... 10): elbow, silhouette and stability

* **Elbow**: inertia always decreases with k; we look for the k after which the marginal gain
  flattens.
* **Silhouette**: mean over points of (b - a) / max(a, b), where a is the mean distance to the own
  cluster and b the mean distance to the nearest other cluster; higher is better (range -1 to 1).
* **Stability**: (i) ARI between the solutions obtained from 10 different random seeds (single
  restart each) - a good k gives the same partition regardless of the seed; (ii) bootstrap
  stability - fit on a 80 % subsample, predict the whole data set, compare with the reference
  partition by ARI (20 repetitions).
"""

# %%
KS = range(2, 11)
sel = []
ref_models = {}
for k in KS:
    t0 = time.time()
    ref = KMeansScratch(n_clusters=k, n_init=10, random_state=RNG).fit(X); ref_models[k] = ref
    sil = silhouette_score(X, ref.labels_, random_state=RNG)
    seeds = [KMeansScratch(n_clusters=k, n_init=1, random_state=s).fit(X).labels_ for s in range(10)]
    ari_seed = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(seeds, 2)])
    rng = np.random.default_rng(RNG)
    ari_boot = []
    for b in range(20):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        m = KMeansScratch(n_clusters=k, n_init=5, random_state=int(rng.integers(1e9))).fit(X[idx])
        ari_boot.append(adjusted_rand_score(ref.labels_, m.predict(X)))
    sel.append(dict(k=k, inertia=ref.inertia_, silhouette=sil, ARI_seeds=ari_seed, ARI_bootstrap=np.mean(ari_boot),
                    ARI_bootstrap_sd=np.std(ari_boot), min_cluster_size=np.bincount(ref.labels_).min(), secs=time.time() - t0))
sel = pd.DataFrame(sel)
sel["inertia_drop_%"] = (-sel.inertia.diff() / sel.inertia.shift()) * 100
sel.round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(sel.k, sel.inertia, "o-"); axes[0].set_title("Elbow: inertia vs k"); axes[0].set_xlabel("k"); axes[0].set_ylabel("inertia (within-cluster SS)")
axes[1].plot(sel.k, sel.silhouette, "o-", color="#DD8452"); axes[1].set_title("Mean silhouette vs k"); axes[1].set_xlabel("k")
axes[2].plot(sel.k, sel.ARI_seeds, "o-", label="ARI across seeds"); axes[2].errorbar(sel.k, sel.ARI_bootstrap, yerr=sel.ARI_bootstrap_sd, fmt="s--", capsize=3, label="ARI bootstrap (80 %)")
axes[2].set_title("Stability vs k"); axes[2].set_xlabel("k"); axes[2].legend()
for ax in axes: ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/section2/kmeans_k_selection.png"); plt.show()

# %% [markdown]
"""
**Decision.** The elbow is soft (typical for customer data - there are no well-separated groups,
only a continuum): the inertia drops by ~15 % from k = 2 to 3 and by only ~7 % per extra cluster
afterwards, so the knee is at **k = 3**. The silhouette is highest for k = 2 (0.26) and k = 3 (0.24)
and falls to ~0.15-0.19 for k >= 4. Stability tells the same story: for k = 2 and 3 the partition
is practically identical across random seeds (ARI ~0.98-0.99) and across 80 % bootstrap samples
(ARI ~0.97), whereas for k = 4 the seed-to-seed ARI collapses to ~0.67 (the fourth cluster is
carved out differently from run to run) and it keeps degrading for larger k.

We therefore choose **k = 3**. k = 2 would merely split "affluent/high-spend" from
"budget/low-spend", which the Income x Spending scatter already shows; k = 4 would add a business-
wise attractive split of the low spenders into "young low-income" vs. "older recent families", but
that split is not reproducible (ARI 0.67), so campaigns designed on it would target a different
group every time the model is refitted. From a business point of view a usable segmentation needs
(i) few enough segments to design distinct treatments, (ii) segments that are stable over time and
samples, (iii) segments describable in plain language - three segments satisfy all three, and
three distinct outreach strategies (premium, value/deals, re-activation) are realistic for a
marketing team to run.
"""

# %%
K_FINAL = 3
km = ref_models[K_FINAL]
df["Cluster"] = km.labels_
sil_samples = silhouette_samples(X, df.Cluster)
print("cluster sizes:", df.Cluster.value_counts().sort_index().to_dict())
print("mean silhouette per cluster:", pd.Series(sil_samples).groupby(df.Cluster).mean().round(3).to_dict())

# PCA view of the clusters
pca = PCA(n_components=2, random_state=RNG).fit(X); P = pca.transform(X)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for c in range(K_FINAL):
    axes[0].scatter(P[df.Cluster == c, 0], P[df.Cluster == c, 1], s=8, label=f"cluster {c} (n={np.sum(df.Cluster == c)})")
cen = pca.transform(km.cluster_centers_); axes[0].scatter(cen[:, 0], cen[:, 1], marker="X", s=150, c="k", label="centroids")
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var)"); axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var)"); axes[0].legend(fontsize=8); axes[0].set_title("Clusters in PCA space")
for c in range(K_FINAL):
    axes[1].scatter(df.Income[df.Cluster == c], df.Total_Spending[df.Cluster == c], s=8, label=f"cluster {c}")
axes[1].set_xlabel("Income"); axes[1].set_ylabel("Total spending (2 years)"); axes[1].set_title("Clusters: Income vs Total spending"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("figures/section2/kmeans_clusters.png"); plt.show()
print("PCA loadings:\n", pd.DataFrame(pca.components_, columns=FEATS, index=["PC1", "PC2"]).round(2))

# %% [markdown]
"""
## 4. Cluster profiles (original units) and personas
"""

# %%
prof_cols = FEATS + ["MntWines", "MntMeatProducts", "MntGoldProds", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
                     "Kidhome", "Teenhome", "Has_Children", "Education_Level"]
profile = df.groupby("Cluster")[prof_cols].mean().T
profile["overall"] = df[prof_cols].mean()
profile = profile.round(1)
profile.loc["size"] = list(df.Cluster.value_counts().sort_index()) + [len(df)]
profile.loc["share %"] = list((df.Cluster.value_counts(normalize=True).sort_index() * 100).round(1)) + [100.0]
profile.loc["share with partner %"] = list((df.groupby("Cluster").Living_With.apply(lambda s: (s == "Partner").mean() * 100)).round(1)) + [round((df.Living_With == "Partner").mean() * 100, 1)]
display(profile)
medians = df.groupby("Cluster")[FEATS].median().round(1); print("medians:"); display(medians)

# %%
# standardised centroid plot (which features define each cluster)
cent = pd.DataFrame(km.cluster_centers_, columns=FEATS)
fig, ax = plt.subplots(figsize=(11, 4))
w = 0.2; xs = np.arange(len(FEATS))
for c in range(K_FINAL):
    ax.bar(xs + (c - 1.5) * w, cent.iloc[c], w, label=f"cluster {c}")
ax.axhline(0, color="k", lw=.8); ax.set_xticks(xs); ax.set_xticklabels(FEATS, rotation=30, ha="right"); ax.set_ylabel("centroid (z-score)")
ax.set_title("Cluster centroids in standardised units"); ax.legend()
plt.tight_layout(); plt.savefig("figures/section2/kmeans_centroids.png"); plt.show()

# %%
# Give each cluster a persona from its spending rank (deterministic, independent of label numbering)
order = df.groupby("Cluster").Total_Spending.mean().sort_values().index.tolist()
persona_names = {order[0]: "Budget-constrained low spenders", order[1]: "Established deal-seeking families", order[2]: "Affluent big spenders"}
for c in order:
    row = df[df.Cluster == c]
    print(f"Cluster {c} ({len(row)} customers, {len(row)/len(df):.0%}) -> '{persona_names[c]}': median income {row.Income.median():,.0f}, "
          f"median 2-yr spend {row.Total_Spending.median():,.0f}, avg children {row.Total_Children.mean():.2f}, median age {row.Age.median():.0f}, "
          f"median tenure {row.Customer_Tenure_Months.median():.0f} months, web visits/month {row.NumWebVisitsMonth.mean():.1f}, deal purchases {row.NumDealsPurchases.mean():.1f}")
df["Persona"] = df.Cluster.map(persona_names)

# %% [markdown]
"""
**Interpretation of the segments** (exact numbers in the profile table above):

* **Affluent big spenders** (~1/3 of customers) - highest income (median ~73 k), very high total
  spending (median ~1 200 over two years, concentrated in wine and meat), the most catalogue and
  store purchases, only ~3 web visits a month, almost no children, hardly any deal purchases. They
  are the retailer's profit engine and respond to premium offers, not discounts.
* **Established deal-seeking families** (~1/4) - middle income (~55 k), moderate spending (~600),
  a teenager at home, the longest tenure, the highest number of web purchases *and* of deal
  purchases (~4-5) and many web visits: loyal, price-aware families - loyalty programmes, bundles
  and online promotions fit them.
* **Budget-constrained low spenders** (~45 %) - lowest income (~30-40 k), very low spending
  (median < 100 over two years, i.e. a few purchases), young children at home, the shortest
  tenure, many web visits without buying. They are costly to serve with mass campaigns; selective
  re-activation and low-ticket offers are appropriate. (With k = 4 this group splits into
  "young low-income parents" and "older, recently acquired families", see the stability discussion.)
"""

# %% [markdown]
"""
### Do `Education` and `Complain` differ across clusters? (chi-square and Cramer's V)

Both columns were **not** used for clustering, so a significant association is genuine external
validation: the clusters capture something about the customers beyond the features they were
built from. Cramer's V = sqrt(chi2 / (n * (min(r, c) - 1))) is the effect size (0 = no
association, 1 = perfect); with n = 2054 even tiny effects are "significant", so V is what tells us
whether the difference matters.
"""

# %%
def chi2_cramer(a, b):
    ct = pd.crosstab(a, b)
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    n = ct.values.sum(); r, c = ct.shape
    v = np.sqrt(chi2 / (n * (min(r, c) - 1)))
    return ct, chi2, p, dof, v, exp.min()


tests = {}
for col in ["Education", "Complain"]:
    ct, chi2, p, dof, v, min_exp = chi2_cramer(df.Cluster, df[col])
    tests[col] = dict(chi2=chi2, p=p, dof=dof, cramers_v=v, min_expected=min_exp)
    print(f"{col}: chi2={chi2:.2f}, dof={dof}, p={p:.3g}, Cramer's V={v:.3f}, min expected count={min_exp:.1f}")
    display(pd.crosstab(df.Cluster, df[col], normalize="index").round(3))
# tests on the clustering features themselves (for the discussion below)
for col in ["Income", "Total_Spending"]:
    groups = [df.loc[df.Cluster == c, col] for c in range(K_FINAL)]
    F, p = stats.f_oneway(*groups); H, pk = stats.kruskal(*groups)
    print(f"{col}: one-way ANOVA F={F:.1f} p={p:.2g}; Kruskal H={H:.1f} p={pk:.2g}  <- meaningless, see below")

# %% [markdown]
"""
**Reading the tests.** `Education` differs across clusters with a small-to-moderate Cramer's V
(the affluent segment contains more PhD/Master holders, the budget segment more Basic/2nd-Cycle
education) - an external confirmation that the segments align with socio-economic status.
`Complain` is rare (about 1 % of customers), several expected counts are below 5, so the chi-square
approximation is fragile and the effect size is tiny: complaints are not concentrated in any
segment.

**Why significance tests on the clustering features prove nothing.** K-Means *chose* the
partition that maximises between-cluster separation on exactly those features. Testing whether
`Income` differs between clusters is testing a hypothesis that the algorithm was built to make
true: the null hypothesis of "no difference" is false by construction, the p-value is
astronomically small for *any* data (even pure noise clustered into k groups gives p ~ 0), and the
test's assumptions (groups defined independently of the outcome) are violated. This is
"double dipping" / selective inference: the same data is used to form the hypothesis and to test
it. Only variables **not** used in clustering (here Education, Complain, or in Section 3 the
response to the campaign) can provide valid evidence that the clusters are meaningful.
"""

# %%
# Save the cluster labels for Section 3 (an intermediate file) and a results json for the report
df[["ID", "Cluster", "Persona"]].to_csv("build/cluster_labels.csv", index=False)
df.to_csv("50_marketing_clustered.csv", index=False)
res = dict(features=FEATS, k_final=K_FINAL, verification=ver.round(4).to_dict(orient="records"), selection=sel.round(4).to_dict(orient="records"),
           sizes=df.Cluster.value_counts().sort_index().to_dict(), personas=persona_names, profile=profile.to_dict(), medians=medians.to_dict(),
           tests=tests, pca_var=pca.explained_variance_ratio_.round(3).tolist(),
           init_compare=dict(random_mean=float(np.mean(rand_in)), random_sd=float(np.std(rand_in)), pp_mean=float(np.mean(pp_in)), pp_sd=float(np.std(pp_in))))
json.dump(res, open("build/part2_results.json", "w"), indent=1, default=float)
print("saved build/cluster_labels.csv, 50_marketing_clustered.csv, build/part2_results.json")
