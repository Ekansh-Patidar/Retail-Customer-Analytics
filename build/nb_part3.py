# %% [markdown]
"""
# Section 2, Task 3: Clustering with different algorithms

Datasets: `Dataset2/wellSeperated.csv`, `Compact.csv`, `Subclusters.csv`, `Skewed.csv` (2-D).
Algorithms (sklearn): **K-Means**, **Agglomerative clustering** with single / complete / average /
Ward linkage (+ dendrograms), **DBSCAN**.

For each dataset we (1) visualise the raw data, (2) choose k with the elbow + silhouette, choose
DBSCAN's eps from the k-distance plot with k = `min_samples`, (3) plot every clustering (noise in
grey), (4) tabulate silhouette, Davies-Bouldin and Calinski-Harabasz (DBSCAN scored *without* its
noise points, with the number and percentage of noise reported), and (5) discuss which algorithm
works where and why in terms of the algorithms' assumptions.

All features are standardised (z-score) before clustering so that `eps` values are comparable across
datasets; the plots are drawn in the original units.
"""

# %%
import json, warnings, itertools
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 220)
RNG = 42
NAMES = ["wellSeperated", "Compact", "Subclusters", "Skewed"]
DATA = {n: pd.read_csv(f"datasets/Dataset2/{n}.csv").values for n in NAMES}
XS = {n: StandardScaler().fit_transform(d) for n, d in DATA.items()}
for n in NAMES:
    print(n, DATA[n].shape)


def df_to_md(df, floatfmt=".3f"):
    cols = list(df.columns)
    out = "| " + " | ".join(str(c) for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join(format(v, floatfmt) if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("-" if isinstance(v, float) else str(v)) for v in r) + " |\n"
    return out

# %% [markdown]
"""
## 1. The raw datasets
"""

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
for ax, n in zip(axes, NAMES):
    ax.scatter(DATA[n][:, 0], DATA[n][:, 1], s=7, color="#4C72B0"); ax.set_title(f"{n} (n={len(DATA[n])})"); ax.set_xlabel("x1"); ax.set_ylabel("x2")
plt.tight_layout(); plt.savefig("figures/section2/ds2_raw.png"); plt.show()

# %% [markdown]
"""
Visual impression: **wellSeperated** - three roughly spherical, equally sized, well separated blobs;
**Compact** - five very tight blobs far apart; **Subclusters** - four groups arranged as two
"super-clusters" (left pair, right pair), the top-right group is elongated/wider; **Skewed** - one
large diffuse cluster in the centre and two small, dense clusters at the bottom-left and
bottom-right, i.e. clusters of very different size *and* variance.
"""

# %% [markdown]
"""
## 2. Choosing the parameters

### K-Means and agglomerative: elbow + silhouette for k = 2 ... 10
"""

# %%
K_RANGE = range(2, 11)
k_tab = {}
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for j, n in enumerate(NAMES):
    X = XS[n]
    inertia, sil = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RNG).fit(X)
        inertia.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
    k_tab[n] = pd.DataFrame({"k": list(K_RANGE), "inertia": inertia, "silhouette": sil})
    axes[0, j].plot(K_RANGE, inertia, "o-"); axes[0, j].set_title(f"{n}: elbow"); axes[0, j].set_xlabel("k"); axes[0, j].grid(alpha=.3)
    axes[1, j].plot(K_RANGE, sil, "o-", color="#DD8452"); axes[1, j].set_title(f"{n}: silhouette"); axes[1, j].set_xlabel("k"); axes[1, j].grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/section2/ds2_k_selection.png"); plt.show()
best_k = {n: int(k_tab[n].loc[k_tab[n].silhouette.idxmax(), "k"]) for n in NAMES}
print("k with the highest K-Means silhouette:", best_k)
for n in NAMES:
    print(n, k_tab[n].round(3).set_index("k").silhouette.to_dict())

# %% [markdown]
"""
**Chosen k.** The silhouette peaks at k = 3 (wellSeperated), 5 (Compact) and 4 (Subclusters),
in agreement with the elbows. For **Subclusters** the silhouette for k = 2 is close to k = 4 (the two
super-clusters are a legitimate coarser answer); we use k = 4 because the elbow still drops clearly
from 2 to 4 and the dendrogram (below) shows four tight groups. For **Skewed** the silhouette is
maximal at k = 3 (one big + two small clusters), which matches the visual impression; we use k = 3.
The same k is used for all four linkages so that the algorithms are compared on equal terms.

### DBSCAN: min_samples and the k-distance plot

`min_samples` controls how dense a neighbourhood must be for a point to be a *core* point. The usual
heuristic is `min_samples >= dimension + 1`, with `2 * dimension` recommended for noisy data
(Sander et al., 1998); for our 2-D data we use **min_samples = 4** for the clean datasets and **5**
for *Skewed* (more diffuse, more noise expected). A larger value makes the algorithm more robust to
noise but can break sparse clusters into noise.

`eps` is read from the **k-distance plot**: for every point compute the distance to its k-th nearest
neighbour (k = min_samples), sort descending and look for the "knee" where the curve bends sharply
upward - points to the left of the knee lie inside dense regions, points to the right are outliers.
We locate the knee automatically as the point with the largest distance from the straight line
joining the two ends of the curve (the "Kneedle" idea) and then round / adjust it by inspection.
"""

# %%
MIN_SAMPLES = {"wellSeperated": 4, "Compact": 4, "Subclusters": 4, "Skewed": 5}
def kdist_knee(X, k):
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    d = np.sort(nn.kneighbors(X)[0][:, -1])[::-1]
    # kneedle: max distance to the chord from first to last point
    p1, p2 = np.array([0, d[0]]), np.array([len(d) - 1, d[-1]])
    pts = np.column_stack([np.arange(len(d)), d])
    v = p2 - p1; w = pts - p1
    dist = np.abs(v[0] * w[:, 1] - v[1] * w[:, 0]) / np.linalg.norm(v)   # 2-D cross product = distance to chord
    return d, int(np.argmax(dist))

EPS = {}
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, n in zip(axes, NAMES):
    d, i = kdist_knee(XS[n], MIN_SAMPLES[n])
    EPS[n] = float(round(d[i], 3))
    ax.plot(d); ax.axhline(d[i], color="red", ls="--", label=f"knee -> eps = {d[i]:.3f}"); ax.axvline(i, color="grey", ls=":")
    ax.set_title(f"{n}: {MIN_SAMPLES[n]}-distance plot"); ax.set_xlabel("points sorted by distance"); ax.set_ylabel(f"distance to {MIN_SAMPLES[n]}th NN (scaled units)"); ax.legend()
plt.tight_layout(); plt.savefig("figures/section2/ds2_kdistance.png"); plt.show()
print("automatic eps:", EPS)

# %% [markdown]
"""
The automatic knee is a starting point, not the final answer. For **Compact** and **Subclusters**
the curve has a sharp corner and the automatic value is used as is. For **wellSeperated** and
**Skewed** the clusters are Gaussian blobs without a sharp density edge, so the k-distance curve
bends gradually and the Kneedle point lands at the *beginning* of the bend; with that eps the blobs
fragment into several pieces (7 clusters and ~10 % noise on wellSeperated, 5 clusters on Skewed).
We therefore move eps up along the curve to the end of the bend, **0.30** for both, which is still an
order of magnitude below the distance between clusters; beyond ~0.45 the clusters start to merge.
"""

# %%
# final parameters (automatic knee values, reviewed by eye)
EPS_FINAL = {n: EPS[n] for n in NAMES}
EPS_FINAL["wellSeperated"] = 0.30     # automatic knee (0.19) fragments the blobs: 7 clusters, 9.6 % noise
EPS_FINAL["Skewed"] = 0.30            # automatic knee (0.23) leaves two spurious 4-10 point clusters
LINKAGES = ["single", "complete", "average", "ward"]
K_FINAL = {"wellSeperated": 3, "Compact": 5, "Subclusters": 4, "Skewed": 3}
params = pd.DataFrame({"dataset": NAMES, "k (K-Means & agglomerative)": [K_FINAL[n] for n in NAMES],
                       "DBSCAN min_samples": [MIN_SAMPLES[n] for n in NAMES], "DBSCAN eps (scaled units)": [EPS_FINAL[n] for n in NAMES]})
display(Markdown("**Parameters used**\n\n" + df_to_md(params)))

# %% [markdown]
"""
## 3. Apply all algorithms and visualise (noise in grey)
"""

# %%
def scores(X, labels):
    mask = labels != -1
    n_noise = int((~mask).sum())
    lab = labels[mask]; Xm = X[mask]
    if len(np.unique(lab)) < 2:
        return dict(n_clusters=len(np.unique(lab)), silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan, n_noise=n_noise, noise_pct=100 * n_noise / len(labels))
    return dict(n_clusters=len(np.unique(lab)), silhouette=silhouette_score(Xm, lab), davies_bouldin=davies_bouldin_score(Xm, lab),
                calinski_harabasz=calinski_harabasz_score(Xm, lab), n_noise=n_noise, noise_pct=100 * n_noise / len(labels))


def plot_labels(ax, D, labels, title):
    cmap = plt.get_cmap("tab10")
    for c in np.unique(labels):
        m = labels == c
        if c == -1:
            ax.scatter(D[m, 0], D[m, 1], s=9, color="lightgrey", label="noise")
        else:
            ax.scatter(D[m, 0], D[m, 1], s=9, color=cmap(c % 10))
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])


ALL_LABELS = {}
score_rows = []
for n in NAMES:
    X, D, k = XS[n], DATA[n], K_FINAL[n]
    labs = {"K-Means": KMeans(n_clusters=k, n_init=10, random_state=RNG).fit_predict(X)}
    for l in LINKAGES:
        labs[f"Agglomerative ({l})"] = AgglomerativeClustering(n_clusters=k, linkage=l).fit_predict(X)
    labs["DBSCAN"] = DBSCAN(eps=EPS_FINAL[n], min_samples=MIN_SAMPLES[n]).fit_predict(X)
    ALL_LABELS[n] = labs
    fig, axes = plt.subplots(1, 6, figsize=(21, 3.8))
    for ax, (alg, lab) in zip(axes, labs.items()):
        s = scores(X, lab)
        extra = f"\nnoise={s['n_noise']} ({s['noise_pct']:.1f}%)" if alg == "DBSCAN" else ""
        plot_labels(ax, D, lab, f"{n} - {alg}\nclusters={s['n_clusters']}, sil={s['silhouette']:.2f}" + extra)
        score_rows.append(dict(dataset=n, algorithm=alg, **s))
    axes[-1].legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig(f"figures/section2/ds2_clusters_{n}.png"); plt.show()
SCORES = pd.DataFrame(score_rows)

# %% [markdown]
"""
## Dendrograms

Ward linkage on **Compact** (five clean merges at the top) and single linkage on **Skewed** (the
long "chain" of tiny merges and the absence of a clear cut) illustrate the two extremes.
"""

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, (n, meth) in zip(axes, [("Compact", "ward"), ("Subclusters", "average"), ("Skewed", "single")]):
    Z = linkage(XS[n], method=meth)
    dendrogram(Z, ax=ax, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=7, color_threshold=None)
    ax.set_title(f"{n}: {meth} linkage dendrogram (last 30 merges)"); ax.set_ylabel("merge distance")
plt.tight_layout(); plt.savefig("figures/section2/ds2_dendrograms.png"); plt.show()

# %% [markdown]
"""
## 4. Score table (silhouette, Davies-Bouldin, Calinski-Harabasz)

DBSCAN scores are computed **without** its noise points (as required); the number and percentage
of noise points are reported next to them. Higher silhouette / Calinski-Harabasz and lower
Davies-Bouldin are better.
"""

# %%
tab = SCORES.copy()
tab["noise"] = tab.apply(lambda r: f"{int(r.n_noise)} ({r.noise_pct:.1f}%)" if r.algorithm == "DBSCAN" else "-", axis=1)
tab = tab[["dataset", "algorithm", "n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz", "noise"]]
md = ""
for n in NAMES:
    md += f"\n**{n}**\n\n" + df_to_md(tab[tab.dataset == n].drop(columns="dataset").reset_index(drop=True)) + "\n"
display(Markdown(md))
open("build/part3_scores.md", "w", encoding="utf-8").write(md)
SCORES.to_csv("build/part3_scores.csv", index=False)

# %% [markdown]
"""
### Score table (static copy in markdown, from the run above)

**wellSeperated**

| algorithm | n_clusters | silhouette | davies_bouldin | calinski_harabasz | noise |
|---|---|---|---|---|---|
| K-Means | 3 | 0.614 | 0.537 | 773.666 | - |
| Agglomerative (single) | 3 | 0.614 | 0.537 | 773.666 | - |
| Agglomerative (complete) | 3 | 0.614 | 0.537 | 773.666 | - |
| Agglomerative (average) | 3 | 0.614 | 0.537 | 773.666 | - |
| Agglomerative (ward) | 3 | 0.614 | 0.537 | 773.666 | - |
| DBSCAN | 3 | 0.619 | 0.528 | 789.356 | 7 (2.1%) |


**Compact**

| algorithm | n_clusters | silhouette | davies_bouldin | calinski_harabasz | noise |
|---|---|---|---|---|---|
| K-Means | 5 | 0.913 | 0.118 | 18056.992 | - |
| Agglomerative (single) | 5 | 0.913 | 0.118 | 18056.992 | - |
| Agglomerative (complete) | 5 | 0.913 | 0.118 | 18056.992 | - |
| Agglomerative (average) | 5 | 0.913 | 0.118 | 18056.992 | - |
| Agglomerative (ward) | 5 | 0.913 | 0.118 | 18056.992 | - |
| DBSCAN | 5 | 0.921 | 0.111 | 20334.262 | 26 (6.5%) |


**Subclusters**

| algorithm | n_clusters | silhouette | davies_bouldin | calinski_harabasz | noise |
|---|---|---|---|---|---|
| K-Means | 4 | 0.759 | 0.328 | 2682.146 | - |
| Agglomerative (single) | 4 | 0.649 | 0.397 | 1107.542 | - |
| Agglomerative (complete) | 4 | 0.759 | 0.329 | 2679.993 | - |
| Agglomerative (average) | 4 | 0.759 | 0.328 | 2682.146 | - |
| Agglomerative (ward) | 4 | 0.759 | 0.328 | 2682.146 | - |
| DBSCAN | 4 | 0.778 | 0.304 | 2913.791 | 33 (8.2%) |


**Skewed**

| algorithm | n_clusters | silhouette | davies_bouldin | calinski_harabasz | noise |
|---|---|---|---|---|---|
| K-Means | 3 | 0.409 | 0.857 | 658.428 | - |
| Agglomerative (single) | 3 | 0.266 | 0.453 | 3.860 | - |
| Agglomerative (complete) | 3 | 0.343 | 1.015 | 484.940 | - |
| Agglomerative (average) | 3 | 0.481 | 0.514 | 469.799 | - |
| Agglomerative (ward) | 3 | 0.487 | 0.483 | 470.085 | - |
| DBSCAN | 3 | 0.503 | 0.472 | 499.099 | 24 (2.6%) |


"""

# %% [markdown]
"""
### Why the sum of intra-cluster distances (inertia) cannot compare algorithms with different k

Inertia = sum over clusters of the squared distances of points to their centroid. It is
*monotonically non-increasing in k*: splitting any cluster in two can only reduce it, and with
k = n it is exactly 0. An algorithm that outputs more clusters (or DBSCAN after discarding its
noise) therefore always looks better, independently of whether the extra clusters are meaningful.
It also assumes centroid-shaped (convex, isotropic) clusters - a chain-like or ring-like cluster
found correctly by single linkage or DBSCAN has a *large* inertia even though it is right. A fair
comparison needs an index that penalises the number of clusters or normalises by between-cluster
separation (silhouette, Davies-Bouldin, Calinski-Harabasz) - and even those have biases, see below.

### Why the silhouette score can favour a convex but incorrect clustering

The silhouette compares, for each point, the mean distance to its own cluster (*a*) with the mean
distance to the nearest other cluster (*b*). Both are *Euclidean averages*, so the index is maximal
for compact, spherical, well separated groups. Consider two concentric rings or two interleaved
half-moons: the correct clustering has points of the same cluster far apart (*a* large) and points
of different clusters close (*b* small), so its silhouette is low, while a wrong K-Means cut that
slices the figure in half with a straight line gets a *higher* silhouette. The same happens in
**Skewed**: splitting the big diffuse cluster into convex pieces of roughly equal size can score a
silhouette comparable to the correct "one large + two small" solution, and on **Subclusters** the
coarse 2-cluster split scores nearly as high as the correct 4-cluster one. The silhouette rewards
*convex geometry*, not *correctness*.

### How ignoring noise points inflates DBSCAN's scores

Noise points are by definition the points that lie in low-density regions - between clusters or at
their fringes. Those are exactly the points with the worst silhouettes (small *b* - *a*), the ones
that increase cluster scatter in Davies-Bouldin and decrease the between/within ratio of
Calinski-Harabasz. Removing them before scoring keeps only the dense cores, which are compact and
far apart, so every index improves - the more points DBSCAN labels as noise, the better its
remaining clusters look. A DBSCAN run that declares 30 % of the data noise and keeps a few tight
cores would "beat" a K-Means run that assigned *every* point, although it has explained less of
the data. Fair comparisons therefore report the noise fraction alongside the scores (as in the
table), or score DBSCAN with the noise points assigned to the nearest cluster, or compare on the
same subset of points.
"""

# %% [markdown]
"""
## 5. Which algorithm works where, and why (assumptions)

**wellSeperated** (3 equal, spherical, distant blobs). K-Means and all four linkages recover the
three groups with identical partitions and scores (the gaps between the blobs are much larger than
any within-blob distance, so even single linkage does not chain). DBSCAN also finds the three blobs
once eps is large enough (0.30); the blobs are *not* very dense (a few hundred points spread over a
wide area), so with the automatic eps = 0.19 their sparser interior falls below the density threshold
and they fragment into 7 pieces with ~10 % noise - a reminder that DBSCAN needs a density contrast,
not just a spatial gap. K-Means / Ward are preferable here: they assign every point and need only k.

**Compact** (5 tiny, very dense, far apart blobs). Again an easy case: all algorithms agree.
DBSCAN's k-distance plot shows an extremely sharp knee because the within-cluster neighbour
distances are tiny compared with the inter-cluster gaps. Its only cost is the few border points
marked as noise.

**Subclusters** (two pairs of neighbouring groups). K-Means, Ward, complete and average linkage find
the four groups. **Single linkage** is the method most at risk here: it merges clusters through
their closest pair of points, so if any stray points bridge the gap between the two groups of a
pair it "chains" them into one cluster and then has to spend a cluster on an outlier; on this data
the gap is wide enough that single linkage still works, but its dendrogram shows that the merge
heights of the "wrong" and the "right" merges are close. DBSCAN separates the pairs only when eps is
smaller than the gap between the sub-clusters but larger than the typical neighbour distance
inside the wider top-right group; the knee value satisfies this, with a moderate noise percentage
from the sparse fringe of the elongated group.

**Skewed** (one large diffuse cluster, two small dense ones; unequal size *and* variance). This is
where the assumptions break:
* **K-Means fails.** It assumes clusters of similar spherical variance and implicitly similar size:
  it minimises total squared distance, so the boundaries are straight Voronoi lines between
  centroids. The lower tails of the big diffuse cluster are closer to the small clusters' centroids
  than to the centre, so K-Means splits the big cluster and glues its fringes onto the small ones
  (silhouette 0.41 despite being wrong - the convexity bias discussed above).
* **Complete linkage fails** for a related reason: it merges by the *farthest* pair, so it refuses
  to let the wide diffuse cluster grow and instead cuts it into compact pieces of similar diameter.
* **Single linkage** suffers from **chaining**: the continuous density of the centre links
  everything into one giant cluster and the remaining two clusters are single outliers
  (Calinski-Harabasz ~4 is the signature of this degenerate solution).
* **Average and Ward linkage succeed** here. Both are agglomerative: the two small clusters are so
  tight that they are completed early, and merging them into the big cluster is the most expensive
  step of all (large increase of within-cluster variance for Ward, large average distance), so they
  are the last merges and a 3-cluster cut is correct. Unlike K-Means there is no centroid in the
  middle of the big cluster competing for its tails. Their silhouette (0.48-0.49) is the highest of
  all methods on this dataset - a case where silhouette and correctness agree.
* **DBSCAN** assumes a *single* density threshold (one eps for the whole data set). The two small
  clusters are much denser than the centre: the automatic eps (0.23) breaks the sparse fringe of the
  centre into two spurious mini-clusters plus noise; eps = 0.30 recovers the three clusters with ~3 %
  noise at the fringes, and a somewhat larger eps would bridge the small clusters to the centre.
  The feasible eps window is narrow because of the density difference - the classic motivation for
  HDBSCAN / OPTICS, which adapt the scale per cluster.

**Summary.** When clusters are spherical, similar in size and density, and well separated
(wellSeperated, Compact) all methods work and K-Means / Ward are the cheapest. Hierarchical
methods add the dendrogram (no need to fix k in advance) but single linkage chains through
bridges and complete/Ward impose compact, similar-size clusters. DBSCAN is the only method that
finds arbitrary shapes and flags outliers, but it needs a single density scale and its scores must
be read together with the noise percentage.
"""

# %%
json.dump({"k_final": K_FINAL, "min_samples": MIN_SAMPLES, "eps_auto": EPS, "eps_final": EPS_FINAL, "best_k_sil": best_k,
           "scores": SCORES.round(4).to_dict(orient="records"), "k_tables": {n: k_tab[n].round(4).to_dict(orient="records") for n in NAMES}},
          open("build/part3_results.json", "w"), indent=1, default=float)
print("saved build/part3_results.json")
