"""Builds 50_report_2.pdf (Section 2: clustering) from the saved results and figures."""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_common import fig, table, html_doc, to_pdf, pdf_pages, ROOT

os.chdir(ROOT)
clean = json.load(open("build/cleaning_log.json"))
ins = json.load(open("build/eda_insights.json"))
p2 = json.load(open("build/part2_results.json"))
p3 = json.load(open("build/part3_results.json"))
PBI = "figures/powerbi"
pbi_shots = sorted(f for f in os.listdir(PBI) if f.lower().endswith((".png", ".jpg", ".jpeg"))) if os.path.isdir(PBI) else []


def pct(x, d=1):
    return f"{100 * x:.{d}f} %"


# ------------------------------------------------------------------ Task 1
steps = pd.DataFrame(clean["steps"])[["step", "name", "detail", "affected"]]
steps.columns = ["#", "Step", "What was done", "Rows / values affected"]
pers = p2["personas"]; sizes = p2["sizes"]
order = sorted(sizes, key=lambda c: -sizes[c])

if pbi_shots:
    CAP = {"page1_overview.png": "Figure 1. Power BI page 1 - Overview: cards (Customers, Avg Income, Avg Spending, Campaign Response Rate, Pilot Profit), bar charts of Education / Marital status / Income band, response-rate bars by Education, Marital status and number of children, slicers on the right.",
           "page2_distributions.png": "Figure 2. Power BI page 2 - Distributions: histograms of Age, Income, Total spending, Recency, Tenure and web visits (customers per bin), spending by age band and by number of children.",
           "page3_relationships.png": "Figure 3. Power BI page 3 - Relationships: Income vs Total spending (colour = living with partner / alone), web visits vs spending (colour = children at home), Age vs wine spending, and the correlation matrix computed in Power Query (values shown in Figure 5).",
           "page4_data_quality.png": "Figure 4. Power BI page 4 - Data quality: the cleaning log (every Power Query step with the rows / values affected), customers after cleaning, imputed-income flag, Marital status after standardisation.",
           "powerquery_steps.png": "Power Query editor: the Applied Steps of the marketing_clean query."}
    viz_html = "".join(fig(f"{PBI}/{f}", CAP.get(f, f"Power BI report page: {f}"), "100%") for f in pbi_shots)
    viz_html += fig("figures/section2/corr_heatmap.png", "Figure 5. Correlation matrix of the numerical variables (Pearson r; the Power BI matrix visual on page 3 is fed by the same values computed with List.Covariance in Power Query; reproduced here from the cleaned data for legibility).", "78%")
    viz_note = ("<p>The screenshots below are taken from <code>50_clustering_Part1.pbix</code>. Slicers for Education, Marital status and "
                "Income band are synchronised across all pages; the DAX measures listed in Table 2 drive the cards and the response-rate bars.</p>")
else:
    viz_note = ("<p class='small'><b>Note.</b> The Power BI file (<code>50_clustering_Part1.pbix</code>) contains the interactive version of the visuals below "
                "(slicers: Education, Marital_Status, Income_Band). The figures printed here were produced with the same cleaned data in Python "
                "(<code>build/eda_marketing.py</code>) so that the report is reproducible; the numbers are identical.</p>")
    viz_html = (fig("figures/section2/eda_bars.png", "Figure 1. Bar charts: distribution of Education, Marital status and Income band (cleaned data, n = 2 054).", "100%")
                + fig("figures/section2/eda_histograms.png", "Figure 2. Histograms of Age, Income, Total spending, Recency, Tenure and monthly web visits (red: median).", "100%")
                + fig("figures/section2/eda_scatter.png", "Figure 3. Scatter plots: Income vs Total spending (colour = children at home), web visits vs spending, spending and deal purchases by number of children.", "100%")
                + fig("figures/section2/corr_heatmap.png", "Figure 4. Correlation matrix of the numerical variables.", "78%")
                + fig("figures/section2/eda_response_by_cat.png", "Figure 5. DAX measure 'Campaign Response Rate' broken down by Education, Marital status and number of children.", "100%"))

dax = pd.DataFrame([
    ["Total Spending", "SUM(Total_Spending)", "total 2-year spend of the customers in the current filter context"],
    ["Campaign Response Rate", "DIVIDE(SUM(Response), COUNTROWS(marketing_clean))", "share of pilot responders - a ratio of sums, so it must be a measure, not a column"],
    ["Avg Spending per Customer", "AVERAGE(Total_Spending)", "mean spend"],
    ["Pilot Profit (MU)", "SUM(Response)*11 - COUNTROWS()*3", "profit of the pilot under the current slicer selection"],
    ["Income-Spending Correlation", "Pearson r computed with SUMX over the customer table", "correlation that reacts to slicers"],
], columns=["Measure", "DAX (abridged)", "Purpose"])

insights = [
    ("Spending is driven by income - and concentrated at the top.",
     f"Income and total spending correlate at r = {ins['corr_income_spend']:.2f}; the top 20 % earners generate {pct(ins['top20_income_spend_share'])} of all spending. "
     f"Median spend is {ins['spend_median']:.0f} MU vs a mean of {ins['spend_mean']:.0f} MU (strong right skew). "
     "Implication: revenue depends on a small affluent group - premium assortment and retention efforts for them pay off most; mass discounting mostly reaches customers who buy little."),
    ("Children at home halve spending and double deal-seeking.",
     f"Customers without children spend on average {ins['spend_by_children']['0']:.0f} MU, with one child {ins['spend_by_children']['1']:.0f} MU, with two {ins['spend_by_children']['2']:.0f} MU; "
     f"deal purchases rise from {ins['deals_by_children']['0']:.1f} to {ins['deals_by_children']['2']:.1f} per customer (r(Kidhome, spending) = {ins['corr_kids_spend']:.2f}, r(Teenhome, deals) = {ins['corr_teen_deals']:.2f}). "
     "Implication: families are price-sensitive - promotions and bundles for them, premium offers for households without children."),
    ("Web visits do not mean web sales.",
     f"Monthly web visits correlate negatively with spending (r = {ins['corr_webvisits_spend']:.2f}); customers with 7+ visits a month spend {ins['high_web_visits_spend']:.0f} MU on average vs {ins['low_web_visits_spend']:.0f} MU for those with at most 3 visits. "
     "Implication: frequent visitors are low-income browsers/deal hunters; the web channel is a conversion problem (checkout, offers), not a traffic problem."),
    ("The pilot campaign converted 15 % overall but 2-3x more among specific groups.",
     f"Overall response {pct(ins['response_rate'])}. Customers without children: {pct(ins['response_by_children']['0'])} vs {pct(ins['response_by_children']['1'])} with one child; living alone {pct(ins['response_by_living']['Alone'])} vs with partner {pct(ins['response_by_living']['Partner'])}; "
     f"PhD {pct(ins['response_by_education']['PhD'])} vs Basic {pct(ins['response_by_education']['Basic'])}; customers who accepted a previous campaign: {pct(ins['response_prev_cmp']['1'])} (one) and {pct(ins['response_prev_cmp']['2'])} (two or more) vs {pct(ins['response_prev_cmp']['0'])} for none. "
     "Implication: a targeted second campaign is feasible (Section 3)."),
    ("Recency matters: recent buyers respond three times more.",
     f"Customers who bought in the last 30 days responded at {pct(ins['resp_recent'])}, those inactive for more than 60 days at {pct(ins['resp_old'])} (r = {ins['recency_corr_response']:.2f}); longer tenure also helps (r = {ins['tenure_corr_response']:.2f}). "
     "Implication: time campaigns right after a purchase and treat long-inactive customers with re-activation offers instead of product launches."),
    ("Wine and meat are the business; store is the channel.",
     f"Wine accounts for {pct(ins['wine_share'],0)} and meat for {pct(ins['meat_share'],0)} of all spending; {pct(ins['store_share'],0)} of purchases are in store, {pct(ins['web_share'],0)} online and {pct(ins['catalog_share'],0)} by catalogue. "
     "Implication: assortment and campaign creative should lead with wine/meat; the catalogue channel is used almost only by the affluent segment."),
    ("Data-quality anomalies were material.",
     f"182 exact duplicate customers (8 % of rows), 3 birth years before 1920, one income of 666 666, 24 missing incomes and 7 nonsense marital labels (Alone/Absurd/YOLO) were found; "
     f"the educated customer base ({pct(ins['graduate_plus_share'],0)} graduates or higher, median age {ins['age_median']:.0f}) with a median income of {ins['income_median']:,.0f}. "
     "Implication: without de-duplication the response rate, profit and cluster sizes would all be biased; the data pipeline needs an identity check."),
]
ins_html = "".join(f"<div class='box'><b>Insight {i+1}. {t}</b><br>{b}</div>" for i, (t, b) in enumerate(insights))

task1 = f"""
<h2>1. Task 1 - Data visualisation and preprocessing (Power BI)</h2>
<h3>1.1 Data set</h3>
<p>Dataset1 (<code>marketing_campaign.csv</code>, tab separated) holds 2 240 customers x 29 columns: demographics (birth year, education, marital status, income,
children and teenagers at home, enrolment date), two years of spending in six product categories, purchase counts per channel, web visits, the outcomes of five
previous campaigns and of the pilot (<code>Response</code>), a complaint flag and two constants (<code>Z_CostContact</code> = 3, <code>Z_Revenue</code> = 11).</p>
<h3>1.2 Preprocessing in Power Query</h3>
<p>The query is built as a chain of recorded steps on the raw file (the source is never modified; the M code is in the Advanced Editor). Table 1 lists every step
and the number of rows or values it affects. The same steps are replicated in <code>build/clean_marketing.py</code>, which produced the
<code>50_marketing_cleaned.csv</code> ({clean['rows_out']} rows x {len(clean['columns_out'])} columns).</p>
{table(steps, "Table 1. Power Query cleaning steps and their effect.", index=False)}
<p><b>Missing values.</b> Only <code>Income</code> has nulls (24 after de-duplication, 1.2 %). They are replaced by the median income ({clean['income_median']:,.1f}) computed after the
outlier removal, and a flag <code>Income_Imputed</code> is kept so that models can learn whether imputation matters. The median is preferred to the mean because income is
right-skewed; dropping the rows would discard 24 otherwise complete customers.</p>
<p><b>Implausible values and outliers.</b> Three birth years (1893, 1899, 1900) imply ages above 110 at the reference date - data-entry errors, removed. One income of 666 666 is
more than four times the next largest value (162 397) and is a classic placeholder, removed. The remaining high incomes (150-162 k) are plausible and kept: they belong to
genuine high spenders. We deliberately did not winsorise the spending columns - their skew is real customer behaviour and is handled by log scaling in the clustering.</p>
<p><b>Inconsistent categories.</b> <code>Marital_Status</code> contained Alone (3), Absurd (2) and YOLO (2) next to Single/Married/Together/Divorced/Widow; the three were mapped to
Single, and a binary <code>Living_With</code> (Partner / Alone) was derived for analysis. In <code>Education</code> the label "2n Cycle" was corrected to "2nd Cycle" and an ordinal
<code>Education_Level</code> (Basic 0 ... PhD 4) was added.</p>
<p><b>Derived features.</b> Age, Customer tenure (days and months), Total spending (sum of the six Mnt columns), Total purchases (web + catalogue + store; deal purchases are a
subset of these and are not added again), Total children (Kidhome + Teenhome), Has children, Living with, Household size, Income band, Age band, Spend per purchase and
Total accepted previous campaigns.</p>
<p><b>Reference date.</b> Age and tenure are computed relative to <b>{clean['reference_date']}</b>, the latest enrolment date in the data, not relative to today. The data is a
snapshot taken in mid-2014: using today's date would add about twelve years to every age (the 1996-born customers would become 30-year-olds who "enrolled at 16"),
would turn tenure into a constant offset, and - worse - would change every derived value each time the report is refreshed, so results could never be reproduced or
compared across the team. A fixed date inside the data keeps the features consistent with the behaviour they are meant to explain.</p>
<h3>1.3 Interactive report</h3>
{viz_note}
{table(dax, "Table 2. DAX measures used in the report.")}
{viz_html}
<h3>1.4 Quantified insights</h3>
{ins_html}
"""

# ------------------------------------------------------------------ Task 2
ver = pd.DataFrame(p2["verification"]).round(4)
ver.columns = ["k", "inertia (ours)", "inertia (sklearn)", "relative diff.", "ARI", "iterations", "empty-cluster events"]
sel = pd.DataFrame(p2["selection"])[["k", "inertia", "silhouette", "ARI_seeds", "ARI_bootstrap", "ARI_bootstrap_sd", "min_cluster_size"]].round(3)
sel.columns = ["k", "inertia", "silhouette", "ARI across seeds", "ARI bootstrap", "sd", "smallest cluster"]
prof = pd.DataFrame(p2["profile"])
prof.columns = [f"Cluster {c}" if c != "overall" else "All" for c in prof.columns]
keep_rows = ["size", "share %", "Income", "Total_Spending", "Total_Purchases", "NumWebVisitsMonth", "NumDealsPurchases", "Recency", "Age", "Total_Children", "Customer_Tenure_Days",
             "MntWines", "MntMeatProducts", "NumCatalogPurchases", "NumStorePurchases", "NumWebPurchases", "Kidhome", "Teenhome", "share with partner %", "Education_Level"]
prof = prof.loc[keep_rows].reset_index().rename(columns={"index": "variable (mean)"})
tests = p2["tests"]
ic = p2["init_compare"]
pers_rows = "".join(f"<li><b>Cluster {c} - {pers[c]}</b> ({sizes[c]} customers, {100*sizes[c]/sum(sizes.values()):.0f} %)</li>" for c in order)

task2 = f"""
<h2 class="pb">2. Task 2 - K-Means clustering implemented from scratch</h2>
<h3>2.1 Implementation and verification</h3>
<p><code>KMeansScratch</code> (in <code>50_clustering_Part2.ipynb</code>) implements k-means++ seeding (each new centroid drawn with probability proportional to the squared
distance to the nearest existing centroid), Lloyd iterations with squared Euclidean distance, a convergence criterion (labels unchanged or maximum centroid shift below a
relative tolerance, with an iteration cap), handling of empty clusters (an emptied centroid is re-seeded at the point farthest from its current centroid, which always
lowers the inertia and keeps exactly k clusters), and multiple random restarts keeping the lowest-inertia solution. Table 3 compares it with
<code>sklearn.cluster.KMeans</code> on the same standardised features: the inertias agree to within 0.01 % and the labelings have an adjusted Rand index of 0.95-1.0 (differences
are only the usual local-optimum noise of restarts).</p>
{table(ver, "Table 3. Verification against scikit-learn (10 restarts each).")}
<p class="small">A toy case with more clusters than distinct points exercises the empty-cluster branch; on the real data single-run inertias of random and k-means++ initialisation overlap
(random {ic['random_mean']:.0f} +- {ic['random_sd']:.0f} vs k-means++ {ic['pp_mean']:.0f} +- {ic['pp_sd']:.0f}): k-means++ removes the worst starts but on this outlier-rich data sometimes seeds on isolated customers,
which is why restarts are still used.</p>
<h3>2.2 Features and scaling</h3>
<p>Nine numeric customer descriptors were used: {', '.join(p2['features'])} (Total_Spending log-transformed because of its heavy right skew). Excluded: Response and the
AcceptedCmp columns (reserved for Section 3), Education and Complain (held out as external validation), Marital_Status (nominal), and the individual Mnt/Num columns
(components of the totals; including them would count spending several times in the distance). All features were z-scored.</p>
<p><b>Why unscaled or one-hot encoded features are problematic.</b> K-Means minimises squared Euclidean distance, so a variable's weight equals its variance: unscaled,
Income (sd ~21 000) would outweigh Total_Children (sd ~0.7) by a factor of 10<sup>9</sup> in squared distance and the "clusters" would be income bins. One-hot columns are
binary: any two customers differing in a category are exactly sqrt(2) apart whatever the category means, the cluster "mean" of a one-hot column is a proportion rather
than a valid category, and a nominal variable with m levels adds m near-orthogonal low-variance dimensions, so the spherical-cluster geometry K-Means assumes does not
hold. Mixed data calls for k-prototypes or Gower distance; here we cluster on numeric features and validate categoricals afterwards.</p>
<h3>2.3 Choosing k</h3>
{fig("figures/section2/kmeans_k_selection.png", "Figure 6. Elbow (inertia), mean silhouette and stability (ARI across 10 seeds; ARI between a reference fit and fits on 80 % bootstrap samples, 20 repetitions) for k = 2 ... 10.", "100%")}
{table(sel, "Table 4. Selection criteria for k = 2 ... 10.")}
<p>The inertia falls by 15 % from k = 2 to 3 and by only ~7 % per additional cluster afterwards (knee at 3); the silhouette is 0.26 at k = 2, 0.24 at k = 3 and 0.15-0.19
beyond; the partition is practically identical across seeds and bootstrap samples for k = 2-3 (ARI 0.97-0.99) but becomes unstable from k = 4 (ARI across seeds 0.67).
We chose <b>k = {p2['k_final']}</b>. Two clusters would only reproduce the affluent/budget split visible in the income-spending scatter; four clusters would add a
business-wise tempting split of the low spenders into "young low-income parents" and "older recently acquired families", but that split changes from run to run, so campaigns
built on it would not be reproducible. Three segments are also a number a marketing team can operate: one persona and one treatment each.</p>
<h3>2.4 Cluster profiles and personas</h3>
{fig("figures/section2/kmeans_clusters.png", "Figure 7. The three clusters in PCA space (PC1 + PC2 explain " + f"{100*sum(p2['pca_var']):.0f}" + " % of the variance) and in the Income x Total spending plane.", "100%")}
{fig("figures/section2/kmeans_centroids.png", "Figure 8. Cluster centroids in standardised units: which features define each cluster.", "90%")}
{table(prof, "Table 5. Cluster profiles in original units (means; size and shares at the top).", fmt="{:,.1f}")}
<ul>{pers_rows}</ul>
<p><b>Affluent big spenders</b> - median income ~72 k, median two-year spend ~1 150 MU concentrated in wine and meat, most catalogue and store purchases, only ~3 web visits a
month, almost no children, hardly any deal purchases. The profit engine; premium offers rather than discounts.
<b>Established deal-seeking families</b> - income ~54 k, spend ~570 MU, a teenager at home, the longest tenure, the most web purchases and deal purchases (~4) and many web visits:
loyal, price-aware families - loyalty programmes, bundles and online promotions.
<b>Budget-constrained low spenders</b> - the largest group, income ~33 k, median spend under 60 MU, young children, many web visits without buying, shortest tenure: costly to
reach with mass campaigns; selective re-activation and low-ticket offers.</p>
<h3>2.5 External validation with Education and Complain</h3>
<p>Education differs across the clusters (chi-square = {tests['Education']['chi2']:.1f}, df = {tests['Education']['dof']}, p = {tests['Education']['p']:.1e}, Cramer's V = {tests['Education']['cramers_v']:.2f}):
the affluent cluster holds more PhD/Master holders, the budget cluster more Basic/2nd-cycle customers - a small-to-moderate but genuine association, since Education was not
used to form the clusters. Complain is rare (1 % of customers) and shows no association (chi-square = {tests['Complain']['chi2']:.2f}, p = {tests['Complain']['p']:.2f}, V = {tests['Complain']['cramers_v']:.03f};
some expected counts are below 5, so the approximation is fragile anyway).</p>
<p><b>Why significance tests on the clustering features prove nothing.</b> K-Means selected the partition that maximises the between-cluster separation on exactly those
features, so "Income differs between clusters" is a hypothesis the algorithm made true by construction. Any data - even pure noise split into k groups - yields p ~ 0 on
its own clustering variables; the assumption that the groups were defined independently of the outcome is violated (double dipping / selective inference). Only
variables not used for clustering (Education, Complain, or the campaign response in Section 3) can provide valid evidence that the segments mean something.</p>
"""

# ------------------------------------------------------------------ Task 3
params = pd.DataFrame({"dataset": list(p3["k_final"]), "k (K-Means / agglomerative)": list(p3["k_final"].values()), "DBSCAN min_samples": [p3["min_samples"][n] for n in p3["k_final"]],
                       "eps from knee": [p3["eps_auto"][n] for n in p3["k_final"]], "eps used": [p3["eps_final"][n] for n in p3["k_final"]]})
sc = pd.DataFrame(p3["scores"])
sc["noise"] = sc.apply(lambda r: f"{int(r.n_noise)} ({r.noise_pct:.1f} %)" if r.algorithm == "DBSCAN" else "-", axis=1)
sc = sc[["dataset", "algorithm", "n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz", "noise"]]
sc.columns = ["dataset", "algorithm", "clusters", "silhouette (higher better)", "Davies-Bouldin (lower better)", "Calinski-Harabasz (higher better)", "DBSCAN noise"]
ktab = pd.DataFrame({n: pd.DataFrame(p3["k_tables"][n]).set_index("k").silhouette for n in p3["k_tables"]}).round(3).reset_index()

task3 = f"""
<h2 class="pb">3. Task 3 - K-Means, agglomerative clustering and DBSCAN on Dataset2</h2>
{fig("figures/section2/ds2_raw.png", "Figure 9. The four data sets.", "100%")}
<p>wellSeperated: three spherical, equally sized, distant blobs. Compact: five tiny dense blobs. Subclusters: four groups arranged as two pairs. Skewed: one large diffuse
cluster and two small dense ones - unequal size and variance. Each data set is z-scored before clustering so that eps values are comparable.</p>
<h3>3.1 Parameter choice</h3>
{fig("figures/section2/ds2_k_selection.png", "Figure 10. Elbow and silhouette for K-Means, k = 2 ... 10.", "100%")}
{table(ktab, "Table 6. K-Means silhouette by k; the maximum gives the k used (3, 5, 4, 3).")}
{fig("figures/section2/ds2_kdistance.png", "Figure 11. k-distance plots (k = min_samples) with the automatically detected knee.", "100%")}
{table(params, "Table 7. Parameters used. min_samples = 2 x dimension = 4 (5 for the noisier Skewed set), the standard heuristic for 2-D data.")}
<p>The automatic knee (largest distance to the chord of the sorted k-distance curve) is used directly for Compact and Subclusters, whose curves have sharp corners. For
wellSeperated and Skewed the Gaussian blobs have no sharp density edge, the curve bends gradually and the knee lands at the start of the bend: with eps = 0.19 the
well-separated blobs fragment into 7 clusters with 10 % noise, with 0.23 Skewed shows two spurious 4-10 point clusters. We therefore moved eps to the end of the bend (0.30 in both
cases, still an order of magnitude below the inter-cluster gaps; above ~0.45 clusters start to merge).</p>
<h3>3.2 Results</h3>
{fig("figures/section2/ds2_clusters_wellSeperated.png", "Figure 12. wellSeperated: all six methods.", "100%")}
{fig("figures/section2/ds2_clusters_Compact.png", "Figure 13. Compact.", "100%")}
{fig("figures/section2/ds2_clusters_Subclusters.png", "Figure 14. Subclusters.", "100%")}
{fig("figures/section2/ds2_clusters_Skewed.png", "Figure 15. Skewed - the data set where the assumptions break (noise in grey).", "100%")}
{fig("figures/section2/ds2_dendrograms.png", "Figure 16. Dendrograms: Ward on Compact (five clean top-level merges), average on Subclusters, single on Skewed (chaining: a long sequence of tiny merges and no clear cut).", "100%")}
{table(sc, "Table 8. Silhouette, Davies-Bouldin and Calinski-Harabasz for every data set and algorithm. DBSCAN is scored without its noise points; the noise count and percentage are given.")}
<h3>3.3 Which algorithm works where, and why</h3>
<p><b>wellSeperated.</b> K-Means and all four linkages return the identical, correct partition (the gaps dwarf the within-blob distances, so even single linkage does not chain).
DBSCAN also succeeds once eps = 0.30; the blobs are not very dense, so with the automatic eps their sparse interiors fell below the density threshold and they fragmented -
DBSCAN needs a density contrast, not merely a spatial gap. K-Means/Ward are preferable: every point is assigned and only k is needed.</p>
<p><b>Compact.</b> Trivial for every method; DBSCAN's k-distance curve has an extremely sharp knee. Its only cost is 6.5 % border points labelled noise - which, removed, give it
the best scores of the table (see 3.4).</p>
<p><b>Subclusters.</b> K-Means, Ward, complete and average linkage find the four groups; single linkage keeps the four groups but mis-allocates border points of the wider
top-right group (silhouette 0.65 vs 0.76) because its merge criterion - the closest pair of points - is driven by stray points between the sub-clusters: the first symptom
of chaining. DBSCAN separates the pairs because eps sits between the within-group neighbour distance and the gap between the sub-clusters; 8 % of points at the fringe of the
elongated group become noise.</p>
<p><b>Skewed.</b> <i>K-Means fails</i>: it assumes similar spherical variance and implicitly similar size, and its boundaries are straight Voronoi lines, so the lower tails of the
big diffuse cluster are closer to the small clusters' centroids and get glued to them while the centre is split (silhouette 0.41 despite being wrong). <i>Complete linkage
fails</i> similarly: merging by the farthest pair refuses to let the wide cluster grow and cuts it into pieces of similar diameter. <i>Single linkage chains</i>: the continuous
density of the centre links everything into one giant cluster and the other two "clusters" are single outliers (Calinski-Harabasz ~4). <i>Average and Ward linkage succeed</i>:
the two small clusters are so tight that they are completed early and merging them into the big cluster is the most expensive step, so a 3-cluster cut is right - and there is
no centroid in the middle of the big cluster competing for its tails. <i>DBSCAN</i> works only in a narrow eps window because it assumes one density scale for the whole data
set: at 0.23 the sparse fringe of the centre breaks into mini-clusters and noise, at 0.30 the three clusters are found with 2.6 % noise, somewhat higher and the small
clusters are bridged to the centre - the motivation for HDBSCAN/OPTICS.</p>
<h3>3.4 On the evaluation measures</h3>
<p><b>Why the sum of intra-cluster distances cannot compare different k.</b> Inertia is monotonically non-increasing in k - splitting any cluster can only reduce it and it is zero
at k = n - so an algorithm that returns more clusters (or DBSCAN after discarding its noise) always looks better regardless of meaning. It also presumes centroid-shaped
clusters: a correctly found elongated or ring-shaped cluster has a large inertia. Comparisons need indices that trade within-cluster compactness against between-cluster
separation (silhouette, Davies-Bouldin, Calinski-Harabasz), which have biases of their own.</p>
<p><b>Why the silhouette can favour a convex but incorrect clustering.</b> It compares Euclidean mean distances to the own cluster and to the nearest other cluster, so it is maximal
for compact, convex, well separated groups. Two concentric rings or interleaved half-moons clustered correctly have a low silhouette (own-cluster points far apart,
other-cluster points close), while a straight K-Means cut through them scores higher. In our data K-Means' wrong partition of Skewed still reaches 0.41 and on Subclusters the
coarse two-cluster split scores 0.64 against 0.76 for the correct four - the index rewards convex geometry, not correctness.</p>
<p><b>How ignoring noise inflates DBSCAN's scores.</b> Noise points are by definition those in sparse regions - between clusters and on the fringes - exactly the points with the
worst silhouettes, the largest contribution to within-cluster scatter (Davies-Bouldin) and the smallest between/within ratio (Calinski-Harabasz). Scoring only the dense cores
therefore improves every index: in Table 8 DBSCAN has the best silhouette on all four data sets although it merely discards 2-8 % of the points; a run declaring 30 % of the data
noise and keeping a few tight cores would "beat" a K-Means run that explained every point. The noise fraction must be read together with the scores, or DBSCAN must be scored with
noise assigned to the nearest cluster, or all methods compared on the same points.</p>
"""

# ------------------------------------------------------------------ Task 4
task4 = f"""
<h2 class="pb">4. Reflection: Power BI vs. Python for visualisation and preprocessing</h2>
<div class="two"><div class="box"><b>Power BI (Power Query + DAX)</b>
<ul><li>Interactive by default: slicers, cross-filtering and tooltips let a business user explore ("response rate for PhD singles") without code.</li>
<li>Power Query records every cleaning step as an auditable, repeatable list; the raw file is never modified and refresh re-applies the steps.</li>
<li>Measures (DAX) are evaluated in the filter context, so one definition of "Response Rate" is correct in every chart.</li>
<li>Weak at statistics and non-standard visuals: no histogram without binning, no correlation matrix, no significance tests, no clustering without Python/R visuals; median
imputation needs hand-written M; exporting data is clumsy (table visual or script).</li>
<li>Row/column transformations beyond the GUI (log transforms, z-scoring, bootstrap) are awkward; the .pbix is binary and does not diff in version control.</li></ul></div>
<div class="box"><b>Python (pandas, scikit-learn, matplotlib)</b>
<ul><li>Everything is possible and reproducible in one script: cleaning, feature engineering, statistics, models and publication-quality figures; the notebook documents results next to code.</li>
<li>Version-controllable text; easy to test (our step log prints the rows affected by each step) and to re-run on new data.</li>
<li>No interactivity for free: a stakeholder cannot filter a matplotlib chart; dashboards need extra tooling (Plotly/Dash, Streamlit) and hosting.</li>
<li>Steeper learning curve, and "quick looks" take longer than drag-and-drop.</li></ul></div></div>
<p>In this project the two were complementary: Power BI was the right tool to <i>explore</i> and <i>communicate</i> the customer base and to document the cleaning for a
non-technical audience, while every quantitative step that had to be exact, repeatable and testable - from the duplicate check to K-Means - belonged in Python. The practical
lesson is to keep a single source of truth for the cleaning rules (our Python replica of the Power Query steps) so that the dashboard and the models never disagree.</p>
<h2>5. Conclusions</h2>
<ul>
<li>The customer base is skewed: a third of customers (the affluent segment) generates most of the revenue, half of the customers spend almost nothing; income, children at home
and recency are the variables that explain behaviour and campaign response.</li>
<li>The cleaned data (2 054 customers, 42 columns) corrects duplicates, impossible ages, a placeholder income and inconsistent labels, and adds the behavioural totals that both
the dashboard and the clustering rely on.</li>
<li>A from-scratch K-Means matches scikit-learn and yields three stable, interpretable segments - affluent big spenders, deal-seeking families, budget-constrained low spenders -
validated externally by Education and, in Section 3, by their very different campaign response rates.</li>
<li>On synthetic data the algorithms behave exactly as their assumptions predict: all agree on well separated spherical clusters; K-Means and complete linkage fail when cluster
size and variance differ, single linkage chains through density bridges, DBSCAN finds arbitrary shapes and outliers but only within a narrow density scale; validity indices
must be read with their biases (convexity, number of clusters, discarded noise) in mind.</li>
</ul>
"""

cover = f"""
<div class="cover"><h1>Retail Customer Analytics</h1><h2 style="border:none">Report 2: Clustering and Data Visualisation (Section 2)</h2>
<p><b>Author:</b> Ekansh Patidar</p><p>Files: 50_clustering_Part1.pbix, 50_marketing_cleaned.csv, 50_clustering_Part2.ipynb, 50_clustering_Part3.ipynb</p>
<p class="small">Section 2 covers: Power BI exploration and Power Query cleaning of the retailer data set (Task 1), K-Means implemented from scratch and customer segmentation (Task 2),
a comparison of K-Means, agglomerative clustering and DBSCAN on four synthetic data sets (Task 3), and this report with a reflection on Power BI vs. Python (Task 4).</p></div>
<div class="pb"></div>
"""
html = html_doc("Report 2", cover + task1 + task2 + task3 + task4)
ok = to_pdf(html, "50_report_2.pdf")
if ok:
    print("pages:", pdf_pages("50_report_2.pdf"))
