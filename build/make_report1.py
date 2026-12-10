"""Builds 50_report_1.pdf (Section 1: classification) from build/section1_results.json, build/rf_summary.json and figures."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_common import fig, table, html_doc, to_pdf, pdf_pages, ROOT

os.chdir(ROOT)
R = json.load(open("build/section1_results.json"))
RF = json.load(open("build/rf_summary.json"))
grid = pd.read_csv("build/svm_grid_results.csv")
cc = R["class_counts"]; n = sum(cc.values())
cv = R["cv_summary"]; bp = R["best_params"]
best_name = max(cv, key=lambda k: cv[k]["acc"])
best_f1_name = max(cv, key=lambda k: cv[k]["macro_f1"])
sig = R["significance"]; ovx = R["ovo_vs_ova"]


def pc(x, d=1):
    return f"{100 * x:.{d}f} %"


# ---------- tables
g = grid.copy(); g["gamma"] = g["gamma"].astype(str)
g = g.rename(columns={"acc_mean": "CV accuracy", "acc_std": "sd", "f1_mean": "CV macro-F1", "f1_std": "sd "})
g_ovo = g[g.method == "OvO"].drop(columns="method").sort_values("CV macro-F1", ascending=False).reset_index(drop=True)
g_ova = g[g.method == "OvA"].drop(columns="method").sort_values("CV macro-F1", ascending=False).reset_index(drop=True)
curves = pd.DataFrame(RF["curves"])
cur_tab = curves.pivot_table(index="n_trees", columns="max_depth", values=["oob_acc", "cv_acc"]).round(4)
cur_tab.columns = [f"{a.replace('_acc', '').upper()} acc, depth={b}" for a, b in cur_tab.columns]
cur_tab = cur_tab.reset_index(); cur_tab["n_trees"] = cur_tab["n_trees"].astype(int)
imp = pd.DataFrame({"attribute": list(RF["importance"].keys()), "mean accuracy drop": list(RF["importance"].values())})
imb = pd.DataFrame(R["imbalance_experiment"]).round(3)
summary = pd.DataFrame({m: {"CV accuracy": cv[m]["acc"], "CV macro-F1": cv[m]["macro_f1"], "training accuracy": cv[m]["train_acc"]} for m in cv}).T.reset_index().rename(columns={"index": "model"})
per_class = {}
for m, t in R["per_class"].items():
    d = pd.DataFrame(t); d.index.name = "class"; per_class[m] = d.reset_index()
base = pd.DataFrame(R["baselines"]).rename(columns={"acc": "CV accuracy", "macro_f1": "CV macro-F1"})
vc = R["validation_curves"]

body = f"""
<div class="cover"><h1>Retail Customer Analytics</h1><h2 style="border:none">Report 1: Multiclass Classification of Customer Segments (Section 1)</h2>
<p><b>Author:</b> Ekansh Patidar</p><p>Files: 50_classifier_ovo.py, 50_classifier_ova.py, 50_random_forest.ipynb, 50_classification_analysis.ipynb (Task 1c + Task 3), ovo.csv, ova.csv, rf.csv</p>
<p class="small">An automobile company wants to assign each of 789 potential customers to one of four sales segments (A-D) learnt from {n} existing customers. We built
one-vs-one and one-vs-all SVM classifiers from binary SVMs, a random forest from scratch, selected hyper-parameters by stratified 5-fold cross-validation, and compared
the three models on identical folds with confusion matrices, bootstrap confidence intervals, McNemar's test and baseline significance tests.</p></div>
<div class="pb"></div>

<h2>1. Data and preprocessing</h2>
<p>Training data: {n} customers, 10 attributes plus the target <code>Segmentation</code> (A {cc['A']}, B {cc['B']}, C {cc['C']}, D {cc['D']}; majority rate {pc(cc['A']/n)}).
Test data: 789 customers in the same format without the target. Missing values occur in Ever_Married (31), Graduated (16), Profession (26), Work_Experience (174),
Family_Size (78) and Var_1 (22); the test file has the same pattern.</p>
<table><caption>Table 1. Attribute roles and treatment (all fitted on the training data only and applied unchanged to validation folds and to the test file).</caption>
<tr><th>role</th><th>attributes</th><th>treatment</th></tr>
<tr><td>numerical</td><td>Age, Work_Experience, Family_Size</td><td>median imputation, z-scaling</td></tr>
<tr><td>ordinal</td><td>Spending_Score (Low &lt; Average &lt; High)</td><td>mode imputation, integer codes 0/1/2 that preserve the order, z-scaling</td></tr>
<tr><td>nominal</td><td>Gender, Ever_Married, Graduated, Profession, Var_1</td><td>mode imputation, one-hot encoding (unseen category -&gt; all zeros)</td></tr>
<tr><td>dropped</td><td>ID</td><td>identifier</td></tr></table>
<p>The result is a 26-dimensional feature vector. Scaling matters for the SVMs (the RBF kernel is distance based); the ordinal encoding keeps the Low-Average-High order
that one-hot encoding would discard. Class imbalance is handled by class weights inside every binary SVM (see Section 4.1) and by selecting models on macro-F1 instead of accuracy.</p>

<h2>2. Task 1 - One-vs-one and one-vs-all SVM classifiers</h2>
<h3>2.1 Construction</h3>
<p><b>One-vs-one</b> (<code>50_classifier_ovo.py</code>): six binary <code>SVC</code>s, one per pair of classes, each trained only on the rows of its two classes with a 0/1 target. Prediction is
by majority vote. <b>Tie-breaking</b>: among the classes with the maximal vote count we pick the one with the largest sum of signed decision-function margins over its
pairwise classifiers (a continuous quantity, so it is independent of the order of the labels); in the measure-zero event of an exact margin tie the class with the larger
training prior is chosen. <b>One-vs-all</b> (<code>50_classifier_ova.py</code>): four binary SVCs "class c vs. rest"; the prediction is the class with the highest decision score.
Both scripts learn the preprocessing from <code>Customer_train.csv</code>, read the test file given on the command line and write <code>ovo.csv</code> / <code>ova.csv</code> with a single
column <code>predicted</code>, one row per test row in input order. Neither uses <code>OneVsOneClassifier</code>, <code>OneVsRestClassifier</code> or the multiclass mode of <code>SVC</code>.</p>
<h3>2.2 Hyper-parameter selection (Task 1c)</h3>
<p>Stratified 5-fold cross-validation (shuffled, seed 42 - the same folds are reused for every model in this report) over the grid kernel in {{linear, rbf, poly}},
C in {{0.1, 1, 10}}, gamma in {{scale, 0.01, 0.1, 1}} (rbf), class_weight in {{none, balanced}}: 36 configurations per decomposition. The preprocessing pipeline is re-fitted
inside each fold. Tables 2-3 report the cross-validated mean and standard deviation of accuracy and macro-F1 for every configuration; Figure 1 shows the rbf landscape.</p>
<p><b>Selection criterion: macro-F1</b>, because the classes are imbalanced and the sales team needs every segment. Configurations without class weights reach a higher accuracy
(up to {pc(g_ovo['CV accuracy'].max())}) only by almost never predicting B and C - their macro-F1 collapses to ~0.21, which is operationally useless. The selected configurations are
<b>OvO: {bp['ovo']}</b> and <b>OvA: {bp['ova']}</b>. The landscape is flat: neighbouring configurations differ by less than the fold-to-fold standard deviation, so the data, not the
hyper-parameters, limits the performance.</p>
{fig("figures/section1/svm_grid_heatmap.png", "Figure 1. CV macro-F1 of the rbf configurations (rows: class weight and C; columns: gamma).", "100%")}
{table(g_ovo, "Table 2. One-vs-one grid: cross-validated mean and sd of accuracy and macro-F1 (sorted by macro-F1).", fmt="{:.4f}")}
{table(g_ova, "Table 3. One-vs-all grid.", fmt="{:.4f}")}

<h2 class="pb">3. Task 2 - Random forest from scratch</h2>
<h3>3.1 Implementation</h3>
<p><code>rf_from_scratch.py</code> (reproduced in <code>50_random_forest.ipynb</code>) contains a CART tree (Gini impurity, vectorised threshold search, <code>max_depth</code>, <code>min_samples_leaf</code>)
with <b>random feature sub-sampling at every split</b> (<code>max_features</code> = sqrt(26) = 5 candidates per node), and a forest that draws a <b>bootstrap sample of rows</b> for each tree,
stores the out-of-bag mask, aggregates the trees by <b>majority vote</b> (ties broken by the mean leaf probabilities) and computes the <b>OOB accuracy</b> - every training row is
predicted only by the trees that did not see it (about 37 % of them), which gives a nearly unbiased estimate of generalisation error for free. A single tree grown with all
features reproduces scikit-learn's tree (same depth 24, ~1 080 leaves), which validates the split search. No ensemble class of scikit-learn is used.</p>
<h3>3.2 OOB and cross-validated accuracy against the number of trees</h3>
{fig("figures/section1/rf_accuracy_vs_n.png", "Figure 2. OOB, 5-fold CV and in-bag training accuracy against n for unrestricted, depth-10 and depth-5 trees (log x-axis).", "100%")}
{fig("figures/section1/rf_macrof1_vs_n.png", "Figure 3. Macro-F1 against n: the shallow forest buys its accuracy by ignoring the minority classes.", "60%")}
{table(cur_tab, "Table 4. OOB and CV accuracy by number of trees and depth.", fmt="{:.4f}")}
<p><b>Shape of the curves.</b> Accuracy rises steeply from n = 1 (a single deep tree is a high-variance predictor, OOB ~29 %) to n ~ 25-50 and then flattens: averaging n
de-correlated trees shrinks the variance of the ensemble roughly like 1/n plus an irreducible correlated part, so most of the gain comes from the first few dozen trees and extra
trees can neither help much nor hurt - the training accuracy stays flat while OOB/CV stay flat, i.e. more trees add averaging, not capacity. OOB is noisy and pessimistic for tiny n
(a row is OOB for only ~37 % of the trees) and converges to the CV value from n ~ 25. The depth-limited forests reach a slightly higher accuracy plateau than the unrestricted one:
with such weak signal fully grown trees mostly memorise noise (in-bag training accuracy ~86 % vs OOB ~33 %), and bagging cannot remove the variance that is shared by correlated
trees. But Figure 3 shows the price: the depth-5 forest has the lowest macro-F1 because shallow trees can only afford splits on the dominant patterns and mostly predict A and D.
Consistently with the SVMs, the final forest (200 trees, max_depth = {RF['best_depth']}) is selected by CV macro-F1.</p>
<h3>3.3 Predictions and metrics</h3>
<p>The predictions for the 789 test customers are printed in the notebook and saved as <code>rf.csv</code> (column <code>predicted</code>). Out-of-bag metrics of the final forest:
accuracy {pc(RF['oob_acc'])}, macro-F1 {RF['oob_macro_f1']:.3f}; 5-fold cross-validated: accuracy {pc(RF['cv_acc'])}, macro-F1 {RF['cv_macro_f1']:.3f}. Per-class precision, recall and F1 are in Table 9 (Section 4.3).</p>
<h3>3.4 Permutation feature importance</h3>
{fig("figures/section1/rf_permutation_importance.png", "Figure 4. Drop in out-of-fold accuracy (5 folds x 10 permutations, error bars = standard error) when one original attribute is permuted before encoding.", "75%")}
{table(imp, "Table 5. Permutation importance (held-out accuracy drop).", fmt="{:.4f}")}
<p>Permuting on held-out rather than training data matters: on the training rows a deep forest "needs" even noise features it has memorised; we permute each raw attribute in
the held-out fold of every CV split (10 permutations x 5 folds), so every row is held out once. <b>Age</b> is the only attribute with a drop clearly above its standard error
(~3 points); <b>Ever_Married</b> and <b>Work_Experience</b> contribute ~1 point each; Graduated, Gender, Profession and Var_1 are within noise of zero, and Spending_Score and
Family_Size are slightly negative (their splits fit noise). All effects are small because the model itself is only a few points above the majority rate. The ranking makes
business sense for a car maker: age, marital status and work experience describe life stage and purchasing power (segment D is markedly younger - median age 33 vs 40-47 -
and over-represented among Healthcare and Marketing staff), i.e. first-car buyers vs. family-car buyers. Spending score <i>should</i> matter (Low spenders concentrate in A
and D) but its information is largely redundant with age and marital status, so permuting it alone changes little - permutation importance under-states correlated
attributes. The absence of a gender effect is welcome from a fairness standpoint. Given the low accuracy these are tendencies that tilt the odds, not rules.</p>

<h2 class="pb">4. Task 3 - Report and analysis (all models on the same 5 folds)</h2>
{table(summary, "Table 6. Cross-validated performance of the three final models on identical folds.", fmt="{:.4f}")}
<h3>4.1 Class imbalance and the one-vs-all decomposition</h3>
<p><b>Effect on multiclass classification.</b> A learner minimising total error can score well by favouring the frequent classes: an error on a rare class costs as much as one on a
common class but there are fewer of them, so the decision boundaries drift towards the minority classes and their recall collapses. Accuracy hides this; here it would hide that B
and C are hardly ever predicted - fatal when every segment has its own outreach strategy.</p>
<p><b>Interaction with one-vs-all.</b> OvA manufactures imbalance even from balanced data: "class c vs. rest" has a positive:negative ratio of about 1:(K-1) - 1:4.7 for segment C. Each
binary SVM is pushed towards the negative side, so most rows receive a negative score from <i>every</i> classifier and the arg-max is decided among negative scores; moreover the four
SVMs are trained on differently imbalanced problems, so their decision values are not on a common scale. OvO trains each SVM on two classes only (ratios at most 1.8:1 here), so it
is far less affected.</p>
<p><b>Mitigation, especially for small data sets.</b> (1) Cost-sensitive learning / class weights (w_c proportional to 1/n_c): changes the loss, not the data, discards nothing and invents
nothing - the first choice with few rows. (2) Resampling inside the folds: random over-sampling or SMOTE of the minority, or under-sampling of the majority (which wastes scarce rows);
resampling before the split leaks and inflates CV estimates. (3) Stratified cross-validation so that every fold keeps the class proportions. (4) Per-class score calibration or
threshold shifting for OvA, or simply preferring OvO. (5) Selecting models with macro-F1 / balanced accuracy, so the degenerate majority predictor is never chosen.</p>
<p><b>Experiment</b> (Table 7, Figure 5): class weights off vs. on for both decompositions, the fraction of rows for which all four OvA scores are negative, and random over-sampling of
the minority classes inside the folds. Without weights both decompositions have a higher accuracy but lower macro-F1: recall of B and C falls to ~0.20 while recall of A and D rises to 0.4-0.5 (OvA predicts D for half of its rows); with balanced
weights the recalls even out at the cost of ~1 accuracy point. For OvA the share of rows for which all four scores are negative is 92 % without weights and 0.5 % with them, confirming the mechanism.
Over-sampling balances the recalls similarly but duplicates rows and gives no better macro-F1, so class weights are the better tool for a small data set.</p>
{table(imb, "Table 7. Imbalance experiment: CV accuracy, macro-F1, per-class recall; for OvA also the share of rows where every binary SVM outputs a negative score.")}
{fig("figures/section1/imbalance_recall.png", "Figure 5. Per-class recall under the different imbalance strategies.", "85%")}
<h3>4.2 Hyper-parameters and over-/under-fitting</h3>
<p><b>SVM.</b> C is the inverse regularisation strength: large C penalises every margin violation, the margin narrows around the training points (over-fitting: training score up,
CV score down); small C tolerates violations and yields a smooth boundary (under-fitting if too small). gamma is the inverse width of the RBF kernel: large gamma lets each
support vector influence only its neighbourhood, so the surface wraps around individual points (training accuracy -&gt; 100 %, CV -&gt; majority rate); small gamma flattens the kernel
until the model is nearly linear. The kernel sets the capacity: linear &lt; polynomial &lt; RBF. <b>Random forest.</b> The number of trees does not control capacity - more trees only reduce
variance and cannot over-fit; max_depth is the per-tree capacity (unrestricted trees memorise, shallow ones under-fit); min_samples_leaf smooths the leaves (less variance, more bias);
max_features sets the de-correlation - all features make the trees alike (the ensemble behaves like one over-fitted tree), very few make each tree weak.</p>
{fig("figures/section1/validation_curves.png", "Figure 6. Validation curves (training vs 5-fold CV accuracy): gamma of the OvO RBF-SVM, max_depth, min_samples_leaf and max_features of the forest.", "100%")}
<p>For gamma the training accuracy climbs monotonically from ~33 % to ~97 % while CV accuracy stays flat at 30-32 %: the train-CV gap widens by 60 points with no gain in
generalisation - the over-fitting signature (every training row becomes its own support vector). With so little signal there is no CV peak to exploit, which is why the grid is flat; tiny
gamma under-fits with both curves low and close. For the forest, deeper trees push the training accuracy from 36 % to 86 % while CV accuracy slightly decreases beyond depth 3-5;
min_samples_leaf &gt;= 5 and a small max_features (1-2 of 26) shrink the train-CV gap and even improve CV accuracy - this noisy data rewards regularisation.</p>
<h3>4.3 Confusion matrices and per-class metrics</h3>
{fig("figures/section1/confusion_matrices.png", "Figure 7. Cross-validated confusion matrices (rows: true segment, columns: predicted).", "100%")}
{table(per_class["OvO SVM"], "Table 8. One-vs-one SVM: per-class precision, recall, F1, support; macro and weighted averages.")}
{table(per_class["OvA SVM"], "Table 9a. One-vs-all SVM.")}
{table(per_class["Random forest"], "Table 9b. Random forest.")}
<p><b>Most confused segments.</b> OvO: {', '.join(f'{k} ({v})' for k, v in list(R['confused_pairs']['OvO SVM'].items())[:3])}; OvA: {', '.join(f'{k} ({v})' for k, v in list(R['confused_pairs']['OvA SVM'].items())[:3])};
random forest: {', '.join(f'{k} ({v})' for k, v in list(R['confused_pairs']['Random forest'].items())[:3])} (numbers are symmetric off-diagonal counts). The off-diagonal mass is spread almost uniformly;
the pairs involving the two largest classes A and D, and B with C (both older, married, average/high spenders), are confused most. D - young, single, non-graduate, low spending - is the
only segment with a distinctive profile and has the best recall in every model, while C, the smallest class, has the lowest F1.</p>
<h3>4.4 One-vs-one vs. one-vs-all</h3>
<p>Both models predict every training row once in the same cross-validation, so the predictions are paired. Accuracy OvO {pc(ovx['acc_ovo'], 2)} vs OvA {pc(ovx['acc_ova'], 2)}: difference
{100*ovx['diff']:+.2f} points, <b>95 % paired bootstrap CI [{100*ovx['ci'][0]:+.2f}, {100*ovx['ci'][1]:+.2f}] points</b> (10 000 resamples of the {n} rows). <b>McNemar's test</b> on the 2x2 table (both right {ovx['both_right']},
OvO only {ovx['b']}, OvA only {ovx['c']}, both wrong {ovx['both_wrong']}): exact binomial p = {ovx['p_exact']:.3f}, continuity-corrected chi-square = {ovx['chi2']:.2f}, p = {ovx['p_chi2']:.3f}. The two decompositions agree on {pc(ovx['agreement'])} of the
rows and are <b>not significantly different</b>. We would nevertheless choose <b>one-vs-one</b>: each of its six SVMs faces a nearly balanced binary problem instead of the artificial 1:4
imbalance OvA creates, each is trained on fewer rows (so the whole scheme is no slower for K = 4), and its macro-F1 is marginally higher ({ovx['macro_f1_ovo']:.3f} vs {ovx['macro_f1_ova']:.3f}). OvA's advantages -
only K models and one comparable score per class - do not matter at K = 4.</p>
{fig("figures/section1/bootstrap_ovo_ova.png", "Figure 8. Bootstrap distribution of the accuracy difference (OvO - OvA).", "55%")}
<h3>4.5 Baselines and significance</h3>
{table(base, "Table 10. Baselines and models on the same folds.", fmt="{:.4f}")}
<p>The best model by accuracy, <b>{sig['best_model']}</b>, is right on {sig['k_correct']} of {sig['n']} rows ({pc(sig['k_correct']/sig['n'], 2)}) against the majority rate {pc(sig['p0'], 2)}. One-sided binomial test
H1: p &gt; {sig['p0']:.4f}: p = {sig['binomial_p']:.2g} ({'; '.join(f'{k}: p = {v:.2g}' for k, v in sig['binomial_p_all'].items())}). A label-permutation test (100 shuffles of the labels, OvO SVM) gives a null distribution with
mean {pc(sig['perm_mean'], 2)} and maximum {pc(sig['perm_max'], 2)}; the observed {pc(sig['ovo_acc'], 2)} has p = {sig['perm_p']:.3f}. The permutation null lies <i>below</i> the majority rate because a
class-weighted classifier spreads its predictions over all four classes; so the class-weighted SVMs are clearly better than structure-less labels (permutation test) but not significantly
more accurate than the majority rule (binomial test), while the forest is marginally better than both. There is real but weak signal (mostly the recognisable young segment D).</p>
{fig("figures/section1/permutation_test.png", "Figure 9. Label-permutation null distribution vs the observed OvO accuracy.", "55%")}
<p><b>Practically meaningful?</b> Hardly. The best model beats "always A" by about {100*(max(cv.values(), key=lambda v: v['acc'])['acc'] - sig['p0']):.1f} accuracy points - roughly {int(round(789*(max(cv.values(), key=lambda v: v['acc'])['acc'] - sig['p0'])))} additional correct
predictions among the 789 prospects - and a macro-F1 around 0.3 means each segment is identified only slightly better than chance.</p>
<div class="ans"><p><b>Advice to the sales team (&lt;= 150 words).</b> Treat the predicted segments as a weak prior, not as a decision. Our best classifier is right for about one prospect in
three, barely above the one-in-three you get by calling everyone segment A, and it confuses A, B and C almost at random. The one reliable signal is segment D - young, single,
low-spending prospects - which the models recover better than the rest; use that to route D-type prospects to the entry-level offer. For everyone else, do not pre-assign a
segment-specific pitch: run the first contact as a short qualification call (age, profession, spending intent) and assign the segment from that conversation. Do not invest in
segment-specific material for the 789 prospects on the strength of these predictions, and if the new market matters, collect labelled outcomes from the first few hundred
contacts and retrain - the current training labels carry too little signal to predict this market.</p></div>
"""
html = html_doc("Report 1", body)
if to_pdf(html, "50_report_1.pdf"):
    print("pages:", pdf_pages("50_report_1.pdf"))
