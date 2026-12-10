# Retail Customer Analytics

Three connected analyses:

1. **Customer segment classification**: one-vs-one and one-vs-all classifiers built from binary SVMs, plus a random forest implemented from scratch, to predict the sales segment (A/B/C/D) of 789 prospects.
2. **Customer segmentation**: data cleaning and an interactive report in Power BI (Power Query + DAX), K-Means implemented from scratch, and a comparison of K-Means, agglomerative clustering and DBSCAN.
3. **Campaign case study**: why a pilot campaign lost money, who responds, and a response model with profit-based targeting, summarised in a memo to the CMO.

## Files

| File | Content | How it was produced |
|---|---|---|
| `50_classifier_ovo.py` | One-vs-one SVM (6 binary SVCs, majority vote, margin tie-break). `python 50_classifier_ovo.py Customer_test.csv` -> `ovo.csv` | hyper-parameters from the CV grid in `50_classification_analysis.ipynb` |
| `50_classifier_ova.py` | One-vs-all SVM (4 binary SVCs, arg-max decision score) -> `ova.csv` | same |
| `50_random_forest.ipynb` | Random forest from scratch (`rf_from_scratch.py`), OOB/CV curves, `rf.csv`, permutation importance | executed notebook |
| `50_classification_analysis.ipynb` | SVM grid search and the common evaluation of all three classifiers on shared folds | executed notebook |
| `50_report_1.pdf` | Classification report | `build/make_report1.py` from `build/section1_results.json` |
| `50_clustering_Part1.pbix` / `.pbip` | Power BI report: Power Query cleaning, DAX measures, 4 pages | `build/make_pbip.py`; guide in `PowerBI_Steps_Section2_Task1.md` |
| `50_marketing_cleaned.csv` | cleaned customer data (2054 x 42) | Power Query steps; Python replica `build/clean_marketing.py`, step log `build/cleaning_log.md` |
| `50_clustering_Part2.ipynb` | K-Means from scratch, choice of k, personas, chi-square validation | executed notebook; labels in `build/cluster_labels.csv`, `50_marketing_clustered.csv` |
| `50_clustering_Part3.ipynb` | K-Means / agglomerative / DBSCAN on four synthetic datasets, score tables | executed notebook |
| `50_report_2.pdf` | Clustering and data-visualisation report | `build/make_report2.py` |
| `50_case_study.ipynb` | Campaign case study analysis | executed notebook |
| `50_case_study_memo.pdf` | 2-page memo to the CMO | `build/make_memo.py` |

Supporting files: `preprocess_common.py`, `rf_from_scratch.py`, `ovo.csv`, `ova.csv`, `rf.csv`, result JSON/CSV files in `build/`, and all figures in `figures/`.

Data: `Customer_train.csv`, `Customer_test.csv`, `datasets/Dataset1/marketing_campaign.csv` (tab-separated) and `datasets/Dataset2/*.csv`.

## Reproducing everything
```
python build/svm_grid.py                                   # optional: quick grid preview
python build/nbbuild.py build/nb_rf_full.py 50_random_forest.ipynb
python build/nbbuild.py build/nb_cls.py 50_classification_analysis.ipynb
python build/clean_marketing.py && python build/eda_marketing.py
python build/nbbuild.py build/nb_part2.py 50_clustering_Part2.ipynb
python build/nbbuild.py build/nb_part3.py 50_clustering_Part3.ipynb
python build/nbbuild.py build/nb_case.py 50_case_study.ipynb
python build/make_report1.py; python build/make_report2.py; python build/make_memo.py
```
Environment: Python 3.14, numpy 2.5, pandas 2.3, scikit-learn 1.8, scipy 1.17, matplotlib 3.10, seaborn 0.13, nbconvert 7.17 (PDFs are printed from HTML with Microsoft Edge headless).
Seeds are fixed (42); the stratified 5-fold split `StratifiedKFold(5, shuffle=True, random_state=42)` is shared by every classification model.

The Power Query source path in the `.pbip` files and `build/powerquery_marketing_clean.m` is a placeholder (`C:\path\to\Retail-Customer-Analytics\...`): point it to your local copy of `datasets/Dataset1/marketing_campaign.csv` (Transform data > marketing_clean > Source) before refreshing.
