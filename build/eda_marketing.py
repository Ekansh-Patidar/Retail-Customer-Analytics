"""Python replicas of the Power BI visuals (used in report 2 when Power BI screenshots are missing)
and the quantified insights for Section 2 Task 1.  Writes figures/section2/eda_*.png and build/eda_insights.json"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
df = pd.read_csv("50_marketing_cleaned.csv")
raw = pd.read_csv("datasets/Dataset1/marketing_campaign.csv", sep="\t")
OUT = "figures/section2/"
ins = {}

# --- bar charts: categorical distributions ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["Education", "Marital_Status", "Income_Band"]):
    order = ["Basic", "2nd Cycle", "Graduation", "Master", "PhD"] if col == "Education" else (["<30k", "30-50k", "50-70k", "70-90k", "90k+"] if col == "Income_Band" else df[col].value_counts().index)
    vc = df[col].value_counts().reindex(order)
    ax.bar(vc.index, vc.values, color="#4C72B0"); ax.set_title(f"Customers by {col}"); ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v}\n({v/len(df):.0%})", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(OUT + "eda_bars.png"); plt.close()

# raw vs clean marital status (anomaly)
fig, ax = plt.subplots(figsize=(7, 3.5))
vc = raw.Marital_Status.value_counts()
ax.bar(vc.index, vc.values, color=["#4C72B0" if v > 10 else "#C44E52" for v in vc.values]); ax.set_yscale("log"); ax.set_title("Raw Marital_Status (log scale) - Alone/Absurd/YOLO are inconsistent labels")
for i, v in enumerate(vc.values):
    ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(OUT + "eda_marital_raw.png"); plt.close()

# --- histograms ----------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, col, bins in zip(axes.ravel(), ["Age", "Income", "Total_Spending", "Recency", "Customer_Tenure_Months", "NumWebVisitsMonth"], [25, 30, 30, 20, 24, 20]):
    ax.hist(df[col], bins=bins, color="#4C72B0", edgecolor="white"); ax.set_title(f"Distribution of {col}")
    ax.axvline(df[col].median(), color="red", ls="--", lw=1, label=f"median {df[col].median():,.0f}"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT + "eda_histograms.png"); plt.close()

# raw income / year of birth outliers
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].boxplot(raw.Income.dropna(), vert=False); axes[0].set_title("Raw Income: one value of 666,666 (next largest 162,397)")
axes[1].hist(raw.Year_Birth, bins=50, color="#4C72B0"); axes[1].set_title("Raw Year_Birth: 1893, 1899, 1900 are implausible"); axes[1].set_yscale("log")
plt.tight_layout(); plt.savefig(OUT + "eda_outliers_raw.png"); plt.close()

# --- scatter plots -------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
sc = axes[0].scatter(df.Income, df.Total_Spending, c=df.Has_Children, cmap="coolwarm", s=8, alpha=.7)
axes[0].set_xlabel("Income"); axes[0].set_ylabel("Total spending (2 yrs)"); axes[0].set_title("Income vs total spending (colour: has children)")
axes[0].legend(*sc.legend_elements(), title="Has_Children", fontsize=8)
axes[1].scatter(df.NumWebVisitsMonth, df.Total_Spending, s=8, alpha=.5, color="#4C72B0"); axes[1].set_xlabel("Web visits per month"); axes[1].set_ylabel("Total spending"); axes[1].set_title("Web visits vs spending")
g = df.groupby("Total_Children").agg(spend=("Total_Spending", "mean"), n=("ID", "size"), deals=("NumDealsPurchases", "mean"))
axes[2].bar(g.index, g.spend, color="#4C72B0"); axes[2].set_xlabel("Number of children at home"); axes[2].set_ylabel("Mean total spending"); axes[2].set_title("Spending by number of children")
ax2 = axes[2].twinx(); ax2.plot(g.index, g.deals, "o-", color="#C44E52"); ax2.set_ylabel("mean deal purchases", color="#C44E52")
plt.tight_layout(); plt.savefig(OUT + "eda_scatter.png"); plt.close()

# --- correlation heatmap -------------------------------------------------------------------------
num = ["Income", "Age", "Recency", "Total_Spending", "Total_Purchases", "NumWebVisitsMonth", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
       "Total_Children", "Kidhome", "Teenhome", "Customer_Tenure_Days", "Total_Accepted_Cmp", "Response"]
corr = df[num].corr()
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7}); ax.set_title("Correlation matrix (cleaned data)")
plt.tight_layout(); plt.savefig(OUT + "corr_heatmap.png"); plt.close()

# --- response rate by category (DAX measure replica) --------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["Education", "Marital_Status", "Total_Children"]):
    rr = df.groupby(col).Response.agg(["mean", "size"])
    if col == "Education":
        rr = rr.reindex(["Basic", "2nd Cycle", "Graduation", "Master", "PhD"])
    ax.bar(rr.index.astype(str), rr["mean"] * 100, color="#55A868"); ax.set_ylabel("response rate %"); ax.set_title(f"Pilot response rate by {col}")
    ax.axhline(df.Response.mean() * 100, color="red", ls="--", lw=1, label=f"overall {df.Response.mean():.1%}"); ax.legend(fontsize=8)
    for i, (m, n) in enumerate(zip(rr["mean"], rr["size"])):
        ax.text(i, m * 100, f"{m:.1%}\nn={n}", ha="center", va="bottom", fontsize=7)
plt.tight_layout(); plt.savefig(OUT + "eda_response_by_cat.png"); plt.close()

# --- quantified insights -------------------------------------------------------------------------
ins["n"] = len(df)
ins["corr_income_spend"] = float(corr.loc["Income", "Total_Spending"])
ins["corr_webvisits_spend"] = float(corr.loc["NumWebVisitsMonth", "Total_Spending"])
ins["corr_kids_spend"] = float(corr.loc["Kidhome", "Total_Spending"])
ins["corr_teen_deals"] = float(corr.loc["Teenhome", "NumDealsPurchases"])
top = df.Income >= df.Income.quantile(0.8)
ins["top20_income_spend_share"] = float(df.loc[top, "Total_Spending"].sum() / df.Total_Spending.sum())
ins["spend_by_children"] = {int(k): round(v, 1) for k, v in df.groupby("Total_Children").Total_Spending.mean().items()}
ins["share_by_children"] = {int(k): round(v, 3) for k, v in df.Total_Children.value_counts(normalize=True).sort_index().items()}
ins["deals_by_children"] = {int(k): round(v, 2) for k, v in df.groupby("Total_Children").NumDealsPurchases.mean().items()}
ins["wine_share"] = float(df.MntWines.sum() / df.Total_Spending.sum()); ins["meat_share"] = float(df.MntMeatProducts.sum() / df.Total_Spending.sum())
ins["store_share"] = float(df.NumStorePurchases.sum() / df.Total_Purchases.sum()); ins["web_share"] = float(df.NumWebPurchases.sum() / df.Total_Purchases.sum()); ins["catalog_share"] = float(df.NumCatalogPurchases.sum() / df.Total_Purchases.sum())
ins["response_rate"] = float(df.Response.mean())
ins["response_by_education"] = {k: round(v, 3) for k, v in df.groupby("Education").Response.mean().items()}
ins["response_by_marital"] = {k: round(v, 3) for k, v in df.groupby("Marital_Status").Response.mean().items()}
ins["response_by_children"] = {int(k): round(v, 3) for k, v in df.groupby("Total_Children").Response.mean().items()}
ins["response_by_living"] = {k: round(v, 3) for k, v in df.groupby("Living_With").Response.mean().items()}
ins["response_prev_cmp"] = {int(k): round(v, 3) for k, v in df.groupby(df.Total_Accepted_Cmp.clip(upper=2)).Response.mean().items()}
ins["education_share"] = {k: round(v, 3) for k, v in df.Education.value_counts(normalize=True).items()}
ins["graduate_plus_share"] = float(df.Education.isin(["Graduation", "Master", "PhD"]).mean())
ins["partner_share"] = float((df.Living_With == "Partner").mean())
ins["age_median"] = float(df.Age.median()); ins["age_iqr"] = [float(df.Age.quantile(.25)), float(df.Age.quantile(.75))]
ins["income_median"] = float(df.Income.median()); ins["spend_median"] = float(df.Total_Spending.median()); ins["spend_mean"] = float(df.Total_Spending.mean())
ins["high_web_visits_spend"] = float(df.loc[df.NumWebVisitsMonth >= 7, "Total_Spending"].mean()); ins["low_web_visits_spend"] = float(df.loc[df.NumWebVisitsMonth <= 3, "Total_Spending"].mean())
ins["recency_corr_response"] = float(corr.loc["Recency", "Response"])
ins["resp_recent"] = float(df.loc[df.Recency <= 30, "Response"].mean()); ins["resp_old"] = float(df.loc[df.Recency > 60, "Response"].mean())
ins["tenure_corr_response"] = float(corr.loc["Customer_Tenure_Days", "Response"])
ins["basic_edu_income"] = float(df.loc[df.Education == "Basic", "Income"].median()); ins["phd_income"] = float(df.loc[df.Education == "PhD", "Income"].median())
ins["basic_edu_spend"] = float(df.loc[df.Education == "Basic", "Total_Spending"].median()); ins["phd_spend"] = float(df.loc[df.Education == "PhD", "Total_Spending"].median())
json.dump(ins, open("build/eda_insights.json", "w"), indent=1)
print(json.dumps(ins, indent=1))
