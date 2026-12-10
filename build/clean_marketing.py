"""Python replica of the Power Query cleaning steps for Dataset1 (marketing_campaign.csv).

Produces  50_marketing_cleaned.csv  and  build/cleaning_log.json / build/cleaning_log.md
Every step records how many rows / values it affects, so the Power BI (Power Query) version
can be checked against it step by step.
"""
import json
import numpy as np
import pandas as pd

RAW = "datasets/Dataset1/marketing_campaign.csv"
OUT = "50_marketing_cleaned.csv"
log = []


def step(name, detail, n):
    log.append(dict(step=len(log) + 1, name=name, detail=detail, affected=int(n)))
    print(f"[{len(log):02d}] {name}: {detail} -> {n}")


df = pd.read_csv(RAW, sep="\t")
step("Load", f"tab-delimited source, {df.shape[0]} rows x {df.shape[1]} columns", df.shape[0])

# 1. types
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")
step("Parse Dt_Customer", "text dd-mm-yyyy -> date (locale must be set to day-first in Power Query)", df["Dt_Customer"].notna().sum())

# 2. exact duplicates (all columns except ID)
dup_mask = df.drop(columns="ID").duplicated(keep="first")
step("Remove duplicate customers", "rows identical on all 28 non-ID columns (same birth year, income, enrolment date, "
     "recency and every spend/purchase count) - almost surely the same customer entered twice", dup_mask.sum())
df = df.loc[~dup_mask].copy()

# 3. implausible birth years
REF_DATE = df["Dt_Customer"].max()            # fixed reference date inside the data
old = df["Year_Birth"] < 1920                 # would be >94 years old at the reference date
step("Remove implausible Year_Birth", f"Year_Birth < 1920 (age > 94 at reference date {REF_DATE.date()}): "
     f"{sorted(df.loc[old, 'Year_Birth'].tolist())}", old.sum())
df = df.loc[~old].copy()

# 4. extreme income
hi = df["Income"] > 200_000
step("Remove extreme Income", f"Income > 200,000 (value(s) {df.loc[hi, 'Income'].tolist()}; next largest = "
     f"{df.loc[~hi, 'Income'].max():,.0f}); clearly a data-entry placeholder", hi.sum())
df = df.loc[~hi].copy()

# 5. missing income -> median (computed after the removals above)
inc_median = df["Income"].median()
miss = df["Income"].isna()
df["Income_Imputed"] = miss.astype(int)
df["Income"] = df["Income"].fillna(inc_median)
step("Impute missing Income", f"replace null with the median income {inc_median:,.1f}; flag column Income_Imputed added", miss.sum())

# 6. inconsistent categories
ms_map = {"Alone": "Single", "Absurd": "Single", "YOLO": "Single"}
n_ms = df["Marital_Status"].isin(ms_map).sum()
df["Marital_Status"] = df["Marital_Status"].replace(ms_map)
step("Standardise Marital_Status", "Alone/Absurd/YOLO -> Single (Alone is a synonym; Absurd and YOLO are joke entries "
     "from people who did not declare a partner)", n_ms)
n_ed = (df["Education"] == "2n Cycle").sum()
df["Education"] = df["Education"].replace({"2n Cycle": "2nd Cycle"})
step("Standardise Education label", "'2n Cycle' -> '2nd Cycle' (typo); ordinal level Basic < 2nd Cycle < Graduation < Master < PhD", n_ed)
edu_level = {"Basic": 0, "2nd Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
df["Education_Level"] = df["Education"].map(edu_level)

# 7. derived features (relative to the fixed reference date = last enrolment date in the data)
df["Age"] = REF_DATE.year - df["Year_Birth"]
df["Customer_Tenure_Days"] = (REF_DATE - df["Dt_Customer"]).dt.days
df["Customer_Tenure_Months"] = (df["Customer_Tenure_Days"] / 30.4375).round(1)
mnt = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
df["Total_Spending"] = df[mnt].sum(axis=1)
df["Total_Purchases"] = df[["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]].sum(axis=1)
df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
df["Has_Children"] = (df["Total_Children"] > 0).astype(int)
df["Living_With"] = np.where(df["Marital_Status"].isin(["Married", "Together"]), "Partner", "Alone")
df["Household_Size"] = df["Total_Children"] + np.where(df["Living_With"] == "Partner", 2, 1)
df["Income_Band"] = pd.cut(df["Income"], bins=[0, 30_000, 50_000, 70_000, 90_000, np.inf],
                           labels=["<30k", "30-50k", "50-70k", "70-90k", "90k+"], right=False).astype(str)
df["Age_Band"] = pd.cut(df["Age"], bins=[0, 30, 40, 50, 60, 70, np.inf],
                        labels=["<30", "30-39", "40-49", "50-59", "60-69", "70+"], right=False).astype(str)
df["Spend_per_Purchase"] = (df["Total_Spending"] / df["Total_Purchases"].replace(0, np.nan)).fillna(0).round(2)
df["Total_Accepted_Cmp"] = df[[f"AcceptedCmp{i}" for i in range(1, 6)]].sum(axis=1)   # campaign history (Section 3 only)
step("Derive features", f"Age, Customer_Tenure_Days/Months, Total_Spending, Total_Purchases, Total_Children, Has_Children, "
     f"Living_With, Household_Size, Income_Band, Age_Band, Spend_per_Purchase, Total_Accepted_Cmp; "
     f"reference date = {REF_DATE.date()} (latest Dt_Customer)", len(df))

# 8. drop constant columns
const_cols = [c for c in df.columns if df[c].nunique() == 1]
step("Drop constant columns", f"{const_cols} (Z_CostContact = 3 MU, Z_Revenue = 11 MU are kept as constants in Section 3)", len(const_cols))
df = df.drop(columns=const_cols)

# 9. final
df["Dt_Customer"] = df["Dt_Customer"].dt.strftime("%Y-%m-%d")
df = df.reset_index(drop=True)
df.to_csv(OUT, index=False)
step("Export", f"{OUT}: {df.shape[0]} rows x {df.shape[1]} columns", df.shape[0])

meta = dict(reference_date=str(REF_DATE.date()), income_median=float(inc_median), rows_in=2240, rows_out=int(df.shape[0]),
            columns_out=df.columns.tolist(), steps=log)
json.dump(meta, open("build/cleaning_log.json", "w"), indent=1)
with open("build/cleaning_log.md", "w", encoding="utf-8") as f:
    f.write("| # | Step | Detail | Rows / values affected |\n|---|---|---|---|\n")
    for s in log:
        f.write(f"| {s['step']} | {s['name']} | {s['detail']} | {s['affected']} |\n")
print(df.describe().T.round(1).to_string())
print(df.dtypes)
