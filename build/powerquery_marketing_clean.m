let
    // 1. Load (tab separated, 2240 rows x 29 columns)
    Source = Csv.Document(File.Contents("C:\path\to\Retail-Customer-Analytics\datasets\Dataset1\marketing_campaign.csv"), [Delimiter = "#(tab)", Columns = 29, Encoding = 65001, QuoteStyle = QuoteStyle.None]),
    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    #"Changed Types" = Table.TransformColumnTypes(#"Promoted Headers", {{"ID", Int64.Type}, {"Year_Birth", Int64.Type}, {"Kidhome", Int64.Type}, {"Teenhome", Int64.Type}, {"Recency", Int64.Type}, {"MntWines", Int64.Type}, {"MntFruits", Int64.Type}, {"MntMeatProducts", Int64.Type}, {"MntFishProducts", Int64.Type}, {"MntSweetProducts", Int64.Type}, {"MntGoldProds", Int64.Type}, {"NumDealsPurchases", Int64.Type}, {"NumWebPurchases", Int64.Type}, {"NumCatalogPurchases", Int64.Type}, {"NumStorePurchases", Int64.Type}, {"NumWebVisitsMonth", Int64.Type}, {"AcceptedCmp3", Int64.Type}, {"AcceptedCmp4", Int64.Type}, {"AcceptedCmp5", Int64.Type}, {"AcceptedCmp1", Int64.Type}, {"AcceptedCmp2", Int64.Type}, {"Complain", Int64.Type}, {"Z_CostContact", Int64.Type}, {"Z_Revenue", Int64.Type}, {"Response", Int64.Type}, {"Education", type text}, {"Marital_Status", type text}, {"Income", type number}, {"Dt_Customer", type text}}),
    // 2. Parse Dt_Customer (dd-mm-yyyy -> date, day-first locale)
    #"Parse Dt_Customer" = Table.TransformColumnTypes(#"Changed Types", {{"Dt_Customer", type date}}, "en-GB"),
    // 3. Remove duplicate customers: identical on all columns except ID (182 rows)
    #"Remove duplicates" = Table.Distinct(#"Parse Dt_Customer", List.RemoveItems(Table.ColumnNames(#"Parse Dt_Customer"), {"ID"})),
    // 4. Remove implausible birth years < 1920 (3 rows: 1893, 1899, 1900)
    #"Remove implausible Year_Birth" = Table.SelectRows(#"Remove duplicates", each [Year_Birth] >= 1920),
    // 5. Remove extreme income > 200,000 (1 row: 666,666); nulls are kept for imputation
    #"Remove extreme Income" = Table.SelectRows(#"Remove implausible Year_Birth", each [Income] = null or [Income] <= 200000),
    // 6. Impute missing income with the median (24 values; median = 51,523.5) and flag the rows
    IncomeMedian = List.Median(List.RemoveNulls(#"Remove extreme Income"[Income])),
    #"Flag imputed income" = Table.AddColumn(#"Remove extreme Income", "Income_Imputed", each if [Income] = null then 1 else 0, Int64.Type),
    #"Impute Income" = Table.ReplaceValue(#"Flag imputed income", null, IncomeMedian, Replacer.ReplaceValue, {"Income"}),
    // 7. Standardise categories: Alone / Absurd / YOLO -> Single (7 values); "2n Cycle" -> "2nd Cycle" (186 values)
    #"Standardise Marital_Status" = Table.ReplaceValue(#"Impute Income", each [Marital_Status], each if List.Contains({"Alone", "Absurd", "YOLO"}, [Marital_Status]) then "Single" else [Marital_Status], Replacer.ReplaceValue, {"Marital_Status"}),
    #"Standardise Education" = Table.ReplaceValue(#"Standardise Marital_Status", "2n Cycle", "2nd Cycle", Replacer.ReplaceText, {"Education"}),
    #"Add Education_Level" = Table.AddColumn(#"Standardise Education", "Education_Level", each if [Education] = "Basic" then 0 else if [Education] = "2nd Cycle" then 1 else if [Education] = "Graduation" then 2 else if [Education] = "Master" then 3 else 4, Int64.Type),
    // 8. Derived features relative to the fixed reference date = latest enrolment date in the data (29-06-2014)
    RefDate = List.Max(#"Add Education_Level"[Dt_Customer]),
    #"Add Age" = Table.AddColumn(#"Add Education_Level", "Age", each Date.Year(RefDate) - [Year_Birth], Int64.Type),
    #"Add Customer_Tenure_Days" = Table.AddColumn(#"Add Age", "Customer_Tenure_Days", each Duration.Days(RefDate - [Dt_Customer]), Int64.Type),
    #"Add Customer_Tenure_Months" = Table.AddColumn(#"Add Customer_Tenure_Days", "Customer_Tenure_Months", each Number.Round([Customer_Tenure_Days] / 30.4375, 1), type number),
    #"Add Total_Spending" = Table.AddColumn(#"Add Customer_Tenure_Months", "Total_Spending", each [MntWines] + [MntFruits] + [MntMeatProducts] + [MntFishProducts] + [MntSweetProducts] + [MntGoldProds], Int64.Type),
    #"Add Total_Purchases" = Table.AddColumn(#"Add Total_Spending", "Total_Purchases", each [NumWebPurchases] + [NumCatalogPurchases] + [NumStorePurchases], Int64.Type),
    #"Add Total_Children" = Table.AddColumn(#"Add Total_Purchases", "Total_Children", each [Kidhome] + [Teenhome], Int64.Type),
    #"Add Has_Children" = Table.AddColumn(#"Add Total_Children", "Has_Children", each if [Total_Children] > 0 then 1 else 0, Int64.Type),
    #"Add Living_With" = Table.AddColumn(#"Add Has_Children", "Living_With", each if [Marital_Status] = "Married" or [Marital_Status] = "Together" then "Partner" else "Alone", type text),
    #"Add Household_Size" = Table.AddColumn(#"Add Living_With", "Household_Size", each [Total_Children] + (if [Living_With] = "Partner" then 2 else 1), Int64.Type),
    #"Add Income_Band" = Table.AddColumn(#"Add Household_Size", "Income_Band", each if [Income] < 30000 then "<30k" else if [Income] < 50000 then "30-50k" else if [Income] < 70000 then "50-70k" else if [Income] < 90000 then "70-90k" else "90k+", type text),
    #"Add Income_Band_Order" = Table.AddColumn(#"Add Income_Band", "Income_Band_Order", each if [Income] < 30000 then 1 else if [Income] < 50000 then 2 else if [Income] < 70000 then 3 else if [Income] < 90000 then 4 else 5, Int64.Type),
    #"Add Age_Band" = Table.AddColumn(#"Add Income_Band_Order", "Age_Band", each if [Age] < 30 then "<30" else if [Age] < 40 then "30-39" else if [Age] < 50 then "40-49" else if [Age] < 60 then "50-59" else if [Age] < 70 then "60-69" else "70+", type text),
    #"Add Age_Band_Order" = Table.AddColumn(#"Add Age_Band", "Age_Band_Order", each if [Age] < 30 then 1 else if [Age] < 40 then 2 else if [Age] < 50 then 3 else if [Age] < 60 then 4 else if [Age] < 70 then 5 else 6, Int64.Type),
    #"Add Spend_per_Purchase" = Table.AddColumn(#"Add Age_Band_Order", "Spend_per_Purchase", each if [Total_Purchases] = 0 then 0 else Number.Round([Total_Spending] / [Total_Purchases], 2), type number),
    #"Add Total_Accepted_Cmp" = Table.AddColumn(#"Add Spend_per_Purchase", "Total_Accepted_Cmp", each [AcceptedCmp1] + [AcceptedCmp2] + [AcceptedCmp3] + [AcceptedCmp4] + [AcceptedCmp5], Int64.Type),
    // 9. Histogram bins (lower edge of each bin)
    #"Add Age_Bin" = Table.AddColumn(#"Add Total_Accepted_Cmp", "Age_Bin", each Number.RoundDown([Age] / 5) * 5, Int64.Type),
    #"Add Income_Bin" = Table.AddColumn(#"Add Age_Bin", "Income_Bin", each Number.RoundDown([Income] / 10000) * 10000, Int64.Type),
    #"Add Spending_Bin" = Table.AddColumn(#"Add Income_Bin", "Spending_Bin", each Number.RoundDown([Total_Spending] / 100) * 100, Int64.Type),
    #"Add Recency_Bin" = Table.AddColumn(#"Add Spending_Bin", "Recency_Bin", each Number.RoundDown([Recency] / 10) * 10, Int64.Type),
    #"Add Tenure_Bin" = Table.AddColumn(#"Add Recency_Bin", "Tenure_Bin", each Number.RoundDown([Customer_Tenure_Months] / 2) * 2, Int64.Type),
    #"Add WebVisits_Bin" = Table.AddColumn(#"Add Tenure_Bin", "WebVisits_Bin", each [NumWebVisitsMonth], Int64.Type),
    // 10. Drop the constant columns (3 MU per contact, 11 MU per acceptance are used as constants in Section 3)
    #"Drop constant columns" = Table.RemoveColumns(#"Add WebVisits_Bin", {"Z_CostContact", "Z_Revenue"})
in
    #"Drop constant columns"