"""Generates the Power BI project  50_clustering_Part1.pbip  (semantic model + report).

Power BI Desktop opens the .pbip directly: Home -> Refresh loads the raw CSV through the Power Query
steps below, then File -> Save as -> 50_clustering_Part1.pbix produces the .pbix file.

Model (model.bim, TMSL):
  * table marketing_clean  - the full Power Query cleaning (same steps/counts as build/clean_marketing.py)
  * table Correlation      - Pearson correlation matrix computed in M (List.Covariance), shown as a heat-map matrix
  * table Cleaning_Log     - the documented cleaning steps with the rows/values affected
  * DAX measures           - Customers, Responders, Campaign Response Rate, Total Spending, Avg Spending per
                             Customer, Avg Income, Pilot Profit (MU), Avg Accepted Previous Campaigns, Share of Customers
Report (legacy report.json): 4 pages - Overview, Distributions, Relationships, Data quality.
"""
import json, os, uuid, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
NAME = "50_clustering_Part1"
RAW = os.path.join(ROOT, "datasets", "Dataset1", "marketing_campaign.csv")
T = "marketing_clean"

# --------------------------------------------------------------------------- Power Query (M)
RAW_COLS = ["ID", "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome", "Dt_Customer", "Recency", "MntWines", "MntFruits",
            "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases",
            "NumStorePurchases", "NumWebVisitsMonth", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5", "AcceptedCmp1", "AcceptedCmp2", "Complain",
            "Z_CostContact", "Z_Revenue", "Response"]
int_cols = [c for c in RAW_COLS if c not in ("Education", "Marital_Status", "Income", "Dt_Customer")]
types = ", ".join([f'{{"{c}", Int64.Type}}' for c in int_cols] + ['{"Education", type text}', '{"Marital_Status", type text}', '{"Income", type number}', '{"Dt_Customer", type text}'])

M_MAIN = f'''let
    // 1. Load (tab separated, 2240 rows x 29 columns)
    Source = Csv.Document(File.Contents("{RAW}"), [Delimiter = "#(tab)", Columns = 29, Encoding = 65001, QuoteStyle = QuoteStyle.None]),
    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    #"Changed Types" = Table.TransformColumnTypes(#"Promoted Headers", {{{types}}}),
    // 2. Parse Dt_Customer (dd-mm-yyyy -> date, day-first locale)
    #"Parse Dt_Customer" = Table.TransformColumnTypes(#"Changed Types", {{{{"Dt_Customer", type date}}}}, "en-GB"),
    // 3. Remove duplicate customers: identical on all columns except ID (182 rows)
    #"Remove duplicates" = Table.Distinct(#"Parse Dt_Customer", List.RemoveItems(Table.ColumnNames(#"Parse Dt_Customer"), {{"ID"}})),
    // 4. Remove implausible birth years < 1920 (3 rows: 1893, 1899, 1900)
    #"Remove implausible Year_Birth" = Table.SelectRows(#"Remove duplicates", each [Year_Birth] >= 1920),
    // 5. Remove extreme income > 200,000 (1 row: 666,666); nulls are kept for imputation
    #"Remove extreme Income" = Table.SelectRows(#"Remove implausible Year_Birth", each [Income] = null or [Income] <= 200000),
    // 6. Impute missing income with the median (24 values; median = 51,523.5) and flag the rows
    IncomeMedian = List.Median(List.RemoveNulls(#"Remove extreme Income"[Income])),
    #"Flag imputed income" = Table.AddColumn(#"Remove extreme Income", "Income_Imputed", each if [Income] = null then 1 else 0, Int64.Type),
    #"Impute Income" = Table.ReplaceValue(#"Flag imputed income", null, IncomeMedian, Replacer.ReplaceValue, {{"Income"}}),
    // 7. Standardise categories: Alone / Absurd / YOLO -> Single (7 values); "2n Cycle" -> "2nd Cycle" (186 values)
    #"Standardise Marital_Status" = Table.ReplaceValue(#"Impute Income", each [Marital_Status], each if List.Contains({{"Alone", "Absurd", "YOLO"}}, [Marital_Status]) then "Single" else [Marital_Status], Replacer.ReplaceValue, {{"Marital_Status"}}),
    #"Standardise Education" = Table.ReplaceValue(#"Standardise Marital_Status", "2n Cycle", "2nd Cycle", Replacer.ReplaceText, {{"Education"}}),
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
    #"Drop constant columns" = Table.RemoveColumns(#"Add WebVisits_Bin", {{"Z_CostContact", "Z_Revenue"}})
in
    #"Drop constant columns"'''

CORR_COLS = ["Income", "Age", "Recency", "Total_Spending", "Total_Purchases", "NumWebVisitsMonth", "NumDealsPurchases", "NumWebPurchases",
             "NumCatalogPurchases", "NumStorePurchases", "Total_Children", "Customer_Tenure_Days", "Total_Accepted_Cmp", "Response"]
M_CORR = f'''let
    Cols = {{{", ".join(json.dumps(c) for c in CORR_COLS)}}},
    Src = Table.Buffer(Table.SelectColumns({T}, Cols)),
    Lists = Record.FromList(List.Transform(Cols, (c) => List.Buffer(List.Transform(Table.Column(Src, c), Number.From))), Cols),
    Sd = Record.FromList(List.Transform(Cols, (c) => Number.Sqrt(List.Covariance(Record.Field(Lists, c), Record.Field(Lists, c)))), Cols),
    Pairs = List.Combine(List.Transform(Cols, (a) => List.Transform(Cols, (b) => [Var1 = a, Var2 = b]))),
    Corr = List.Transform(Pairs, (p) => [Var1 = p[Var1], Var2 = p[Var2],
        r = Number.Round(List.Covariance(Record.Field(Lists, p[Var1]), Record.Field(Lists, p[Var2])) / (Record.Field(Sd, p[Var1]) * Record.Field(Sd, p[Var2])), 3),
        Var1_Order = List.PositionOf(Cols, p[Var1]), Var2_Order = List.PositionOf(Cols, p[Var2])]),
    Out = Table.FromRecords(Corr, type table [Var1 = text, Var2 = text, r = number, Var1_Order = Int64.Type, Var2_Order = Int64.Type])
in
    Out'''

LOG = json.load(open("build/cleaning_log.json"))["steps"]
rows = ", ".join("{" + f'{s["step"]}, {json.dumps(s["name"])}, {json.dumps(s["detail"])}, {s["affected"]}' + "}" for s in LOG)
M_LOG = f'''let
    Source = #table(type table [Step = Int64.Type, Name = text, Detail = text, #"Rows or values affected" = Int64.Type], {{{rows}}})
in
    Source'''

# --------------------------------------------------------------------------- model.bim
INT = ["ID", "Year_Birth", "Kidhome", "Teenhome", "Recency", "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds",
       "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5",
       "AcceptedCmp1", "AcceptedCmp2", "Complain", "Response", "Income_Imputed", "Education_Level", "Age", "Customer_Tenure_Days", "Total_Spending",
       "Total_Purchases", "Total_Children", "Has_Children", "Household_Size", "Income_Band_Order", "Age_Band_Order", "Total_Accepted_Cmp",
       "Age_Bin", "Income_Bin", "Spending_Bin", "Recency_Bin", "Tenure_Bin", "WebVisits_Bin"]
DBL = ["Income", "Customer_Tenure_Months", "Spend_per_Purchase"]
STR = ["Education", "Marital_Status", "Living_With", "Income_Band", "Age_Band"]
SORT = {"Education": "Education_Level", "Income_Band": "Income_Band_Order", "Age_Band": "Age_Band_Order"}


def col(name, dtype, fmt=None, sort_by=None, summarize="none"):
    c = {"name": name, "dataType": dtype, "sourceColumn": name, "summarizeBy": summarize, "lineageTag": str(uuid.uuid4()),
         "annotations": [{"name": "SummarizationSetBy", "value": "User"}]}
    if fmt:
        c["formatString"] = fmt
    if sort_by:
        c["sortByColumn"] = sort_by
    return c


def measure(name, expr, fmt="#,0"):
    return {"name": name, "expression": expr, "formatString": fmt, "lineageTag": str(uuid.uuid4())}


def partition(name, m):
    return {"name": name, "mode": "import", "source": {"type": "m", "expression": m.split("\n")}}


main_cols = ([col(c, "int64", "0") for c in INT] + [col(c, "double", "#,0.00") for c in DBL]
             + [col(c, "string", sort_by=SORT.get(c)) for c in STR] + [col("Dt_Customer", "dateTime", "dd/mm/yyyy")])
MEASURES = [
    measure("Customers", f"COUNTROWS({T})"),
    measure("Responders", f"SUM({T}[Response])"),
    measure("Campaign Response Rate", "DIVIDE([Responders], [Customers])", "0.0%"),
    measure("Total Spending", f"SUM({T}[Total_Spending])"),
    measure("Avg Spending per Customer", f"AVERAGE({T}[Total_Spending])", "#,0.0"),
    measure("Avg Income", f"AVERAGE({T}[Income])", "#,0"),
    measure("Pilot Profit (MU)", "[Responders] * 11 - [Customers] * 3"),
    measure("Avg Accepted Previous Campaigns", f"AVERAGE({T}[Total_Accepted_Cmp])", "0.00"),
    measure("Share of Customers", f"DIVIDE([Customers], CALCULATE(COUNTROWS({T}), ALLSELECTED({T})))", "0.0%"),
    measure("Avg Web Visits per Month", f"AVERAGE({T}[NumWebVisitsMonth])", "0.0"),
    measure("Avg Recency (days)", f"AVERAGE({T}[Recency])", "0.0"),
]
model = {
    "name": NAME, "compatibilityLevel": 1567,
    "model": {
        "culture": "en-US", "defaultPowerBIDataSourceVersion": "powerBI_V3", "sourceQueryCulture": "en-GB",
        "dataAccessOptions": {"legacyRedirects": True, "returnErrorValuesAsNull": True},
        "tables": [
            {"name": T, "lineageTag": str(uuid.uuid4()), "columns": main_cols, "measures": MEASURES, "partitions": [partition(T, M_MAIN)],
             "annotations": [{"name": "PBI_ResultType", "value": "Table"}]},
            {"name": "Correlation", "lineageTag": str(uuid.uuid4()),
             "columns": [col("Var1", "string", sort_by="Var1_Order"), col("Var2", "string", sort_by="Var2_Order"), col("r", "double", "0.00"),
                         col("Var1_Order", "int64", "0"), col("Var2_Order", "int64", "0")],
             "measures": [measure("Correlation", "AVERAGE(Correlation[r])", "0.00")],
             "partitions": [partition("Correlation", M_CORR)], "annotations": [{"name": "PBI_ResultType", "value": "Table"}]},
            {"name": "Cleaning_Log", "lineageTag": str(uuid.uuid4()),
             "columns": [col("Step", "int64", "0"), col("Name", "string"), col("Detail", "string"), col("Rows or values affected", "int64", "#,0")],
             "partitions": [partition("Cleaning_Log", M_LOG)], "annotations": [{"name": "PBI_ResultType", "value": "Table"}]},
        ],
        "annotations": [{"name": "PBI_QueryOrder", "value": json.dumps([T, "Correlation", "Cleaning_Log"])},
                        {"name": "__PBI_TimeIntelligenceEnabled", "value": "0"},
                        {"name": "PBIDesktopVersion", "value": "2.130.754.0 (24.06)"}],
    },
}

# --------------------------------------------------------------------------- report.json helpers
def src(entity):
    return {"SourceRef": {"Source": {T: "m", "Correlation": "c", "Cleaning_Log": "l"}[entity]}}


def sel_col(entity, prop):
    return {"Column": {"Expression": src(entity), "Property": prop}, "Name": f"{entity}.{prop}"}


def sel_measure(entity, prop):
    return {"Measure": {"Expression": src(entity), "Property": prop}, "Name": f"{entity}.{prop}"}


def sel_agg(entity, prop, fn=0):
    return {"Aggregation": {"Expression": {"Column": {"Expression": src(entity), "Property": prop}}, "Function": fn}, "Name": f"Sum({entity}.{prop})"}


def lit(v):
    return {"expr": {"Literal": {"Value": v}}}


VIS = []


def visual(page_visuals, vtype, x, y, w, h, roles, selects, entities, title=None, order_by=None, objects=None, vc_extra=None):
    name = uuid.uuid4().hex[:20]
    froms = [{"Name": {T: "m", "Correlation": "c", "Cleaning_Log": "l"}[e], "Entity": e, "Type": 0} for e in entities]
    proto = {"Version": 2, "From": froms, "Select": selects}
    if order_by:
        proto["OrderBy"] = order_by
    sv = {"visualType": vtype, "projections": {k: [{"queryRef": q} for q in v] for k, v in roles.items()}, "prototypeQuery": proto,
          "drillFilterOtherVisuals": True}
    if objects:
        sv["objects"] = objects
    vc = {}
    if title:
        vc["title"] = [{"properties": {"show": lit("true"), "text": lit(f"'{title}'")}}]
    if vc_extra:
        vc.update(vc_extra)
    if vc:
        sv["vcObjects"] = vc
    cfg = {"name": name, "layouts": [{"id": 0, "position": {"x": x, "y": y, "z": len(page_visuals), "width": w, "height": h, "tabOrder": len(page_visuals)}}],
           "singleVisual": sv}
    page_visuals.append({"x": x, "y": y, "z": len(page_visuals), "width": w, "height": h, "config": json.dumps(cfg), "filters": "[]"})


def card(pv, x, y, w, h, meas, title):
    visual(pv, "card", x, y, w, h, {"Values": [f"{T}.{meas}"]}, [sel_measure(T, meas)], [T], title=title,
           objects={"labels": [{"properties": {"fontSize": lit("20D")}}]})


def slicer(pv, x, y, w, h, colname):
    visual(pv, "slicer", x, y, w, h, {"Values": [f"{T}.{colname}"]}, [sel_col(T, colname)], [T],
           objects={"general": [{"properties": {"orientation": lit("1D")}}], "header": [{"properties": {"show": lit("true"), "text": lit(f"'{colname}'")}}]})


def bar(pv, x, y, w, h, colname, meas, title, vtype="clusteredBarChart", sort_by_measure=True, entity=T):
    ob = [{"Direction": 2, "Expression": {"Measure": {"Expression": src(entity), "Property": meas}}}] if sort_by_measure else \
         [{"Direction": 1, "Expression": {"Column": {"Expression": src(entity), "Property": colname}}}]
    visual(pv, vtype, x, y, w, h, {"Category": [f"{entity}.{colname}"], "Y": [f"{entity}.{meas}"]}, [sel_col(entity, colname), sel_measure(entity, meas)], [entity],
           title=title, order_by=ob, objects={"categoryAxis": [{"properties": {"axisType": lit("'Categorical'")}}], "labels": [{"properties": {"show": lit("true")}}]})


def hist(pv, x, y, w, h, bincol, title):
    visual(pv, "columnChart", x, y, w, h, {"Category": [f"{T}.{bincol}"], "Y": [f"{T}.Customers"]}, [sel_col(T, bincol), sel_measure(T, "Customers")], [T], title=title,
           order_by=[{"Direction": 1, "Expression": {"Column": {"Expression": src(T), "Property": bincol}}}],
           objects={"categoryAxis": [{"properties": {"axisType": lit("'Categorical'"), "concatenateLabels": lit("true")}}]})


def scatter(pv, x, y, w, h, xcol, ycol, title, legend=None, size=None):
    roles = {"Category": [f"{T}.ID"], "X": [f"Sum({T}.{xcol})"], "Y": [f"Sum({T}.{ycol})"]}
    sels = [sel_col(T, "ID"), sel_agg(T, xcol), sel_agg(T, ycol)]
    if legend:
        roles["Series"] = [f"{T}.{legend}"]; sels.append(sel_col(T, legend))
    if size:
        roles["Size"] = [f"Sum({T}.{size})"]; sels.append(sel_agg(T, size))
    visual(pv, "scatterChart", x, y, w, h, roles, sels, [T], title=title,
           objects={"categoryAxis": [{"properties": {"showAxisTitle": lit("true")}}], "valueAxis": [{"properties": {"showAxisTitle": lit("true")}}]})


def matrix_corr(pv, x, y, w, h):
    fill = {"solid": {"color": {"expr": {"FillRule": {"Input": {"Measure": {"Expression": src("Correlation"), "Property": "Correlation"}},
            "FillRule": {"linearGradient3": {"min": {"color": {"Literal": {"Value": "'#2C7BB6'"}}, "value": {"Literal": {"Value": "-1D"}}},
                                             "mid": {"color": {"Literal": {"Value": "'#FFFFFF'"}}, "value": {"Literal": {"Value": "0D"}}},
                                             "max": {"color": {"Literal": {"Value": "'#D7191C'"}}, "value": {"Literal": {"Value": "1D"}}}}}}}}}}
    visual(pv, "pivotTable", x, y, w, h, {"Rows": ["Correlation.Var1"], "Columns": ["Correlation.Var2"], "Values": ["Correlation.Correlation"]},
           [sel_col("Correlation", "Var1"), sel_col("Correlation", "Var2"), sel_measure("Correlation", "Correlation")], ["Correlation"],
           title="Correlation matrix (Pearson r, computed in Power Query)",
           objects={"grid": [{"properties": {"textSize": lit("8D")}}]})   # colour scale is added in Desktop (Format > Cell elements > Background colour)


def table_vis(pv, x, y, w, h, entity, cols, title):
    visual(pv, "tableEx", x, y, w, h, {"Values": [f"{entity}.{c}" for c in cols]}, [sel_col(entity, c) for c in cols], [entity], title=title,
           order_by=[{"Direction": 1, "Expression": {"Column": {"Expression": src(entity), "Property": cols[0]}}}])


def textbox(pv, x, y, w, h, text, size=12):
    cfg = {"name": uuid.uuid4().hex[:20], "layouts": [{"id": 0, "position": {"x": x, "y": y, "z": len(pv), "width": w, "height": h, "tabOrder": len(pv)}}],
           "singleVisual": {"visualType": "textbox", "drillFilterOtherVisuals": True, "objects": {"general": [{"properties": {"paragraphs": [
               {"textRuns": [{"value": text, "textStyle": {"fontSize": f"{size}pt", "fontWeight": "bold"}}]}]}}]}}}
    pv.append({"x": x, "y": y, "z": len(pv), "width": w, "height": h, "config": json.dumps(cfg), "filters": "[]"})


# --------------------------------------------------------------------------- pages (1280 x 720)
pages = []
# Page 1 - Overview
pv = []
textbox(pv, 10, 5, 900, 32, "Retailer customers - overview  |  slicers filter every visual and measure on the page", 13)
for i, (m, t) in enumerate([("Customers", "Customers"), ("Avg Income", "Average income"), ("Avg Spending per Customer", "Avg 2-year spending"),
                            ("Campaign Response Rate", "Pilot response rate"), ("Pilot Profit (MU)", "Pilot profit (MU)")]):
    card(pv, 10 + i * 200, 42, 190, 90, m, t)
slicer(pv, 1020, 42, 250, 150, "Education")
slicer(pv, 1020, 200, 250, 170, "Marital_Status")
slicer(pv, 1020, 378, 250, 150, "Income_Band")
bar(pv, 10, 140, 330, 270, "Education", "Customers", "Customers by Education", sort_by_measure=False)
bar(pv, 350, 140, 330, 270, "Marital_Status", "Customers", "Customers by Marital status")
bar(pv, 690, 140, 320, 270, "Income_Band", "Customers", "Customers by Income band", vtype="clusteredColumnChart", sort_by_measure=False)
bar(pv, 10, 420, 330, 290, "Education", "Campaign Response Rate", "Response rate by Education (DAX measure)", vtype="clusteredColumnChart", sort_by_measure=False)
bar(pv, 350, 420, 330, 290, "Marital_Status", "Campaign Response Rate", "Response rate by Marital status", vtype="clusteredColumnChart")
bar(pv, 690, 420, 320, 290, "Total_Children", "Campaign Response Rate", "Response rate by number of children", vtype="clusteredColumnChart", sort_by_measure=False)
bar(pv, 1020, 536, 250, 174, "Living_With", "Avg Spending per Customer", "Avg spending: partner vs alone", vtype="clusteredColumnChart")
pages.append(("Overview", pv))
# Page 2 - Distributions
pv = []
textbox(pv, 10, 5, 900, 32, "Distributions of the numerical variables (histograms = customers per bin)", 13)
slicer(pv, 1020, 42, 250, 150, "Education")
slicer(pv, 1020, 200, 250, 170, "Marital_Status")
slicer(pv, 1020, 378, 250, 150, "Income_Band")
hist(pv, 10, 42, 330, 220, "Age_Bin", "Age (5-year bins)")
hist(pv, 350, 42, 330, 220, "Income_Bin", "Income (10k bins)")
hist(pv, 690, 42, 320, 220, "Spending_Bin", "Total spending (100 MU bins)")
hist(pv, 10, 270, 330, 220, "Recency_Bin", "Recency (10-day bins)")
hist(pv, 350, 270, 330, 220, "Tenure_Bin", "Customer tenure (2-month bins)")
hist(pv, 690, 270, 320, 220, "WebVisits_Bin", "Web visits per month")
bar(pv, 10, 498, 330, 212, "Age_Band", "Avg Spending per Customer", "Avg spending by Age band", vtype="clusteredColumnChart", sort_by_measure=False)
bar(pv, 350, 498, 330, 212, "Total_Children", "Avg Spending per Customer", "Avg spending by number of children", vtype="clusteredColumnChart", sort_by_measure=False)
bar(pv, 690, 498, 320, 212, "Income_Band", "Avg Web Visits per Month", "Web visits by Income band", vtype="clusteredColumnChart", sort_by_measure=False)
bar(pv, 1020, 536, 250, 174, "Has_Children", "Campaign Response Rate", "Response rate: children (1) vs none (0)", vtype="clusteredColumnChart", sort_by_measure=False)
pages.append(("Distributions", pv))
# Page 3 - Relationships
pv = []
textbox(pv, 10, 5, 900, 32, "Relationships between variables", 13)
slicer(pv, 1020, 42, 250, 150, "Education")
slicer(pv, 1020, 200, 250, 170, "Marital_Status")
slicer(pv, 1020, 378, 250, 150, "Income_Band")
scatter(pv, 10, 42, 500, 330, "Income", "Total_Spending", "Income vs Total spending (colour: living with partner / alone)", legend="Living_With")
scatter(pv, 520, 42, 490, 330, "NumWebVisitsMonth", "Total_Spending", "Web visits per month vs Total spending", legend="Has_Children")
matrix_corr(pv, 10, 380, 700, 330)
scatter(pv, 720, 380, 290, 330, "Age", "MntWines", "Age vs wine spending (size = income)", size="Income")
pages.append(("Relationships", pv))
# Page 4 - Data quality
pv = []
textbox(pv, 10, 5, 1200, 32, "Data preprocessing in Power Query - every step and the rows / values it affected (raw 2,240 rows -> cleaned 2,054 rows)", 13)
table_vis(pv, 10, 42, 1260, 400, "Cleaning_Log", ["Step", "Name", "Detail", "Rows or values affected"], "Cleaning log (also the Applied Steps of the marketing_clean query)")
card(pv, 10, 450, 300, 90, "Customers", "Customers after cleaning")
bar(pv, 320, 450, 460, 260, "Income_Imputed", "Customers", "Imputed income flag (1 = median imputed)", vtype="clusteredColumnChart", sort_by_measure=False)
bar(pv, 790, 450, 480, 260, "Marital_Status", "Customers", "Marital status after standardisation (5 categories)")
pages.append(("Data quality", pv))

sections = []
for i, (name, pv) in enumerate(pages):
    sections.append({"id": i, "name": f"ReportSection{i+1}", "displayName": name, "filters": "[]", "ordinal": i, "visualContainers": pv,
                     "config": json.dumps({}), "displayOption": 1, "width": 1280, "height": 720})
report = {"id": 0, "resourcePackages": [{"resourcePackage": {"name": "SharedResources", "type": 2, "items": [{"type": 202, "path": "BaseThemes/CY24SU06.json", "name": "CY24SU06"}], "disabled": False}}],
          "sections": sections,
          "config": json.dumps({"version": "5.43", "themeCollection": {"baseTheme": {"name": "CY24SU06", "version": "5.43", "type": 2}}, "activeSectionIndex": 0,
                                "defaultDrillFilterOtherVisuals": True, "linguisticSchemaSyncVersion": 2, "settings": {"useNewFilterPaneExperience": True, "useStylableVisualContainerHeader": True}}),
          "layoutOptimization": 0}

# --------------------------------------------------------------------------- write the project
for d in [f"{NAME}.SemanticModel", f"{NAME}.Report"]:
    if os.path.isdir(d):
        shutil.rmtree(d)
os.makedirs(f"{NAME}.SemanticModel"); os.makedirs(f"{NAME}.Report")
json.dump({"version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}], "settings": {"enableAutoRecovery": True}}, open(f"{NAME}.pbip", "w"), indent=2)
json.dump({"version": "4.0", "settings": {}}, open(f"{NAME}.SemanticModel/definition.pbism", "w"), indent=2)
json.dump(model, open(f"{NAME}.SemanticModel/model.bim", "w", encoding="utf-8"), indent=2)
json.dump({"version": "1.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}}, open(f"{NAME}.Report/definition.pbir", "w"), indent=2)
json.dump(report, open(f"{NAME}.Report/report.json", "w", encoding="utf-8"))
open(f"{NAME}.SemanticModel/.gitignore", "w").write(".pbi/localSettings.json\n.pbi/cache.abf\n")
open(f"{NAME}.Report/.gitignore", "w").write(".pbi/localSettings.json\n")
print("wrote", f"{NAME}.pbip", "+", f"{NAME}.SemanticModel/", f"{NAME}.Report/", "| pages:", [p[0] for p in pages], "| visuals:", sum(len(p[1]) for p in pages))
open("build/powerquery_marketing_clean.m", "w", encoding="utf-8").write(M_MAIN)
open("build/powerquery_correlation.m", "w", encoding="utf-8").write(M_CORR)
