let
    Cols = {"Income", "Age", "Recency", "Total_Spending", "Total_Purchases", "NumWebVisitsMonth", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "Total_Children", "Customer_Tenure_Days", "Total_Accepted_Cmp", "Response"},
    Src = Table.Buffer(Table.SelectColumns(marketing_clean, Cols)),
    Lists = Record.FromList(List.Transform(Cols, (c) => List.Buffer(List.Transform(Table.Column(Src, c), Number.From))), Cols),
    Sd = Record.FromList(List.Transform(Cols, (c) => Number.Sqrt(List.Covariance(Record.Field(Lists, c), Record.Field(Lists, c)))), Cols),
    Pairs = List.Combine(List.Transform(Cols, (a) => List.Transform(Cols, (b) => [Var1 = a, Var2 = b]))),
    Corr = List.Transform(Pairs, (p) => [Var1 = p[Var1], Var2 = p[Var2],
        r = Number.Round(List.Covariance(Record.Field(Lists, p[Var1]), Record.Field(Lists, p[Var2])) / (Record.Field(Sd, p[Var1]) * Record.Field(Sd, p[Var2])), 3),
        Var1_Order = List.PositionOf(Cols, p[Var1]), Var2_Order = List.PositionOf(Cols, p[Var2])]),
    Out = Table.FromRecords(Corr, type table [Var1 = text, Var2 = text, r = number, Var1_Order = Int64.Type, Var2_Order = Int64.Type])
in
    Out