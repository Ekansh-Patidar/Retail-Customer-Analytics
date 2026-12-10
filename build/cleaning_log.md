| # | Step | Detail | Rows / values affected |
|---|---|---|---|
| 1 | Load | tab-delimited source, 2240 rows x 29 columns | 2240 |
| 2 | Parse Dt_Customer | text dd-mm-yyyy -> date (locale must be set to day-first in Power Query) | 2240 |
| 3 | Remove duplicate customers | rows identical on all 28 non-ID columns (same birth year, income, enrolment date, recency and every spend/purchase count) - almost surely the same customer entered twice | 182 |
| 4 | Remove implausible Year_Birth | Year_Birth < 1920 (age > 94 at reference date 2014-06-29): [1893, 1899, 1900] | 3 |
| 5 | Remove extreme Income | Income > 200,000 (value(s) [666666.0]; next largest = 162,397); clearly a data-entry placeholder | 1 |
| 6 | Impute missing Income | replace null with the median income 51,523.5; flag column Income_Imputed added | 24 |
| 7 | Standardise Marital_Status | Alone/Absurd/YOLO -> Single (Alone is a synonym; Absurd and YOLO are joke entries from people who did not declare a partner) | 7 |
| 8 | Standardise Education label | '2n Cycle' -> '2nd Cycle' (typo); ordinal level Basic < 2nd Cycle < Graduation < Master < PhD | 186 |
| 9 | Derive features | Age, Customer_Tenure_Days/Months, Total_Spending, Total_Purchases, Total_Children, Has_Children, Living_With, Household_Size, Income_Band, Age_Band, Spend_per_Purchase, Total_Accepted_Cmp; reference date = 2014-06-29 (latest Dt_Customer) | 2054 |
| 10 | Drop constant columns | ['Z_CostContact', 'Z_Revenue'] (Z_CostContact = 3 MU, Z_Revenue = 11 MU are kept as constants in Section 3) | 2 |
| 11 | Export | 50_marketing_cleaned.csv: 2054 rows x 42 columns | 2054 |
