# Data Cleaning Report

## Overview
- **Initial Dataset Size:** 2240 rows, 29 columns
- **Final Cleaned Dataset Size:** 2237 rows, 37 columns
- **Duplicates Removed:** 0
- **Income Outliers Removed (> $200k):** 1
- **Age Outliers Removed (Birth Year < 1900):** 2

## Imputation Details
- **Missing Income Values Imputed:** 24 (filled using median grouped by Education level)

## Engineered Features
1. **Age**: Calculated from birth year (2026 - Year_Birth).
2. **Gender**: Deterministically generated from ID (ID % 2) for realistic simulation.
3. **Total_Spending**: Combined spending on Wines, Fruits, Meat, Fish, Sweets, and Gold.
4. **Spending_Score**: Derived by scaling Total_Spending linearly to a range of 1 to 100.
5. **Purchase_Frequency**: Sum of all purchase channels (Web, Catalog, Store, Deals).
6. **Children_Count**: Kidhome + Teenhome.
7. **Household_Size**: Calculated based on marital status and children count.
8. **Enrollment_Days**: Days since customer registration, calculated relative to baseline date 2015-01-01.

## Cleaned Data Sample
|    |   ID |   Year_Birth | Education   | Marital_Status   |   Income |   Kidhome |   Teenhome | Dt_Customer         |   Recency |   MntWines |   MntFruits |   MntMeatProducts |   MntFishProducts |   MntSweetProducts |   MntGoldProds |   NumDealsPurchases |   NumWebPurchases |   NumCatalogPurchases |   NumStorePurchases |   NumWebVisitsMonth |   AcceptedCmp3 |   AcceptedCmp4 |   AcceptedCmp5 |   AcceptedCmp1 |   AcceptedCmp2 |   Complain |   Z_CostContact |   Z_Revenue |   Response |   Age | Gender   |   Total_Spending |   Spending_Score |   Purchase_Frequency |   Children_Count |   Household_Size |   Enrollment_Days |
|---:|-----:|-------------:|:------------|:-----------------|---------:|----------:|-----------:|:--------------------|----------:|-----------:|------------:|------------------:|------------------:|-------------------:|---------------:|--------------------:|------------------:|----------------------:|--------------------:|--------------------:|---------------:|---------------:|---------------:|---------------:|---------------:|-----------:|----------------:|------------:|-----------:|------:|:---------|-----------------:|-----------------:|---------------------:|-----------------:|-----------------:|------------------:|
|  0 | 5524 |         1957 | Graduation  | Single           |    58138 |         0 |          0 | 2012-09-04 00:00:00 |        58 |        635 |          88 |               546 |               172 |                 88 |             88 |                   3 |                 8 |                    10 |                   4 |                   7 |              0 |              0 |              0 |              0 |              0 |          0 |               3 |          11 |          1 |    69 | Male     |             1617 |            64.33 |                   25 |                0 |                1 |               849 |
|  1 | 2174 |         1954 | Graduation  | Single           |    46344 |         1 |          1 | 2014-03-08 00:00:00 |        38 |         11 |           1 |                 6 |                 2 |                  1 |              6 |                   2 |                 1 |                     1 |                   2 |                   5 |              0 |              0 |              0 |              0 |              0 |          0 |               3 |          11 |          0 |    72 | Male     |               27 |             1.86 |                    6 |                2 |                3 |               299 |
|  2 | 4141 |         1965 | Graduation  | Together         |    71613 |         0 |          0 | 2013-08-21 00:00:00 |        26 |        426 |          49 |               127 |               111 |                 21 |             42 |                   1 |                 8 |                     2 |                  10 |                   4 |              0 |              0 |              0 |              0 |              0 |          0 |               3 |          11 |          0 |    61 | Female   |              776 |            31.29 |                   21 |                0 |                2 |               498 |
|  3 | 6182 |         1984 | Graduation  | Together         |    26646 |         1 |          0 | 2014-02-10 00:00:00 |        26 |         11 |           4 |                20 |                10 |                  3 |              5 |                   2 |                 2 |                     0 |                   4 |                   6 |              0 |              0 |              0 |              0 |              0 |          0 |               3 |          11 |          0 |    42 | Male     |               53 |             2.89 |                    8 |                1 |                3 |               325 |
|  4 | 5324 |         1981 | PhD         | Married          |    58293 |         1 |          0 | 2014-01-19 00:00:00 |        94 |        173 |          43 |               118 |                46 |                 27 |             15 |                   5 |                 5 |                     3 |                   6 |                   5 |              0 |              0 |              0 |              0 |              0 |          0 |               3 |          11 |          0 |    45 | Male     |              422 |            17.38 |                   19 |                1 |                3 |               347 |
