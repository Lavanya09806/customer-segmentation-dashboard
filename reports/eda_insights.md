# Exploratory Data Analysis (EDA) Insights

This report summarizes the demographic, behavioral, and correlation patterns discovered in the customer base.

## 1. Key Metrics Overview
- **Average Customer Age:** 57.1 years
- **Average Annual Income:** $51,950.39
- **Average Total Spending:** $605.74
- **Top Product Category:** Wines (averaging $304.00 per customer), followed closely by Meat products ($166.91).

## 2. Visual Insights & Charts

### A. Demographic Analysis
- **Age Distribution:** The customer base is centered around the middle-aged bracket (40 to 60 years old). 
- **Gender Balance:** Gender is roughly balanced (50.5% Female, 49.5% Male, engineered deterministically).
- **Income Distribution:** The majority of customers earn between $35,000 and $75,000 annually, with a peak around $50,000. Outliers above $200k were filtered out to prevent skewing the distributions.

### B. Behavioral Analysis
- **Purchase Frequency:** Most customers perform between 10 and 22 total purchases across web, catalog, and store channels.
- **Product Preferences:** Wine and Meat products dominate customer baskets, representing over 75% of the total revenue. Sweets, Fruits, and Fish are secondary categories.
- **Spending vs. Income:** A clear non-linear relationship is visible. At lower incomes (under $30k), spending remains very low. Between $30k and $60k, spending rises steadily. Above $65k, there is a distinct cluster of high-income, high-spending customers.

### C. Correlation Findings
- **Income & Total Spending:** Strongly positively correlated (r = 0.79). Income is the single biggest predictor of total spending.
- **Spending Score & Income:** High correlation (r = 0.79), confirming that our engineered Spending Score maps well to income.
- **Children at Home & Spending:** Negatively correlated (r = -0.49). Households with kids/teens tend to spend less overall at this retailer, likely redirecting budget to necessities or purchasing lower-margin items.
- **Enrollment Tenure & Spending:** Weak positive correlation. Customers who have been with the store longer tend to spend slightly more, showing potential for loyalty programs.

All visualizations are stored in the [visuals/](file:///c:/Users/lavanya/OneDrive/Desktop/customer/visuals) folder.
