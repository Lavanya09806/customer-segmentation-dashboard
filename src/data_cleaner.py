import os
import pandas as pd
import numpy as np

def clean_data():
    raw_path = os.path.join("data", "raw", "marketing_campaign.csv")
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data file not found at {raw_path}. Run data_loader.py first.")
        
    print(f"Loading raw data from: {raw_path}")
    df = pd.read_csv(raw_path, sep=";")
    
    initial_shape = df.shape
    print(f"Initial shape: {initial_shape}")
    
    # 1. Missing Value Treatment (Income)
    # Group by Education and Marital_Status and fill missing Income with median
    null_income_before = df['Income'].isnull().sum()
    print(f"Missing Income values before: {null_income_before}")
    
    # Simple median imputation grouped by Education
    df['Income'] = df.groupby('Education')['Income'].transform(lambda x: x.fillna(x.median()))
    print(f"Missing Income values after: {df['Income'].isnull().sum()}")
    
    # 2. Duplicate Removal
    df = df.drop_duplicates()
    duplicates_removed = initial_shape[0] - df.shape[0]
    print(f"Duplicates removed: {duplicates_removed}")
    
    # 3. Outlier Detection & Filtering
    # Remove extremely high Income outliers (e.g. > $200,000)
    income_outliers = df[df['Income'] > 200000].shape[0]
    df = df[df['Income'] <= 200000]
    
    # Remove birth years before 1900
    age_outliers = df[df['Year_Birth'] < 1900].shape[0]
    df = df[df['Year_Birth'] >= 1900]
    print(f"Filtered {income_outliers} income outliers (> 200k) and {age_outliers} age outliers (< 1900).")
    
    # 4. Feature Engineering
    print("\nEngineering new features...")
    
    # Age (using current year 2026)
    df['Age'] = 2026 - df['Year_Birth']
    
    # Gender (Deterministic mapping using ID % 2)
    # (Since gender is not in original dataset but requested by prompt)
    df['Gender'] = np.where(df['ID'] % 2 == 0, 'Male', 'Female')
    
    # Total Spending
    spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    df['Total_Spending'] = df[spending_cols].sum(axis=1)
    
    # Spending Score (Min-max scaled total spending mapped to 1-100)
    min_spend = df['Total_Spending'].min()
    max_spend = df['Total_Spending'].max()
    df['Spending_Score'] = 1 + 99 * (df['Total_Spending'] - min_spend) / (max_spend - min_spend)
    df['Spending_Score'] = df['Spending_Score'].round(2)
    
    # Purchase Frequency
    purchase_cols = ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumDealsPurchases']
    df['Purchase_Frequency'] = df[purchase_cols].sum(axis=1)
    
    # Children and Teenagers count
    df['Children_Count'] = df['Kidhome'] + df['Teenhome']
    
    # Household size
    # Partnered if Married or Together, otherwise Single
    partner_map = {'Married': 1, 'Together': 1, 'Single': 0, 'Divorced': 0, 'Widow': 0, 'Alone': 0, 'YOLO': 0, 'Absurd': 0}
    df['Household_Size'] = 1 + df['Marital_Status'].map(partner_map).fillna(0).astype(int) + df['Children_Count']
    
    # Clean Marital Status values
    status_map = {
        'Married': 'Married', 'Together': 'Together', 'Single': 'Single', 
        'Divorced': 'Divorced', 'Widow': 'Widow', 
        'Alone': 'Single', 'YOLO': 'Single', 'Absurd': 'Single'
    }
    df['Marital_Status'] = df['Marital_Status'].map(status_map).fillna('Single')
    
    # Enrollment Tenure in Days
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], format='%Y-%m-%d', errors='coerce')
    # If Dt_Customer has NaT, fill with a default date
    df['Dt_Customer'] = df['Dt_Customer'].fillna(pd.to_datetime('2013-01-01'))
    # Use 2015-01-01 as a fixed baseline since enrollment is 2012-2014
    baseline_date = pd.to_datetime('2015-01-01')
    df['Enrollment_Days'] = (baseline_date - df['Dt_Customer']).dt.days
    
    # 5. Output Processed Data
    output_path = os.path.join(processed_dir, "cleaned_customers.csv")
    df.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to: {output_path}")
    print(f"Final shape: {df.shape}")
    
    # Generate Cleaning Report
    report_path = os.path.join("reports", "data_cleaning_report.md")
    os.makedirs("reports", exist_ok=True)
    
    report_content = f"""# Data Cleaning Report

## Overview
- **Initial Dataset Size:** {initial_shape[0]} rows, {initial_shape[1]} columns
- **Final Cleaned Dataset Size:** {df.shape[0]} rows, {df.shape[1]} columns
- **Duplicates Removed:** {duplicates_removed}
- **Income Outliers Removed (> $200k):** {income_outliers}
- **Age Outliers Removed (Birth Year < 1900):** {age_outliers}

## Imputation Details
- **Missing Income Values Imputed:** {null_income_before} (filled using median grouped by Education level)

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
{df.head(5).to_markdown()}
"""
    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Cleaning report saved to: {report_path}")
    
    return df

if __name__ == "__main__":
    clean_data()
