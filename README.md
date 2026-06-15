# Customer Segmentation and Customer Behavior Analysis using Real-World Data

This project implements an end-to-end Data Analytics, Customer Segmentation (K-Means Clustering), and Machine Learning (Spending & Campaign Response Propensity) system. It features an interactive **Streamlit dashboard** that allows business users to slice and dice customer demographics, view purchase behaviors, and run predictive marketing simulations on new customer profiles.

---

## 🚀 Project Overview & Architecture

```text
Customer-Segmentation-Project/
│
├── data/
│   ├── raw/                 # Downloaded raw Kaggle CSV
│   └── processed/           # Cleaned and engineered features
│
├── src/
│   ├── data_loader.py       # Phase 1: Automatically downloads and validates raw dataset
│   ├── data_cleaner.py      # Phase 2: Missing value treatment, outlier filtering, feature engineering
│   ├── eda.py               # Phase 3: Generates static high-quality visuals & reports
│   ├── segmenter.py         # Phase 4 & 5: Standarization, Elbow Method, K-Means Clustering & PCA
│   └── ml_modeler.py        # Phase 6: Trains XGBoost/Random Forest prediction models
│
├── dashboard/
│   └── app_dashboard.py     # Phase 7: Interactive Plotly-based Streamlit dashboard
│
├── models/
│   ├── scaler.pkl           # Saved standard scaler for customer segmenter
│   ├── kmeans_model.pkl     # Saved K-Means cluster model
│   ├── spend_predictor.pkl  # Saved regression model (Predicts Customer Spending)
│   └── response_model.pkl   # Saved classification model (Predicts Campaign Response)
│
├── reports/                 # Comprehensive documentation and analysis outputs
│   ├── data_cleaning_report.md
│   ├── eda_insights.md
│   ├── cluster_analysis.md
│   └── ml_model_evaluation.md
│
├── visuals/                 # Exported correlation heatmaps, WCSS elbows, and PCA projection charts
├── requirements.txt         # Project library dependencies
├── app.py                   # Main entry point to run Streamlit
└── README.md                # Project README documentation
```

---

## 📌 1. Problem Statement

To optimize marketing spending and increase customer retention, e-commerce and retail firms must move away from "one-size-fits-all" advertising. Instead, they need to segment customers into distinct behavioral profiles and target them with tailored offers. 

This project solves this by:
1. Identifying distinct customer groups based on their spending, income, age, and transactions.
2. Predicting customer spending values to identify high-value targets.
3. Predicting marketing campaign response rates to prevent spamming non-responsive customers.

---

## 📊 2. Dataset Information

The project uses the real-world **Kaggle Customer Personality Analysis** dataset (also known as the Marketing Campaign dataset). 
- **Sample Count:** 2,240 customers
- **Attributes:** 29 variables (demographics, spending across 6 categories, purchase channels, campaign outcomes, recency, and complaints).
- **Core Features Used:**
  - `ID`: Unique identifier
  - `Year_Birth` (converted to `Age`)
  - `Income`: Annual household income
  - `Education` & `Marital_Status`: Demographics
  - `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` (summed to create `Total_Spending` and scaled to `Spending_Score`)
  - `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumDealsPurchases` (summed to create `Purchase_Frequency`)
  - `Recency`: Days since last purchase
  - `Response`: Target classification (accepted the marketing campaign)

---

## ⚙️ 3. Methodology & Pipeline

### Phase 1: Data Collection (`src/data_loader.py`)
Fetches raw data directly from a public Git repository hosting the Kaggle CSV and validates column integrity.

### Phase 2: Data Cleaning & Feature Engineering (`src/data_cleaner.py`)
- Missing values in `Income` imputed using median income grouped by `Education` level.
- High income outliers (Incomes > $200,000) and age outliers (Birth Years < 1900) filtered out.
- Deterministic `Gender` mapping created based on ID to support requested demographic charts.
- Total Spending, Spending Score (1-100), and Purchase Frequency features engineered.

### Phase 3: Exploratory Data Analysis (`src/eda.py`)
Generates distribution histograms, categorical bar charts, product preference ratings, income-vs-spending scatter plots, and numerical correlation heatmaps.

### Phase 4 & 5: Customer Segmentation (`src/segmenter.py`)
Standardizes variables, plots the Elbow curve, runs K-Means, and maps clusters into 2D space using PCA (Principal Component Analysis) to produce four distinct customer profiles:
1. **Premium Customers**: High income, low kid count, highest spending (avg $1,586).
2. **Value-Seeking Customers**: Moderate-high income, moderate spending (avg $818), high store/deals purchases.
3. **Family/Loyal Customers**: Moderate income, low-moderate spending (avg $166), high kid counts, older age.
4. **Budget Customers**: Low income, lowest spending (avg $102), younger age.

### Phase 6: Machine Learning Enhancement (`src/ml_modeler.py`)
Trains and compares multiple algorithms using sklearn Preprocessor Pipelines:
- **Spend Prediction (Regression)**: XGBoost Regressor outperformed Decision Trees and Random Forests with an **$R^2$ score of 0.8583**.
- **Campaign Response (Classification)**: XGBoost Classifier achieved **88.17% accuracy** (F1-score of 0.4854, optimizing for class imbalance).

---

## 📈 4. Core Insights & Business Action Plans

- **Wines & Meats** are the primary revenue drivers, making up over 75% of store sales.
- **Children at Home** negatively correlates with spending. Families with kids spend less at this retailer.
- **Premium Segment Action Plan**: Implement exclusive loyalty programs, early-access events, and avoid spamming with minor discounts.
- **Value-Seeking Segment Action Plan**: Offer bundle deals ("Buy 3, get 1 free") since they are highly deal-sensitive.
- **Family Segment Action Plan**: Promote household essentials, fruits, and sweets via weekend discount campaigns.
- **Budget Segment Action Plan**: Target with clearance events and low-price product categories to capture marginal revenue.

---

## 🖥️ 5. Running the Interactive Dashboard

To start the interactive dashboard:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (optional, models are pre-trained)
python src/data_loader.py
python src/data_cleaner.py
python src/eda.py
python src/segmenter.py
python src/ml_modeler.py

# Launch the Streamlit dashboard
streamlit run app.py
```

Open `http://localhost:8501` in your browser. The dashboard contains:
- **Demographic Charts**: Interactive histograms and scatter plots.
- **PCA 2D Cluster Visualizer**: Interact with the clustering partition boundary.
- **Predictive Simulator**: Input demographic and transaction values to see predicted customer spending, segment mapping, and campaign responsiveness on the fly!
