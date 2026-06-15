import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib

def perform_segmentation():
    processed_path = os.path.join("data", "processed", "cleaned_customers.csv")
    models_dir = "models"
    visuals_dir = "visuals"
    reports_dir = "reports"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(visuals_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Cleaned data file not found at {processed_path}. Run data_cleaner.py first.")
        
    print(f"Loading cleaned data from: {processed_path}")
    df = pd.read_csv(processed_path)
    
    # 1. Feature Selection for Clustering
    # We cluster on core demographics & purchasing power indicators
    cluster_features = ["Income", "Total_Spending", "Spending_Score", "Purchase_Frequency", "Age"]
    X = df[cluster_features]
    
    # 2. Data Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save scaler
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"Saved scaler to {scaler_path}")
    
    # 3. Elbow Method to find optimal K
    wcss = []
    k_range = range(1, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
        
    # Plot Elbow Curve
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, wcss, marker='o', linestyle='--', color='b')
    plt.title("Elbow Method for Optimal Clusters")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
    plt.xticks(k_range)
    plt.tight_layout()
    elbow_path = os.path.join(visuals_dir, "elbow_curve.png")
    plt.savefig(elbow_path, dpi=150)
    plt.close()
    print(f"Saved elbow curve chart to {elbow_path}")
    
    # 4. K-Means Training (k=4 is chosen based on standard analysis and business interpretability)
    optimal_k = 4
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['Cluster_ID'] = kmeans.fit_predict(X_scaled)
    
    # Save K-Means Model
    kmeans_path = os.path.join(models_dir, "kmeans_model.pkl")
    joblib.dump(kmeans, kmeans_path)
    print(f"Saved KMeans model to {kmeans_path}")
    
    # 5. PCA for 2D Visualization
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    df['PCA1'] = pca_coords[:, 0]
    df['PCA2'] = pca_coords[:, 1]
    
    # Profile Name mapping based on cluster characteristics:
    # We will analyze average values of Income, Total_Spending, and Kids to assign names.
    profiles = {}
    cluster_summary = df.groupby('Cluster_ID')[['Income', 'Total_Spending', 'Children_Count', 'Age']].mean()
    print("\nCluster Means:")
    print(cluster_summary)
    
    # Dynamically label clusters based on spending and income ranking
    sorted_by_spend = cluster_summary.sort_values(by='Total_Spending').index.tolist()
    # sorted_by_spend will order clusters from lowest spending to highest spending.
    # We assign labels:
    # Rank 0 (lowest): Budget Customers
    # Rank 1: Loyal / Family Customers (often higher children count or moderate spending)
    # Rank 2: Potential / Value Seekers (moderate-high spending, deals purchases)
    # Rank 3 (highest): Premium Customers
    
    profile_names = {
        sorted_by_spend[0]: "Budget Customers",
        sorted_by_spend[1]: "Family/Loyal Customers",
        sorted_by_spend[2]: "Value-Seeking Customers",
        sorted_by_spend[3]: "Premium Customers"
    }
    
    df['Cluster_Name'] = df['Cluster_ID'].map(profile_names)
    print("\nCluster Mappings:")
    for cid, name in profile_names.items():
        print(f"  Cluster {cid} -> {name}")
        
    # Plot PCA 2D Clusters
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df, x="PCA1", y="PCA2", hue="Cluster_Name", 
        palette="Set1", alpha=0.8, style="Cluster_Name"
    )
    plt.title("Customer Segments PCA 2D Projection")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Customer Segment")
    plt.tight_layout()
    pca_chart_path = os.path.join(visuals_dir, "cluster_pca_2d.png")
    plt.savefig(pca_chart_path, dpi=150)
    plt.close()
    print(f"Saved PCA 2D cluster plot to {pca_chart_path}")
    
    # 6. Save Segmented Dataset
    segmented_path = os.path.join("data", "processed", "segmented_customers.csv")
    df.to_csv(segmented_path, index=False)
    print(f"Segmented customer dataset saved to {segmented_path}")
    
    # 7. Generate Cluster Analysis Report
    report_path = os.path.join(reports_dir, "cluster_analysis.md")
    
    # Calculate profiles data
    profiling_rows = ""
    for cid in sorted(profile_names.keys()):
        name = profile_names[cid]
        c_df = df[df['Cluster_ID'] == cid]
        
        avg_inc = c_df['Income'].mean()
        avg_sp = c_df['Total_Spending'].mean()
        avg_freq = c_df['Purchase_Frequency'].mean()
        avg_age = c_df['Age'].mean()
        avg_kids = c_df['Children_Count'].mean()
        avg_rec = c_df['Recency'].mean()
        count = len(c_df)
        pct = (count / len(df)) * 100
        
        # Recommendations setup
        if name == "Premium Customers":
            marketing_strat = "Exclusivity campaigns, VIP invitations, early-access to new items."
            retention_strat = "Personalized relationship managers, direct feedback channels, high-value rewards."
            cross_upsell = "Upsell high-margin wines and premium meats; cross-sell catalog items."
        elif name == "Value-Seeking Customers":
            marketing_strat = "Highlight bundle deals, selective percentage discounts, seasonal promotions."
            retention_strat = "Targeted communications showing cost savings, reward points programs."
            cross_upsell = "Cross-sell Gold products; upsell to subscription models for delivery."
        elif name == "Family/Loyal Customers":
            marketing_strat = "Family-focused bundles, household essentials promotions, weekend sales."
            retention_strat = "Loyalty clubs with kid-friendly perks, stable pricing alerts."
            cross_upsell = "Cross-sell sweet treats and fruits; offer size-up options on meat products."
        else: # Budget Customers
            marketing_strat = "Flash sales, deep discounts, clear clearance communications."
            retention_strat = "Low-barrier reward programs, newsletters focusing on low-cost categories."
            cross_upsell = "Encourage minor add-ons during store visits, promote value-pack sizes."
            
        profiling_rows += f"""
### 1. **{name}** (Cluster {cid})
- **Customer Volume:** {count} ({pct:.1f}%)
- **Demographics:** Average Age {avg_age:.1f} | Average Kids {avg_kids:.2f}
- **Financial Metrics:** Avg Income: ${avg_inc:,.2f} | Avg Spending: ${avg_sp:,.2f} | Spending Score: {c_df['Spending_Score'].mean().round(1)}
- **Behavioral Metrics:** Avg Purchase Frequency: {avg_freq:.1f} purchases | Recency: {avg_rec:.1f} days since last purchase
- **Strategic Recommendations:**
  - *Marketing Strategy:* {marketing_strat}
  - *Retention Strategy:* {retention_strat}
  - *Upselling/Cross-Selling:* {cross_upsell}
  
---"""

    summary_table_rows = []
    for cid in sorted(profile_names.keys()):
        c_df = df[df['Cluster_ID'] == cid]
        avg_inc = c_df['Income'].mean()
        avg_sp = c_df['Total_Spending'].mean()
        avg_freq = c_df['Purchase_Frequency'].mean()
        avg_age = c_df['Age'].mean()
        avg_kids = c_df['Children_Count'].mean()
        pct = (len(c_df) / len(df)) * 100
        summary_table_rows.append(
            f"| {profile_names[cid]} | {len(c_df)} | {pct:.1f}% | ${avg_inc:,.2f} | ${avg_sp:,.2f} | {avg_freq:.1f} | {avg_age:.1f} | {avg_kids:.2f} |"
        )
    summary_table_str = "\n".join(summary_table_rows)

    report_content = f"""# Customer Segmentation and Profiling Report

This report analyzes the four distinct customer groups identified using K-Means Clustering (k=4) on standardized demographic and financial behavior attributes.

## Cluster Summary Table

| Segment Name | Count | Share | Avg Income | Avg Spending | Avg Frequency | Avg Age | Avg Kids |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{summary_table_str}

## Detailed Profiles & Action Plans
{profiling_rows}

*Clustering model saved at `models/kmeans_model.pkl`. PCA visualization available at `visuals/cluster_pca_2d.png`.*
"""
    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Cluster analysis report saved to: {report_path}")

if __name__ == "__main__":
    perform_segmentation()
