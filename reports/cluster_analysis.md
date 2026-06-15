# Customer Segmentation and Profiling Report

This report analyzes the four distinct customer groups identified using K-Means Clustering (k=4) on standardized demographic and financial behavior attributes.

## Cluster Summary Table

| Segment Name | Count | Share | Avg Income | Avg Spending | Avg Frequency | Avg Age | Avg Kids |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Value-Seeking Customers | 645 | 28.8% | $63,579.36 | $818.28 | 21.3 | 61.6 | 0.90 |
| Budget Customers | 709 | 31.7% | $32,075.49 | $102.70 | 8.0 | 48.0 | 1.11 |
| Premium Customers | 428 | 19.1% | $77,597.86 | $1,586.11 | 21.7 | 54.9 | 0.29 |
| Family/Loyal Customers | 455 | 20.3% | $42,309.76 | $166.14 | 9.9 | 67.2 | 1.39 |

## Detailed Profiles & Action Plans

### 1. **Value-Seeking Customers** (Cluster 0)
- **Customer Volume:** 645 (28.8%)
- **Demographics:** Average Age 61.6 | Average Kids 0.90
- **Financial Metrics:** Avg Income: $63,579.36 | Avg Spending: $818.28 | Spending Score: 33.0
- **Behavioral Metrics:** Avg Purchase Frequency: 21.3 purchases | Recency: 47.7 days since last purchase
- **Strategic Recommendations:**
  - *Marketing Strategy:* Highlight bundle deals, selective percentage discounts, seasonal promotions.
  - *Retention Strategy:* Targeted communications showing cost savings, reward points programs.
  - *Upselling/Cross-Selling:* Cross-sell Gold products; upsell to subscription models for delivery.
  
---
### 1. **Budget Customers** (Cluster 1)
- **Customer Volume:** 709 (31.7%)
- **Demographics:** Average Age 48.0 | Average Kids 1.11
- **Financial Metrics:** Avg Income: $32,075.49 | Avg Spending: $102.70 | Spending Score: 4.8
- **Behavioral Metrics:** Avg Purchase Frequency: 8.0 purchases | Recency: 48.0 days since last purchase
- **Strategic Recommendations:**
  - *Marketing Strategy:* Flash sales, deep discounts, clear clearance communications.
  - *Retention Strategy:* Low-barrier reward programs, newsletters focusing on low-cost categories.
  - *Upselling/Cross-Selling:* Encourage minor add-ons during store visits, promote value-pack sizes.
  
---
### 1. **Premium Customers** (Cluster 2)
- **Customer Volume:** 428 (19.1%)
- **Demographics:** Average Age 54.9 | Average Kids 0.29
- **Financial Metrics:** Avg Income: $77,597.86 | Avg Spending: $1,586.11 | Spending Score: 63.1
- **Behavioral Metrics:** Avg Purchase Frequency: 21.7 purchases | Recency: 51.2 days since last purchase
- **Strategic Recommendations:**
  - *Marketing Strategy:* Exclusivity campaigns, VIP invitations, early-access to new items.
  - *Retention Strategy:* Personalized relationship managers, direct feedback channels, high-value rewards.
  - *Upselling/Cross-Selling:* Upsell high-margin wines and premium meats; cross-sell catalog items.
  
---
### 1. **Family/Loyal Customers** (Cluster 3)
- **Customer Volume:** 455 (20.3%)
- **Demographics:** Average Age 67.2 | Average Kids 1.39
- **Financial Metrics:** Avg Income: $42,309.76 | Avg Spending: $166.14 | Spending Score: 7.3
- **Behavioral Metrics:** Avg Purchase Frequency: 9.9 purchases | Recency: 50.9 days since last purchase
- **Strategic Recommendations:**
  - *Marketing Strategy:* Family-focused bundles, household essentials promotions, weekend sales.
  - *Retention Strategy:* Loyalty clubs with kid-friendly perks, stable pricing alerts.
  - *Upselling/Cross-Selling:* Cross-sell sweet treats and fruits; offer size-up options on meat products.
  
---

*Clustering model saved at `models/kmeans_model.pkl`. PCA visualization available at `visuals/cluster_pca_2d.png`.*
