import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

def load_data():
    segmented_path = os.path.join("data", "processed", "segmented_customers.csv")
    if not os.path.exists(segmented_path):
        st.error(f"Segmented data file not found at {segmented_path}. Please run the pipeline scripts first.")
        st.stop()
    return pd.read_csv(segmented_path)

def load_models():
    try:
        scaler = joblib.load(os.path.join("models", "scaler.pkl"))
        kmeans = joblib.load(os.path.join("models", "kmeans_model.pkl"))
        spend_predictor = joblib.load(os.path.join("models", "spend_predictor.pkl"))
        response_model = joblib.load(os.path.join("models", "response_model.pkl"))
        return scaler, kmeans, spend_predictor, response_model
    except Exception as e:
        st.error(f"Error loading models from the 'models/' directory: {e}. Ensure you run segmenter.py and ml_modeler.py.")
        st.stop()

def run_dashboard():
    # Page config
    st.set_page_config(
        page_title="Customer Segmentation & Behavior Analytics",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS for modern styling
    st.markdown("""
        <style>
        .main {
            background-color: #f8f9fa;
        }
        .stMetric {
            background-color: rgba(128, 128, 128, 0.08) !important;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
            border: 1px solid rgba(128, 128, 128, 0.2) !important;
        }
        .reportview-container .main .block-container {
            padding-top: 2rem;
        }
        h1, h2, h3 {
            color: #212529;
            font-family: 'Inter', sans-serif;
        }
        div[data-testid="stSidebar"] {
            background-color: #1e293b;
            color: white;
        }
        div[data-testid="stSidebar"] .stMarkdown p {
            color: #cbd5e1;
        }
        </style>
    """, unsafe_allow_html=True)

    # Load Data and Models
    df = load_data()
    scaler, kmeans, spend_predictor, response_model = load_models()

    # Sidebar Header
    st.sidebar.markdown("<h2 style='color: white; margin-bottom: 0px;'>📊 Analytics Filter</h2>", unsafe_allow_html=True)
    st.sidebar.markdown("<p style='font-size: 0.85em; color: #94a3b8;'>Slice the customer database</p>", unsafe_allow_html=True)
    st.sidebar.markdown("---")

    # Filters
    # 1. Gender Filter
    gender_list = ["All"] + list(df['Gender'].unique())
    selected_gender = st.sidebar.selectbox("Gender", gender_list)

    # 2. Segment Filter
    segment_list = ["All"] + list(df['Cluster_Name'].unique())
    selected_segment = st.sidebar.selectbox("Customer Segment", segment_list)

    # 3. Age Slider
    min_age, max_age = int(df['Age'].min()), int(df['Age'].max())
    age_range = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))

    # 4. Income Slider
    min_inc, max_inc = float(df['Income'].min()), float(df['Income'].max())
    income_range = st.sidebar.slider("Income Range ($)", min_inc, max_inc, (min_inc, max_inc), format="$%.0f")

    # Filter dataset
    filtered_df = df.copy()
    if selected_gender != "All":
        filtered_df = filtered_df[filtered_df['Gender'] == selected_gender]
    if selected_segment != "All":
        filtered_df = filtered_df[filtered_df['Cluster_Name'] == selected_segment]
    filtered_df = filtered_df[(filtered_df['Age'] >= age_range[0]) & (filtered_df['Age'] <= age_range[1])]
    filtered_df = filtered_df[(filtered_df['Income'] >= income_range[0]) & (filtered_df['Income'] <= income_range[1])]

    # Main dashboard header
    st.markdown("<h1 style='text-align: center; color: #0f172a;'>Customer Segmentation & Behavior Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #64748b;'>An end-to-end Data Analytics & ML project for targeted business marketing</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ---------------- Phase 7: KPI Cards ----------------
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    
    total_revenue = filtered_df['Total_Spending'].sum()
    avg_spending = filtered_df['Total_Spending'].mean()
    avg_income = filtered_df['Income'].mean()
    total_customers = len(filtered_df)
    unique_segments = filtered_df['Cluster_Name'].nunique()

    kpi1.metric(label="Total Customers", value=f"{total_customers:,}")
    kpi2.metric(label="Average Annual Income", value=f"${avg_income:,.0f}" if not np.isnan(avg_income) else "$0")
    kpi3.metric(label="Average Spending Score", value=f"{filtered_df['Spending_Score'].mean():.1f}" if total_customers > 0 else "0.0")
    kpi4.metric(label="Total Store Revenue", value=f"${total_revenue:,.0f}" if not np.isnan(total_revenue) else "$0")
    kpi5.metric(label="Active Segments", value=f"{unique_segments}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Dashboard Tabs
    tab1, tab2, tab3 = st.tabs(["📈 Customer Behavior & EDA", "🎯 Customer Segmentation", "🤖 ML Predictive Playground"])

    # ==========================================
    # Tab 1: EDA & Customer Behavior
    # ==========================================
    with tab1:
        st.markdown("### 🔍 Customer Demographics & Purchasing Patterns")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution by Gender
            fig_age = px.histogram(
                filtered_df, x="Age", color="Gender", marginal="box",
                title="Age Distribution of Customers",
                labels={"Age": "Age (Years)", "count": "Number of Customers"},
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_age.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_age, use_container_width=True)
            
        with col2:
            # Income Distribution
            fig_inc = px.histogram(
                filtered_df, x="Income", title="Income Distribution of Customers",
                labels={"Income": "Annual Income ($)", "count": "Number of Customers"},
                color_discrete_sequence=["#10b981"]
            )
            fig_inc.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_inc, use_container_width=True)

        col3, col4 = st.columns(2)
        
        with col3:
            # Product categories spending average
            spending_cols = {
                'MntWines': 'Wines',
                'MntFruits': 'Fruits',
                'MntMeatProducts': 'Meat',
                'MntFishProducts': 'Fish',
                'MntSweetProducts': 'Sweets',
                'MntGoldProds': 'Gold'
            }
            avg_spend_dict = filtered_df[list(spending_cols.keys())].mean().to_dict()
            avg_spend_df = pd.DataFrame({
                'Product': [spending_cols[k] for k in avg_spend_dict.keys()],
                'Average Spend ($)': list(avg_spend_dict.values())
            }).sort_values(by='Average Spend ($)', ascending=True)
            
            fig_prod = px.bar(
                avg_spend_df, x='Average Spend ($)', y='Product', orientation='h',
                title="Product Preference (Average Spending)",
                color='Average Spend ($)', color_continuous_scale='Viridis'
            )
            fig_prod.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_prod, use_container_width=True)
            
        with col4:
            # Income vs Spending Scatter
            fig_scatter = px.scatter(
                filtered_df, x="Income", y="Total_Spending", color="Cluster_Name",
                title="Spending Power: Annual Income vs Total Spending",
                labels={"Income": "Annual Income ($)", "Total_Spending": "Total Spending ($)"},
                color_discrete_sequence=px.colors.qualitative.Set1,
                opacity=0.7
            )
            fig_scatter.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_scatter, use_container_width=True)

    # ==========================================
    # Tab 2: Customer Segmentation
    # ==========================================
    with tab2:
        st.markdown("### 🎯 K-Means Customer Clustering Insights")
        
        col_cluster1, col_cluster2 = st.columns([2, 1])
        
        with col_cluster1:
            # Interactive 2D PCA Cluster Chart
            fig_pca = px.scatter(
                filtered_df, x="PCA1", y="PCA2", color="Cluster_Name",
                symbol="Cluster_Name",
                title="Customer Segments Visualized via 2D PCA Projection",
                labels={"PCA1": "Principal Component 1", "PCA2": "Principal Component 2"},
                color_discrete_sequence=px.colors.qualitative.Set1,
                hover_data=["Age", "Income", "Total_Spending", "Spending_Score"]
            )
            fig_pca.update_traces(marker=dict(size=8, line=dict(width=1, color='DarkSlateGrey')))
            fig_pca.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend_title="Segment")
            st.plotly_chart(fig_pca, use_container_width=True)
            
        with col_cluster2:
            st.markdown("#### Segment Revenue Contribution")
            # Pie chart of Revenue share
            rev_share = filtered_df.groupby('Cluster_Name')['Total_Spending'].sum().reset_index()
            fig_pie = px.pie(
                rev_share, values='Total_Spending', names='Cluster_Name',
                color_discrete_sequence=px.colors.qualitative.Set1
            )
            fig_pie.update_layout(legend_title="Segment", margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_pie, use_container_width=True)
            
        # Segment Profiling details
        st.markdown("#### Segment Profiles Comparison Table")
        profile_metrics = df.groupby('Cluster_Name').agg(
            Size=('ID', 'count'),
            Avg_Age=('Age', 'mean'),
            Avg_Income=('Income', 'mean'),
            Avg_Spending=('Total_Spending', 'mean'),
            Avg_Purchases=('Purchase_Frequency', 'mean'),
            Avg_Kids=('Children_Count', 'mean')
        ).round(1).reset_index()
        
        # Rename for clean look
        profile_metrics.columns = ["Segment Name", "Customer Volume", "Avg Age", "Avg Income ($)", "Avg Spending ($)", "Avg Purchase Freq", "Avg Kids/Teens"]
        st.dataframe(profile_metrics.style.background_gradient(cmap='Blues', subset=["Avg Income ($)", "Avg Spending ($)"]))

    # ==========================================
    # Tab 3: ML Predictive Playground
    # ==========================================
    with tab3:
        st.markdown("### 🤖 Business Simulator & Customer Value Predictor")
        st.markdown("Enter details for a prospective or active customer below to determine their **predicted lifetime value (spending)**, **segment classification**, and **campaign response propensity**.")
        st.write("")
        
        # Dynamic inputs
        col_in1, col_in2, col_in3 = st.columns(3)
        
        with col_in1:
            in_age = st.number_input("Age (Years)", min_value=18, max_value=100, value=45, step=1)
            in_gender = st.selectbox("Gender", ["Male", "Female"])
            in_edu = st.selectbox("Education Level", ["Graduation", "PhD", "Master", "2n Cycle", "Basic"])
            in_marital = st.selectbox("Marital Status", ["Married", "Together", "Single", "Divorced", "Widow"])
            
        with col_in2:
            in_income = st.number_input("Annual Income ($)", min_value=1000, max_value=200000, value=55000, step=1000)
            in_kids = st.slider("Children at Home (Kidhome)", 0, 3, 0)
            in_teens = st.slider("Teenagers at Home (Teenhome)", 0, 3, 1)
            in_recency = st.slider("Days Since Last Purchase (Recency)", 0, 150, 20)
            
        with col_in3:
            in_store = st.slider("Store Purchases (NumStorePurchases)", 0, 20, 5)
            in_web = st.slider("Web Purchases (NumWebPurchases)", 0, 20, 3)
            in_catalog = st.slider("Catalog Purchases (NumCatalogPurchases)", 0, 20, 1)
            in_deals = st.slider("Deals Purchases (NumDealsPurchases)", 0, 20, 1)
            in_web_visits = st.slider("Web Visits last month (NumWebVisitsMonth)", 0, 20, 4)

        if st.button("🔥 Run Simulation & Predict Value"):
            # Compute engineered fields
            children_count = in_kids + in_teens
            # Partner count: married/together = 1, single/divorced/widow = 0
            partner = 1 if in_marital in ["Married", "Together"] else 0
            household_size = 1 + partner + children_count
            purchase_frequency = in_store + in_web + in_catalog + in_deals
            enrollment_days = 600  # Median enrollment days from historical dataset
            
            # 1. Create raw input DataFrame matching regressor structure
            # Regressor Features: ['Age', 'Income', 'Children_Count', 'Household_Size', 'Recency', 'Enrollment_Days', 
            #                      'NumWebVisitsMonth', 'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumDealsPurchases'] + categoricals
            input_df = pd.DataFrame({
                'Age': [in_age],
                'Income': [in_income],
                'Children_Count': [children_count],
                'Household_Size': [household_size],
                'Recency': [in_recency],
                'Enrollment_Days': [enrollment_days],
                'NumWebVisitsMonth': [in_web_visits],
                'NumWebPurchases': [in_web],
                'NumCatalogPurchases': [in_catalog],
                'NumStorePurchases': [in_store],
                'NumDealsPurchases': [in_deals],
                'Gender': [in_gender],
                'Education': [in_edu],
                'Marital_Status': [in_marital]
            })
            
            # Predict Spending
            pred_spend = spend_predictor.predict(input_df)[0]
            pred_spend = max(0.0, float(pred_spend))  # Cannot spend negative
            
            # Determine Spending Score (based on historical dataset bounds)
            hist_min_spend = df['Total_Spending'].min()
            hist_max_spend = df['Total_Spending'].max()
            pred_spend_score = 1 + 99 * (pred_spend - hist_min_spend) / (hist_max_spend - hist_min_spend)
            pred_spend_score = min(100.0, max(1.0, float(pred_spend_score)))
            
            # 2. Predict Customer Segment
            # Cluster Features: ["Income", "Total_Spending", "Spending_Score", "Purchase_Frequency", "Age"]
            cluster_input = pd.DataFrame({
                'Income': [in_income],
                'Total_Spending': [pred_spend],
                'Spending_Score': [pred_spend_score],
                'Purchase_Frequency': [purchase_frequency],
                'Age': [in_age]
            })
            # Standardize and Predict cluster
            cluster_input_scaled = scaler.transform(cluster_input)
            pred_cluster_id = kmeans.predict(cluster_input_scaled)[0]
            
            # Map back to Name
            # Retrieve name mapping from segmenter output. Let's rebuild it based on historical centers:
            hist_summary = df.groupby('Cluster_ID')['Total_Spending'].mean().sort_values().index.tolist()
            profile_names = {
                hist_summary[0]: "Budget Customers",
                hist_summary[1]: "Family/Loyal Customers",
                hist_summary[2]: "Value-Seeking Customers",
                hist_summary[3]: "Premium Customers"
            }
            pred_cluster_name = profile_names[pred_cluster_id]
            
            # 3. Predict Campaign Response Propensity
            # Classifier Features: clf_numeric_features (including Total_Spending, Spending_Score) + categoricals
            clf_input_df = input_df.copy()
            clf_input_df['Total_Spending'] = pred_spend
            clf_input_df['Spending_Score'] = pred_spend_score
            
            pred_response_proba = response_model.predict_proba(clf_input_df)[0][1]
            pred_response_label = 1 if pred_response_proba >= 0.5 else 0
            
            # Render Results
            st.markdown("---")
            st.markdown("<h3 style='text-align: center;'>🎯 Simulation Results</h3>", unsafe_allow_html=True)
            
            res_col1, res_col2, res_col3 = st.columns(3)
            
            # Segment mapping
            segment_colors = {
                "Premium Customers": "#ef4444",      # Red
                "Value-Seeking Customers": "#3b82f6", # Blue
                "Family/Loyal Customers": "#f59e0b",  # Amber
                "Budget Customers": "#10b981"         # Green
            }
            seg_col = segment_colors.get(pred_cluster_name, "#212529")
            
            with res_col1:
                st.markdown(f"""
                    <div style='background-color: white; border: 1px solid #e2e8f0; padding: 20px; border-radius: 10px; text-align: center;'>
                        <p style='color: #64748b; font-size: 0.9em; margin-bottom: 5px; font-weight: bold;'>CLASSIFIED SEGMENT</p>
                        <h2 style='color: {seg_col}; margin: 0px;'>{pred_cluster_name}</h2>
                        <p style='font-size: 0.85em; color: #94a3b8; margin-top: 5px;'>Cluster ID: {pred_cluster_id}</p>
                    </div>
                """, unsafe_allow_html=True)
                
            with res_col2:
                st.markdown(f"""
                    <div style='background-color: white; border: 1px solid #e2e8f0; padding: 20px; border-radius: 10px; text-align: center;'>
                        <p style='color: #64748b; font-size: 0.9em; margin-bottom: 5px; font-weight: bold;'>PREDICTED TOTAL SPENDING</p>
                        <h2 style='color: #0f172a; margin: 0px;'>${pred_spend:,.2f}</h2>
                        <p style='font-size: 0.85em; color: #94a3b8; margin-top: 5px;'>Spending Score: {pred_spend_score:.1f} / 100</p>
                    </div>
                """, unsafe_allow_html=True)
                
            with res_col3:
                resp_text = "RESPONSIVE" if pred_response_label == 1 else "NON-RESPONSIVE"
                resp_col = "#10b981" if pred_response_label == 1 else "#64748b"
                st.markdown(f"""
                    <div style='background-color: white; border: 1px solid #e2e8f0; padding: 20px; border-radius: 10px; text-align: center;'>
                        <p style='color: #64748b; font-size: 0.9em; margin-bottom: 5px; font-weight: bold;'>CAMPAIGN RESPONSE RISK</p>
                        <h2 style='color: {resp_col}; margin: 0px;'>{resp_text}</h2>
                        <p style='font-size: 0.85em; color: #94a3b8; margin-top: 5px;'>Propensity: {pred_response_proba * 100:.1f}% probability</p>
                    </div>
                """, unsafe_allow_html=True)
                
            # Actions and Marketing Recommendations
            st.write("")
            st.markdown("#### 💡 Tailored Action Plan & Next Steps")
            
            if pred_cluster_name == "Premium Customers":
                st.info("**Exclusivity Marketing Recommended:** This is a high-income, high-spending individual. Offer them premium status, direct customer support channel, and early access to vintage wines and high-grade meat shipments. Do not clutter their inbox with minor discount campaigns; focus on exclusive value.")
            elif pred_cluster_name == "Value-Seeking Customers":
                st.info("**Bundle/Deals Promotion Recommended:** This customer spends well but has moderate-high deal sensitivity. Offer bundle sales, e.g. Buy 3 wines get 1 meat free. Send them targeted web promotions as they are highly likely to convert on structured deals.")
            elif pred_cluster_name == "Family/Loyal Customers":
                st.warning("**Family Loyalty Program Recommended:** This is a customer with a larger household and moderate budget. Target them with coupon packs for sweets/fruits, back-to-school essentials, and stable loyalty rewards points to maintain their retention.")
            else:
                st.success("**Value Clearance & Budget Campaigns:** This customer has low spending and low income. Focus on flash sales, clearance communication, and low-threshold purchase discounts to capture marginal sales without spending high customer acquisition cost.")

if __name__ == "__main__":
    run_dashboard()
