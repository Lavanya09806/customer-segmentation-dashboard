import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

# Check for XGBoost availability
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
    print("XGBoost is available and will be included in the models.")
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost is not installed. Using Scikit-Learn classifiers and regressors only.")

def run_ml_pipeline():
    segmented_path = os.path.join("data", "processed", "segmented_customers.csv")
    models_dir = "models"
    reports_dir = "reports"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    if not os.path.exists(segmented_path):
        raise FileNotFoundError(f"Segmented data file not found at {segmented_path}. Run segmenter.py first.")
        
    print(f"Loading segmented data from: {segmented_path}")
    df = pd.read_csv(segmented_path)
    
    # ---------------- Preprocessing Definition ----------------
    # Categorical features to encode
    categorical_features = ['Gender', 'Education', 'Marital_Status']
    # Numeric features
    numeric_features = ['Age', 'Income', 'Children_Count', 'Household_Size', 'Recency', 'Enrollment_Days', 
                        'NumWebVisitsMonth', 'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumDealsPurchases']
    
    # Preprocessor pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # Report logging metrics
    ml_report_lines = []
    ml_report_lines.append("# Machine Learning Models Evaluation Report\n")
    
    # =========================================================================
    # Task A: Spend Prediction (Regression)
    # =========================================================================
    print("\n--- Running Task A: Spending Prediction (Regression) ---")
    
    # We predict 'Total_Spending'
    X_reg = df[numeric_features + categorical_features]
    y_reg = df['Total_Spending']
    
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    
    # Define models
    reg_models = {
        'Decision Tree Regressor': DecisionTreeRegressor(max_depth=10, random_state=42),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    if XGBOOST_AVAILABLE:
        reg_models['XGBoost Regressor'] = XGBRegressor(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42)
        
    best_reg_r2 = -float('inf')
    best_reg_pipeline = None
    best_reg_name = ""
    reg_results = {}
    
    ml_report_lines.append("## Task A: Spending Prediction (Regression)")
    ml_report_lines.append("Target: `Total_Spending` (Sum of Wines, Fruits, Meats, Fish, Sweets, and Gold spending)\n")
    ml_report_lines.append("| Model | R2 Score | RMSE | MAE |")
    ml_report_lines.append("| :--- | :--- | :--- | :--- |")
    
    for name, model in reg_models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', model)])
        pipeline.fit(X_train_reg, y_train_reg)
        
        preds = pipeline.predict(X_test_reg)
        r2 = r2_score(y_test_reg, preds)
        rmse = np.sqrt(mean_squared_error(y_test_reg, preds))
        mae = mean_absolute_error(y_test_reg, preds)
        
        reg_results[name] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
        print(f"{name} Results -> R2: {r2:.4f} | RMSE: {rmse:.2f} | MAE: {mae:.2f}")
        
        ml_report_lines.append(f"| {name} | {r2:.4f} | ${rmse:.2f} | ${mae:.2f} |")
        
        if r2 > best_reg_r2:
            best_reg_r2 = r2
            best_reg_pipeline = pipeline
            best_reg_name = name
            
    # Save the best regressor
    spend_model_path = os.path.join(models_dir, "spend_predictor.pkl")
    joblib.dump(best_reg_pipeline, spend_model_path)
    print(f"Saved best regression model ({best_reg_name}) to {spend_model_path}")
    ml_report_lines.append(f"\n*Best Regression Model: **{best_reg_name}** saved to `models/spend_predictor.pkl`.*\n")
    
    # =========================================================================
    # Task B: Campaign Response (Classification)
    # =========================================================================
    print("\n--- Running Task B: Campaign Response Prediction (Classification) ---")
    
    # Target is 'Response'
    # We include 'Total_Spending' and 'Spending_Score' as features for classification
    clf_numeric_features = numeric_features + ['Total_Spending', 'Spending_Score']
    clf_preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), clf_numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    X_clf = df[clf_numeric_features + categorical_features]
    y_clf = df['Response']
    
    # Use stratified split because campaign response is usually imbalanced
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    
    clf_models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree Classifier': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest Classifier': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    }
    if XGBOOST_AVAILABLE:
        clf_models['XGBoost Classifier'] = XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, use_label_encoder=False, 
            eval_metric='logloss', random_state=42
        )
        
    best_clf_f1 = -float('inf')
    best_clf_pipeline = None
    best_clf_name = ""
    clf_results = {}
    
    ml_report_lines.append("## Task B: Campaign Response Prediction (Classification)")
    ml_report_lines.append("Target: `Response` (Whether customer accepted the campaign offer: 1 = Yes, 0 = No)\n")
    ml_report_lines.append("| Model | Accuracy | Precision | Recall | F1-Score |")
    ml_report_lines.append("| :--- | :--- | :--- | :--- | :--- |")
    
    for name, model in clf_models.items():
        pipeline = Pipeline(steps=[('preprocessor', clf_preprocessor), ('classifier', model)])
        pipeline.fit(X_train_clf, y_train_clf)
        
        preds = pipeline.predict(X_test_clf)
        acc = accuracy_score(y_test_clf, preds)
        prec = precision_score(y_test_clf, preds, zero_division=0)
        rec = recall_score(y_test_clf, preds, zero_division=0)
        f1 = f1_score(y_test_clf, preds, zero_division=0)
        cm = confusion_matrix(y_test_clf, preds)
        
        clf_results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'CM': cm}
        print(f"{name} Results -> Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
        
        ml_report_lines.append(f"| {name} | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} |")
        
        # We optimize for F1 score due to class imbalance
        if f1 > best_clf_f1:
            best_clf_f1 = f1
            best_clf_pipeline = pipeline
            best_clf_name = name
            
    # Save the best classifier
    response_model_path = os.path.join(models_dir, "response_model.pkl")
    joblib.dump(best_clf_pipeline, response_model_path)
    print(f"Saved best classification model ({best_clf_name}) to {response_model_path}")
    ml_report_lines.append(f"\n*Best Classification Model: **{best_clf_name}** saved to `models/response_model.pkl`.*\n")
    
    # Write confusion matrix details for the best classifier
    best_cm = clf_results[best_clf_name]['CM']
    ml_report_lines.append(f"### Confusion Matrix for Best Model ({best_clf_name})")
    ml_report_lines.append(f"```text\n")
    ml_report_lines.append(f"               Predicted Negative (0)    Predicted Positive (1)")
    ml_report_lines.append(f"Actual Negative (0)      {best_cm[0][0]:<25} {best_cm[0][1]}")
    ml_report_lines.append(f"Actual Positive (1)      {best_cm[1][0]:<25} {best_cm[1][1]}")
    ml_report_lines.append(f"```\n")
    
    # Save report
    report_path = os.path.join(reports_dir, "ml_model_evaluation.md")
    with open(report_path, "w") as f:
        f.write("\n".join(ml_report_lines))
    print(f"ML evaluation report saved to: {report_path}")

if __name__ == "__main__":
    run_ml_pipeline()
