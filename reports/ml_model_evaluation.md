# Machine Learning Models Evaluation Report

## Task A: Spending Prediction (Regression)
Target: `Total_Spending` (Sum of Wines, Fruits, Meats, Fish, Sweets, and Gold spending)

| Model | R2 Score | RMSE | MAE |
| :--- | :--- | :--- | :--- |
| Decision Tree Regressor | 0.7588 | $306.69 | $164.42 |
| Random Forest Regressor | 0.8497 | $242.09 | $124.07 |
| XGBoost Regressor | 0.8583 | $235.10 | $125.34 |

*Best Regression Model: **XGBoost Regressor** saved to `models/spend_predictor.pkl`.*

## Task B: Campaign Response Prediction (Classification)
Target: `Response` (Whether customer accepted the campaign offer: 1 = Yes, 0 = No)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.8661 | 0.6400 | 0.2388 | 0.3478 |
| Decision Tree Classifier | 0.8571 | 0.5484 | 0.2537 | 0.3469 |
| Random Forest Classifier | 0.8705 | 0.6800 | 0.2537 | 0.3696 |
| XGBoost Classifier | 0.8817 | 0.6944 | 0.3731 | 0.4854 |

*Best Classification Model: **XGBoost Classifier** saved to `models/response_model.pkl`.*

### Confusion Matrix for Best Model (XGBoost Classifier)
```text

               Predicted Negative (0)    Predicted Positive (1)
Actual Negative (0)      370                       11
Actual Positive (1)      42                        25
```
