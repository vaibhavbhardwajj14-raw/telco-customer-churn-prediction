# Telco Customer Churn Prediction

## Project Overview
This project uses Machine Learning to predict whether a telecommunications customer is likely to leave the company (churn).

The objective is to identify customers at risk of churning and help businesses make better customer retention decisions.

## Dataset
- Dataset: IBM Telco Customer Churn
- Total Records: 7,043
- Total Columns: 21
- Target Variable: Churn
- No Churn: 5,174 (73.47%)
- Churn: 1,869 (26.53%)

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Imbalanced-learn
- Joblib

## Project Workflow
1. Data Inspection and Cleaning
2. Data Preprocessing
3. Exploratory Data Analysis
4. Logistic Regression
5. Random Forest Classification
6. Model Evaluation
7. ROC Curve and AUC Analysis
8. Threshold Tuning
9. Handling Imbalanced Data
10. Feature Engineering
11. Model Explainability using SHAP
12. Hyperparameter Tuning
13. Model Saving and Loading

## Machine Learning Models
- Logistic Regression
- Random Forest Classifier

## Model Evaluation

The hyperparameter-tuned Random Forest model achieved the following test results:

| Metric | No Churn | Churn |
|---|---:|---:|
| Precision | 0.90 | 0.52 |
| Recall | 0.75 | 0.76 |
| F1-score | 0.82 | 0.62 |

Overall Accuracy: 75%

The model was tuned using GridSearchCV and RandomizedSearchCV, with recall as the optimization metric.

## Handling Imbalanced Data
Two approaches were compared:

- Class Weights
- SMOTE

Class Weights achieved better churn recall and F1-score in this experiment.

## Feature Engineering
Three additional features were created:

- AverageMonthlySpend
- TenureGroup
- HighMonthlyCharges

## Model Explainability
SHAP was used to understand feature contributions to model predictions.

Important features included:
- Month-to-month Contract
- Tenure
- Fiber optic Internet Service
- TotalCharges
- OnlineSecurity

## SHAP Summary Plot

![SHAP Summary](shap_summary.png)

## SHAP Feature Importance

![SHAP Importance](shap_importance.png)

## ROC Curve

![ROC Curve](roc_curve.png)

## Random Forest Feature Importance

![Feature Importance](feature_importance.png)

## Model Optimization
Hyperparameter tuning identified the following parameters:

- n_estimators: 100
- max_depth: 10
- min_samples_split: 5

## Model Deployment Preparation
The trained preprocessing and classification pipeline was saved using Joblib.

Model file: `churn_model.pkl`

## Project Outputs
- ROC Curve
- Feature Importance Chart
- SHAP Summary Plot
- SHAP Feature Importance Plot
- Prediction Results CSV
- Trained ML Model

## Key Business Insight
Contract type, customer tenure, internet service, and billing-related features were important contributors to the model's churn predictions.

Businesses can use churn predictions to identify customers who may benefit from targeted retention strategies.

## Conclusion
This project demonstrates an end-to-end Machine Learning workflow, including data preparation, model development, evaluation, optimization, explainability, and model persistence.
