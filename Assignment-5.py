import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import sys

# ==========================================
# Task 1: Data Understanding
# ==========================================
print("--- TASK 1: DATA UNDERSTANDING ---\n")

# 1. Load the dataset using Pandas
try:
    df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition-selected-columns.csv')
except FileNotFoundError:
    print("Error: The dataset file was not found.")
    print("Please ensure 'WA_Fn-UseC_-HR-Employee-Attrition-selected-columns.csv' is in the same directory as this script.")
    sys.exit()

# 2. Display the first five records
print("First 5 records of the dataset:")
print(df.head().to_string())

# 3. Identify Numerical features, Categorical features, and Target variable
target_variable = 'Attrition'
numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = df.select_dtypes(include=['object']).columns.tolist()

if target_variable in categorical_features:
    categorical_features.remove(target_variable)

print(f"\nTarget Variable: {target_variable}")
print(f"Numerical Features ({len(numerical_features)}): {numerical_features}")
print(f"Categorical Features ({len(categorical_features)}): {categorical_features}")

# 4. Display dataset information and summary statistics
print("\nDataset Information:")
df.info() # .info() prints to the console directly by default

print("\nSummary Statistics:")
print(df.describe().to_string())

# ==========================================
# Task 2: Data Preprocessing
# ==========================================
print("\n--- TASK 2: DATA PREPROCESSING ---\n")

# 1. Check for missing values
missing_values = df.isnull().sum().sum()
print(f"Total missing values in dataset: {missing_values}")

# 2. Remove unnecessary columns (if any)
# Removing zero-variance columns (where all rows have the same value) 
cols_to_drop = [col for col in df.columns if df[col].nunique() == 1]

if 'EmployeeNumber' in df.columns: 
    cols_to_drop.append('EmployeeNumber')
    
df = df.drop(columns=cols_to_drop, errors='ignore')
print(f"Removed unnecessary columns: {cols_to_drop}")

# 3. Encode categorical variables
# Label Encode the Target Variable
le = LabelEncoder()
if target_variable in df.columns:
    df[target_variable] = le.fit_transform(df[target_variable]) # 'Yes' -> 1, 'No' -> 0
else:
    print(f"Warning: Target variable '{target_variable}' not found in the columns.")

# One-Hot Encode remaining categorical features
df = pd.get_dummies(df, drop_first=True)
print("Categorical variables encoded successfully.")

# 4. Split the dataset into 80% training and 20% testing
X = df.drop(columns=[target_variable], errors='ignore')
y = df[target_variable]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print(f"Dataset split: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples.")

# ==========================================
# Task 3: Model Development
# ==========================================
print("\n--- TASK 3: MODEL DEVELOPMENT ---\n")

# Model 1: Decision Tree Classifier
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_predictions = dt_model.predict(X_test)
print("Decision Tree Classifier trained.")

# Model 2: Random Forest Classifier (100 estimators)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
print("Random Forest Classifier trained.") 

# ==========================================
# Task 4: Model Evaluation and Comparison
# ==========================================
print("\n--- TASK 4: MODEL EVALUATION & COMPARISON ---\n")

def evaluate_model(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    # Using zero_division=0 to prevent warnings if a model predicts only one class
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"{model_name} Metrics:")
    print(f"  Accuracy:  {acc:.4f}") 
    print(f"  Precision: {prec:.4f}") 
    print(f"  Recall:    {rec:.4f}") 
    print(f"  F1-Score:  {f1:.4f}\n") 
    return acc, prec, rec, f1

dt_metrics = evaluate_model(y_test, dt_predictions, "Decision Tree")
rf_metrics = evaluate_model(y_test, rf_predictions, "Random Forest")

# Confusion Matrix for both models
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(confusion_matrix(y_test, dt_predictions), annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Decision Tree - Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

sns.heatmap(confusion_matrix(y_test, rf_predictions), annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('Random Forest - Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')
plt.tight_layout()
plt.show()

# Feature Importance plot for the Random Forest model
importances = rf_model.feature_importances_
feature_names = X.columns
rf_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
rf_importances.plot(kind='bar')
plt.title('Top 10 Feature Importances - Random Forest')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 3-4 observations comparing the performance
print("--- OBSERVATIONS ---")
print("1. The Random Forest model generally achieves a higher overall accuracy compared to the Decision Tree model by reducing variance and preventing overfitting.")
print("2. When analyzing the confusion matrices, Random Forest typically yields fewer False Positives and False Negatives, demonstrating better generalization on the unseen test data.")
print("3. Decision Trees are highly sensitive to the specific data they are trained on, which often results in a lower F1-Score when tested, whereas the ensemble approach of Random Forest stabilizes these metrics.")