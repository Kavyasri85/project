import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')
data = {
    "Income": [55000, 42000, 68000, 72000, 39000, 52000, 61000, 47000, 83000, 38000, 66000, 44000, 59000, 73000, 40000],
    "Total_Debt": [15000, 18000, 12000, 10000, 25000, 16000, 9000, 20000, 5000, 21000, 8000, 19000, 11000, 6000, 22000],
    "Credit_History_Length": [36, 24, 48, 60, 18, 30, 36, 20, 72, 15, 42, 25, 33, 60, 19],
    "Number_of_Late_Payments": [1, 3, 0, 0, 5, 2, 1, 4, 0, 6, 1, 3, 1, 0, 5],
    "Max_Credit_Utilization": [0.45, 0.75, 0.30, 0.25, 0.85, 0.60, 0.40, 0.70, 0.15, 0.90, 0.35, 0.65, 0.50, 0.20, 0.80],
    "Number_of_Open_Loans": [3, 5, 2, 2, 6, 4, 3, 5, 1, 6, 2, 5, 3, 2, 5],
    "Loan_Amount": [10000, 12000, 8000, 5000, 15000, 10000, 7000, 13000, 3000, 14000, 6000, 11000, 9000, 4000, 12000],
    "Age": [29, 40, 35, 31, 45, 33, 28, 38, 41, 50, 34, 37, 30, 39, 42],
    "Gender": ["Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female", "Male"],
    "Marital_Status": ["Single", "Married", "Single", "Married", "Divorced", "Single", "Single", "Married", "Married", "Divorced", "Single", "Married", "Single", "Married", "Divorced"],
    "Employment_Status": ["Employed", "Self-employed", "Employed", "Employed", "Unemployed", "Self-employed", "Employed", "Unemployed", "Employed", "Unemployed", "Self-employed", "Employed", "Employed", "Employed", "Unemployed"],
    "Creditworthy": [1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)


df.fillna(df.median(numeric_only=True), inplace=True)


categorical_cols = ['Gender', 'Marital_Status', 'Employment_Status']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)


df['Debt_to_Income_Ratio'] = df['Total_Debt'] / df['Income']
df['Late_Payment_Frequency'] = df['Number_of_Late_Payments'] / (df['Credit_History_Length'] + 1)


X = df.drop('Creditworthy', axis=1)
y = df['Creditworthy']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n=== {model_name} ===")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("ROC-AUC Score:", roc_auc_score(y_test, y_proba))
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc_score(y_test, y_proba):.2f})')
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)
evaluate_model(log_model, X_test_scaled, y_test, "Logistic Regression")


dt_model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42)
dt_model.fit(X_train, y_train)
evaluate_model(dt_model, X_test, y_test, "Decision Tree")


rf_model = RandomForestClassifier(random_state=42)

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(rf_model, param_grid, cv=3, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
evaluate_model(best_rf, X_test, y_test, "Random Forest (Tuned)")


plt.title('ROC Curves')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.show()
