

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("Customer-Churn.csv")

# 2. Show dataset outputs 
print(df.head())
print(df.info())

# 3. Identify target column safely
if 'Churn?' in df.columns:
    target = 'Churn?'
elif 'Churn' in df.columns:
    target = 'Churn'
else:
    raise ValueError("Churn column not found in dataset")

# 4. Encode target column
if df[target].dtype == 'object':
    df[target] = df[target].map({'Yes': 1, 'No': 0, 'True': 1, 'False': 0})
else:
    df[target] = df[target].astype(int)

# 5. Convert Yes/No plan columns if they exist
for col in ["Int'l Plan", "VMail Plan"]:
    if col in df.columns:
        df[col] = df[col].map({'yes': 1, 'no': 0})

# 6. Drop non-useful columns if present
for col in ['Phone', 'customerID']:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# 7. Encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# 8. Split features and target
X = df.drop(target, axis=1)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 9. Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 10. Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 11. Predictions
y_pred = model.predict(X_test)

# 12. Evaluation outputs
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
