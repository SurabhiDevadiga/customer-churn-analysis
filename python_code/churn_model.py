# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("../dataset/churn_data.csv")

# Remove customer ID if present
if "customerID" in data.columns:
    data = data.drop("customerID", axis=1)

# Convert TotalCharges to numeric if needed
if "TotalCharges" in data.columns:
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# Remove missing values
data = data.dropna()

# Convert categorical variables
data = pd.get_dummies(data, drop_first=True)

# Features and target
X = data.drop("Churn_Yes", axis=1)
y = data["Churn_Yes"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)

print("Logistic Regression Accuracy:")
print(accuracy_score(y_test, log_pred))

# Random Forest
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Random Forest Accuracy:")
print(accuracy_score(y_test, rf_pred))

# Detailed report
print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# Save predictions for Power BI
results = X_test.copy()
results["Actual_Churn"] = y_test
results["Predicted_Churn"] = rf_pred

results.to_csv("../dataset/churn_predictions.csv", index=False)

print("Prediction file saved for Power BI")