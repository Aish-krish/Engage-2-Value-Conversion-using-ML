
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load datasets
train_df = pd.read_csv("train_data.csv")
test_df = pd.read_csv("test_data.csv")

# -------------------------------
# Data Cleaning & Feature Selection
# -------------------------------

TARGET = "purchaseValue"

# Remove columns with excessive missing values
missing_ratio = train_df.isnull().mean()
drop_cols = missing_ratio[missing_ratio > 0.7].index.tolist()

train_df = train_df.drop(columns=drop_cols)
test_df = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])

# Separate features and target
X = train_df.drop(columns=[TARGET])
y = train_df[TARGET]

# Identify column types
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

# -------------------------------
# Preprocessing Pipelines
# -------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

# -------------------------------
# Model Pipeline
# -------------------------------

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# -------------------------------
# Train / Validation Split
# -------------------------------

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Model Training
# -------------------------------

pipeline.fit(X_train, y_train)

# -------------------------------
# Evaluation
# -------------------------------

preds = pipeline.predict(X_valid)

mae = mean_absolute_error(y_valid, preds)
r2 = r2_score(y_valid, preds)

print("\nModel Evaluation")
print("-" * 30)
print(f"MAE : {mae:,.2f}")
print(f"R2  : {r2:.4f}")

# -------------------------------
# Test Predictions
# -------------------------------

test_preds = pipeline.predict(test_df)

submission = pd.DataFrame({
    "purchaseValue": test_preds
})

submission.to_csv("submission.csv", index=False)

print("\nSubmission file generated successfully!")
