import pandas as pd
import numpy as np

# Load cleaned hotel booking dataset
df_cleaned = pd.read_csv("data/hotel_bookings_cleaned.csv")

# TASK 3: LOGISTIC REGRESSION MODEL

# TASK 3: LOGISTIC REGRESSION MODEL
# HOTEL BOOKING CANCELLATION PREDICTION
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

print("\n========== LOGISTIC REGRESSION MODEL ==========")

# 1. Prepare features and target

data = df_cleaned.copy()

# Remove columns that directly reveal the final booking outcome
# and columns that are not suitable as prediction features.
drop_columns = [
    'is_canceled',
    'reservation_status',
    'reservation_status_date',
    'total_nights',
    'stay_group'
]

X = data.drop(
    columns=[col for col in drop_columns if col in data.columns]
)

y = data['is_canceled']

# 2. Identify numerical and categorical columns

categorical_columns = X.select_dtypes(
    include=['object', 'category']
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=['number']
).columns.tolist()

print("\nNumber of Features:", X.shape[1])
print("Numerical Features:", len(numerical_columns))
print("Categorical Features:", len(categorical_columns))

# 3. Preprocessing

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_columns),
        ('cat', categorical_transformer, categorical_columns)
    ]
)

# 4. Create model pipeline

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    ))
])

# 5. Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 6. Train model

print("\nTraining Logistic Regression Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# 7. Predictions

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 8. Model evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC Score:", round(roc_auc, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save model

import joblib

joblib.dump(model, "data/hotel_cancellation_model.pkl")

print("\nModel saved as hotel_cancellation_model.pkl")

# 10. Save evaluation metrics

metrics_df = pd.DataFrame({
    'Metric': [
        'Accuracy',
        'Precision',
        'Recall',
        'F1 Score',
        'ROC-AUC'
    ],
    'Score': [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
]})
metrics_df.to_csv(
    "data/model_evaluation_results.csv",
    index=False
)

print("\nModel evaluation saved to model_evaluation_results.csv")

print("\n========== LOGISTIC REGRESSION COMPLETED ==========")

print("\n========== LOGISTIC REGRESSION COMPLETED ==========")