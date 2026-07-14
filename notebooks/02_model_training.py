"""
Rising Waters: A Machine Learning Approach to Flood Prediction
Steps 4-6: Data Pre-processing, Model Building, Best Model Selection
"""
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, roc_auc_score
)
from xgboost import XGBClassifier

DATA_DIR = "/home/harsha/Downloads/flood_project/data"
MODEL_DIR = "/home/harsha/Downloads/flood_project/models/"

df = pd.read_excel(f"{DATA_DIR}/flood_dataset.xlsx")


df = df.fillna(df.median(numeric_only=True))


num_cols = ["Temp", "Humidity", "Cloud Cover", "ANNUAL", "Jan-Feb",
            "Mar-May", "Jun-Sep", "Oct-Dec", "avgjune", "sub"]
for col in num_cols:
    lower, upper = df[col].quantile(0.01), df[col].quantile(0.99)
    df[col] = df[col].clip(lower, upper)

X = df[num_cols]
y = df["flood"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
print(f"Train flood rate: {y_train.mean():.2%}, Test flood rate: {y_test.mean():.2%}")


models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        random_state=42, eval_metric="logloss",
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    ),
}


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\n5-fold cross-validated accuracy (on training data):")
cv_scores = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")
    cv_scores[name] = scores.mean()
    print(f"  {name:20s}: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, zero_division=0)

    results[name] = acc
    trained_models[name] = model

    print("\n" + "=" * 60)
    print(f"MODEL: {name}")
    print("=" * 60)
    print(f"Accuracy: {acc * 100:.2f}%")
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", report)


best_name = max(cv_scores, key=cv_scores.get)
best_model = trained_models[best_name]

print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)
print(f"{'Model':20s}{'CV Accuracy':>15s}{'Test Accuracy':>16s}")
for name in sorted(results, key=lambda n: -cv_scores[n]):
    print(f"{name:20s}{cv_scores[name] * 100:14.2f}%{results[name] * 100:15.2f}%")

print(f"\nBest model (by cross-validation): {best_name} "
      f"({cv_scores[best_name] * 100:.2f}% CV accuracy, "
      f"{results[best_name] * 100:.2f}% test accuracy)")


joblib.dump(
    {
        "model": best_model,
        "scaler": scaler,
        "feature_names": num_cols,
        "model_name": best_name,
        "accuracy": results[best_name],
    },
    f"{MODEL_DIR}/floods.save",
)
print(f"\nSaved best model + scaler to {MODEL_DIR}/floods.save")
