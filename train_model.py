from pathlib import Path
import zipfile
import io
import requests
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, recall_score, precision_score, accuracy_score, confusion_matrix
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
CSV_PATH = DATA_DIR / "hour.csv"
CUTOFF = 100
RANDOM_STATE = 42

def load_data():
    if not CSV_PATH.exists():
        print("Downloading the UCI Bike Sharing dataset...")
        response = requests.get(DATA_URL, timeout=60)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
            member = next(n for n in zf.namelist() if n.endswith("hour.csv"))
            with zf.open(member) as src, open(CSV_PATH, "wb") as dst:
                dst.write(src.read())
    return pd.read_csv(CSV_PATH)

df = load_data()
print("Original shape:", df.shape)
print("\nData types and non-null counts:")
print(df.info())
print("\nMissing values:")
print(df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())

before = len(df)
df = df.drop_duplicates().copy()
after = len(df)
print(f"\nRows before cleaning: {before:,}")
print(f"Rows after cleaning:  {after:,}")
print("Cleaning decision: exact duplicate rows are removed; repeated hours with different weather or counts are retained.")

# Do not use casual, registered or cnt as predictors: they reveal the target.
numeric_features = ["temp", "atemp", "hum", "windspeed"]
categorical_features = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
features = numeric_features + categorical_features
target = "cnt"

X = df[features].copy()
y = df[target].astype(int)
y_class = (y >= CUTOFF).astype(int)

# Reserve test data first, keeping the class ratio.
X_trainval, X_test, y_trainval, y_test, yc_trainval, yc_test = train_test_split(
    X, y, y_class, test_size=0.20, random_state=RANDOM_STATE, stratify=y_class
)
X_train, X_val, y_train, y_val, yc_train, yc_val = train_test_split(
    X_trainval, y_trainval, yc_trainval, test_size=0.25,
    random_state=RANDOM_STATE, stratify=yc_trainval
)

print("\nSplit sizes:", len(X_train), "train |", len(X_val), "validation |", len(X_test), "test")
print("\nTraining class counts (0=below 100, 1=100 or more):")
print(yc_train.value_counts().sort_index())

# One grouped summary to understand demand by hour.
print("\nAverage rentals by hour:")
print(df.groupby("hr")["cnt"].mean().round(1))

numeric_preprocess = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_preprocess = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_preprocess, numeric_features),
    ("cat", categorical_preprocess, categorical_features)
])

# Regression: Linear Regression vs a training-median baseline.
regression_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", LinearRegression())
])
regression_pipeline.fit(X_train, y_train)
val_reg_pred = regression_pipeline.predict(X_val)
baseline = DummyRegressor(strategy="median")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_val)

reg_mae = mean_absolute_error(y_val, val_reg_pred)
baseline_mae = mean_absolute_error(y_val, baseline_pred)
print(f"\nValidation Linear Regression MAE: {reg_mae:.2f} rentals")
print(f"Validation median baseline MAE:   {baseline_mae:.2f} rentals")

# Classifier comparison. Recall is primary because missed high-demand periods matter.
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    "Support Vector Machine (SVM)": SVC(kernel="rbf", C=1.0, class_weight="balanced")
}
results = []
fitted_validation = {}
for name, estimator in classifiers.items():
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    pipe.fit(X_train, yc_train)
    pred = pipe.predict(X_val)
    rec = recall_score(yc_val, pred, zero_division=0)
    prec = precision_score(yc_val, pred, zero_division=0)
    acc = accuracy_score(yc_val, pred)
    results.append({"Classifier": name, "Validation Recall": rec, "Validation Precision": prec, "Validation Accuracy": acc})
    fitted_validation[name] = pipe

results_df = pd.DataFrame(results).sort_values(
    ["Validation Recall", "Validation Precision"], ascending=False
).reset_index(drop=True)
print("\nClassifier comparison:")
print(results_df.to_string(index=False))
best_name = results_df.loc[0, "Classifier"]
print("\nSelected classifier (highest validation recall, precision used as tie-breaker):", best_name)

# Final evaluation: refit selected pipelines on train + validation, then test once.
X_final = pd.concat([X_train, X_val])
y_final = pd.concat([y_train, y_val])
yc_final = pd.concat([yc_train, yc_val])

final_regression = Pipeline([
    ("preprocess", preprocessor),
    ("model", LinearRegression())
])
final_regression.fit(X_final, y_final)
final_classifier = Pipeline([
    ("preprocess", preprocessor),
    ("model", classifiers[best_name])
])
final_classifier.fit(X_final, yc_final)

test_reg_pred = final_regression.predict(X_test)
test_class_pred = final_classifier.predict(X_test)
test_mae = mean_absolute_error(y_test, test_reg_pred)
test_recall = recall_score(yc_test, test_class_pred, zero_division=0)
test_precision = precision_score(yc_test, test_class_pred, zero_division=0)
test_accuracy = accuracy_score(yc_test, test_class_pred)
cm = confusion_matrix(yc_test, test_class_pred)

print(f"\nTEST Linear Regression MAE: {test_mae:.2f} rentals")
print(f"TEST {best_name} Recall: {test_recall:.3f}")
print(f"TEST {best_name} Precision: {test_precision:.3f}")
print(f"TEST {best_name} Accuracy: {test_accuracy:.3f}")
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(cm)

bundle = {
    "regression_model": final_regression,
    "classification_model": final_classifier,
    "classifier_name": best_name,
    "feature_order": features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "cutoff": CUTOFF,
    "class_labels": {0: "Below 100 rentals", 1: "100 or more rentals"},
    "units": "rentals per hour",
    "validation_results": results_df.to_dict(orient="records"),
    "validation_regression_mae": float(reg_mae),
    "validation_baseline_mae": float(baseline_mae),
    "test_regression_mae": float(test_mae),
    "test_classification_recall": float(test_recall),
    "test_classification_precision": float(test_precision),
    "test_classification_accuracy": float(test_accuracy),
    "test_confusion_matrix": cm.tolist()
}
joblib.dump(bundle, MODEL_DIR / "models.joblib")
print("\nSaved both fitted pipelines to model/models.joblib")
