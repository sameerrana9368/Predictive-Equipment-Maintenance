
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from skopt import BayesSearchCV
from skopt.space import Integer, Real


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

data = pd.read_csv(
    r"D:\java\ml_env\Predictive_Maintenance\ai4i2020.csv"
)

print("Dataset Shape:", data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDataset Information:")
data.info()

print("\nMachine Failure Counts:")
print(data["Machine failure"].value_counts())

print("\nFailure Percentage:")
print(data["Machine failure"].value_counts(normalize=True) * 100)


# --------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

data["Machine failure"].value_counts().plot(kind="bar")

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Machines")
plt.tight_layout()
plt.show()


sns.boxplot(x="Machine failure", y="Air temperature [K]", data=data)
plt.title("Air Temperature vs Machine Failure")
plt.show()

sns.boxplot(x="Machine failure", y="Rotational speed [rpm]", data=data)
plt.title("Rotational Speed vs Machine Failure")
plt.show()

sns.boxplot(x="Machine failure", y="Torque [Nm]", data=data)
plt.title("Torque vs Machine Failure")
plt.show()

sns.boxplot(x="Machine failure", y="Tool wear [min]", data=data)
plt.title("Tool Wear vs Machine Failure")
plt.show()


plt.figure(figsize=(12, 8))

sns.heatmap(
    data.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 3. FEATURE SELECTION
# --------------------------------------------------

X = data.drop(
    columns=[
        "UDI",
        "Product ID",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ]
)

y = data["Machine failure"]

print("\nInput Features:")
print(X.columns.tolist())

print("\nTarget:")
print(y.name)


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# --------------------------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"])
    ],
    remainder="passthrough"
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("scaler", StandardScaler()),
        ("classifier", GradientBoostingClassifier(random_state=42))
    ]
)


# --------------------------------------------------
# 6. SVM MODEL
# --------------------------------------------------

svm_pipeline = Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"])
            ],
            remainder="passthrough"
        )),
        ("scaler", StandardScaler()),
        ("classifier", SVC(class_weight="balanced", random_state=42))
    ]
)

svm_pipeline.fit(X_train, y_train)

print("\nSVM Model Training Completed!")

y_pred = svm_pipeline.predict(X_test)

print("\nSVM Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nSVM Classification Report:")
print(classification_report(y_test, y_pred))


# --------------------------------------------------
# 7. ADABOOST MODEL
# --------------------------------------------------

ada_pipeline = Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"])
            ],
            remainder="passthrough"
        )),
        ("scaler", StandardScaler()),
        ("classifier", AdaBoostClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]
)

ada_pipeline.fit(X_train, y_train)

print("\nAdaBoost Model Training Completed!")

ada_pred = ada_pipeline.predict(X_test)

print("\nAdaBoost Confusion Matrix:")
print(confusion_matrix(y_test, ada_pred))

print("\nAdaBoost Classification Report:")
print(classification_report(y_test, ada_pred))


# --------------------------------------------------
# 8. GRADIENT BOOSTING MODEL
# --------------------------------------------------

gb_pipeline = Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"])
            ],
            remainder="passthrough"
        )),
        ("scaler", StandardScaler()),
        ("classifier", GradientBoostingClassifier(random_state=42))
    ]
)

gb_pipeline.fit(X_train, y_train)

print("\nGradient Boosting Model Training Completed!")

gb_pred = gb_pipeline.predict(X_test)

print("\nGradient Boosting Confusion Matrix:")
print(confusion_matrix(y_test, gb_pred))

print("\nGradient Boosting Classification Report:")
print(classification_report(y_test, gb_pred))


# --------------------------------------------------
# 9. BAYESIAN OPTIMIZATION
# --------------------------------------------------

bayes_search = BayesSearchCV(
    estimator=pipeline,
    search_spaces={
        "classifier__n_estimators": Integer(50, 200),
        "classifier__learning_rate": Real(0.01, 0.3),
        "classifier__max_depth": Integer(2, 5),
        "classifier__min_samples_split": Integer(2, 10)
    },
    n_iter=15,
    scoring="f1",
    cv=3,
    random_state=42,
    n_jobs=-1
)

bayes_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(bayes_search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(bayes_search.best_score_)

print("\nBayesian Optimization Completed!")


# --------------------------------------------------
# 10. OPTIMIZED MODEL EVALUATION
# --------------------------------------------------

best_pipeline = bayes_search.best_estimator_

best_pred = best_pipeline.predict(X_test)

print("\nOptimized Model Confusion Matrix:")
print(confusion_matrix(y_test, best_pred))

print("\nOptimized Model Classification Report:")
print(classification_report(y_test, best_pred))


# --------------------------------------------------
# 11. MODEL COMPARISON
# --------------------------------------------------

results = {
    "Model": [
        "SVM",
        "AdaBoost",
        "Gradient Boosting",
        "Optimized Gradient Boosting"
    ],

    "Accuracy": [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, ada_pred),
        accuracy_score(y_test, gb_pred),
        accuracy_score(y_test, best_pred)
    ],

    "Precision": [
        precision_score(y_test, y_pred, zero_division=0),
        precision_score(y_test, ada_pred, zero_division=0),
        precision_score(y_test, gb_pred, zero_division=0),
        precision_score(y_test, best_pred, zero_division=0)
    ],

    "Recall": [
        recall_score(y_test, y_pred, zero_division=0),
        recall_score(y_test, ada_pred, zero_division=0),
        recall_score(y_test, gb_pred, zero_division=0),
        recall_score(y_test, best_pred, zero_division=0)
    ],

    "F1 Score": [
        f1_score(y_test, y_pred, zero_division=0),
        f1_score(y_test, ada_pred, zero_division=0),
        f1_score(y_test, gb_pred, zero_division=0),
        f1_score(y_test, best_pred, zero_division=0)
    ]
}

comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(comparison.round(3))


comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(kind="bar", figsize=(12, 6))

plt.title("Performance Comparison of ML Models")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 12. FEATURE IMPORTANCE
# --------------------------------------------------

best_model = best_pipeline.named_steps["classifier"]

feature_names = (
    best_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = best_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(feature_importance)

feature_importance.plot(
    x="Feature",
    y="Importance",
    kind="bar",
    legend=False,
    figsize=(10, 5)
)

plt.title("Feature Importance - Optimized Model")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 13. SAVE FINAL MODEL AND PREPROCESSING OBJECTS
# --------------------------------------------------

final_preprocessor = best_pipeline.named_steps["preprocessor"]
final_scaler = best_pipeline.named_steps["scaler"]

joblib.dump(best_model, "best_machine_failure_model.pkl")
joblib.dump(final_scaler, "scaler.pkl")
joblib.dump(final_preprocessor, "preprocessor.pkl")

print("\nModels saved successfully!")
