# hafsa-1033
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

from imblearn.over_sampling import SMOTE

data = sns.load_dataset("titanic")
data = data.iloc[:, [0, 1, 2, 3, 4, 5, 6]].copy()
data.columns = ["Survived", "Pclass", "Gender", "Age", "SibSp", "Parch", "Fare"]
data = data.dropna(subset=["Fare"])

encoder = LabelEncoder()
data["Gender"] = encoder.fit_transform(data["Gender"])

age_imputer = SimpleImputer(strategy="median")
data[["Age"]] = age_imputer.fit_transform(data[["Age"]])

X = data.drop("Survived", axis=1)
y = data["Survived"]

base_model = RandomForestClassifier(n_estimators=100, random_state=42)
base_model.fit(X, y)
probabilities = base_model.predict_proba(X)[:, 1]

threshold_results = []

for threshold in np.arange(0.1, 1.0, 0.1):
    threshold_predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, threshold_predictions).ravel()

    threshold_results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy_score(y, threshold_predictions),
        "Precision": precision_score(y, threshold_predictions, zero_division=0),
        "Recall": recall_score(y, threshold_predictions, zero_division=0),
        "F1-score": f1_score(y, threshold_predictions, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0
    })

threshold_table = pd.DataFrame(threshold_results)
print(threshold_table)

best_row = threshold_table.loc[threshold_table["F1-score"].idxmax()]
print("\nBest threshold:", best_row["Threshold"])
print("Best F1-score:", round(best_row["F1-score"], 3))

depths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, None]
fit_results = []
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X, y)
    train_accuracy = accuracy_score(y, tree.predict(X))
    cv_accuracy = cross_val_score(tree, X, y, cv=folds, scoring="accuracy").mean()

    fit_results.append({
        "Max Depth": str(depth),
        "Training Accuracy": train_accuracy,
        "Cross-validation Accuracy": cv_accuracy
    })

fit_table = pd.DataFrame(fit_results)
print(fit_table)

plt.figure(figsize=(8, 5))
plt.plot(fit_table["Max Depth"], fit_table["Training Accuracy"], marker="o", label="Training")
plt.plot(fit_table["Max Depth"], fit_table["Cross-validation Accuracy"], marker="o", label="Cross-validation")
plt.xlabel("Decision Tree Maximum Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting and Underfitting")
plt.legend()
plt.grid(True)
plt.show()

died = data[data["Survived"] == 0]
survivors = data[data["Survived"] == 1].sample(n=47, random_state=42)
imbalanced_data = pd.concat([died, survivors]).sample(frac=1, random_state=42)

X_imb = imbalanced_data.drop("Survived", axis=1)
y_imb = imbalanced_data["Survived"]

print("\nClass counts:")
print(y_imb.value_counts())
print("Survivor percentage:", round(y_imb.mean() * 100, 2), "%")

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
train_index, test_index = next(folds.split(X_imb, y_imb))
X_train = X_imb.iloc[train_index]
y_train = y_imb.iloc[train_index]

print("\nBefore SMOTE:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train_balanced).value_counts())

best_index = fit_table["Cross-validation Accuracy"].idxmax()
best_depth_str = fit_table.loc[best_index, "Max Depth"]
best_depth = None if best_depth_str == "None" else int(best_depth_str)
print("\nBest Depth:", best_depth)

final_model = RandomForestClassifier(max_depth=best_depth, n_estimators=100, random_state=42)
final_model.fit(X, y)

model_bundle = {
    "model": final_model,
    "gender_encoder": encoder,
    "age_imputer": age_imputer,
    "feature_columns": list(X.columns),
    "target_name": "Survived"
}
joblib.dump(model_bundle, "titanic_random_forest_model.joblib")
print("Final model saved successfully!")

loaded_bundle = joblib.load("titanic_random_forest_model.joblib")
loaded_model = loaded_bundle["model"]
prediction = loaded_model.predict(X.iloc[[0]])
print("Loaded model prediction for the first passenger:", prediction)