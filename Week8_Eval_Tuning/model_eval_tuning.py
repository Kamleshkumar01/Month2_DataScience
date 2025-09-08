# Week 8 – Evaluation & Tuning starter
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Load A/B data and make a small classification problem: predict conversion from group
df = pd.read_csv("../data/ab_test_sample.csv")

X = df[["group"]]  # categorical
y = df["converted"]

# Preprocess: one-hot encode "group"
pre = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(drop="first"), ["group"])],
    remainder="drop"
)

# Pipeline with Logistic Regression
pipe = Pipeline(steps=[
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=1000))
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Baseline fit
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

acc = accuracy_score(y_test, pred)
prec = precision_score(y_test, pred)
rec = recall_score(y_test, pred)
f1 = f1_score(y_test, pred)

with open("baseline_metrics.txt","w") as f:
    f.write(f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1: {f1:.4f}\n")

# Cross-validation
cv_scores = cross_val_score(pipe, X, y, cv=5, scoring="f1")
with open("cv_scores.txt","w") as f:
    f.write("5-fold CV F1 scores:\n")
    for s in cv_scores:
        f.write(f"{s:.4f}\n")
    f.write(f"Mean F1: {np.mean(cv_scores):.4f}\n")

# GridSearchCV over C
param_grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
gs = GridSearchCV(pipe, param_grid=param_grid, scoring="f1", cv=5)
gs.fit(X, y)

best_params = gs.best_params_
best_score = gs.best_score_

with open("gridsearch_results.txt","w") as f:
    f.write(f"Best params: {best_params}\n")
    f.write(f"Best CV F1: {best_score:.4f}\n")

print("Evaluation & tuning complete.")
print("Baseline metrics and tuning results written to files.")
