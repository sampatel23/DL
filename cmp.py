# Generated from: cmp.ipynb
# Converted at: 2026-04-21T06:25:32.560Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load dataset
df = pd.read_csv("data.csv")

# 2. Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 4. Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================
# 🔥 MACHINE LEARNING MODELS
# =====================

models_ml = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

accuracies = []

for name, model in models_ml.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    accuracies.append(acc)
    print(f"{name} Accuracy:", acc)

# =====================
# 🔥 GRAPH 1: Accuracy Comparison
# =====================

plt.figure()
plt.bar(models_ml.keys(), accuracies)
plt.title("ML Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

# =====================
# 🔥 GRAPH 2: Prediction Distribution (Random Forest)
# =====================

rf_preds = models_ml["Random Forest"].predict(X_test)

plt.figure()
plt.hist(rf_preds, bins=2)
plt.title("Random Forest Prediction Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# =====================
# 🔥 ANN MODEL
# =====================

ann = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

ann.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

ann.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# Evaluate ANN
loss, acc = ann.evaluate(X_test, y_test)
print("ANN Accuracy:", acc)