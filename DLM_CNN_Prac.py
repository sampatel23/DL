# Generated from: DLM_CNN_Prac.ipynb
# Converted at: 2026-04-21T06:20:02.592Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import tensorflow as tf
from tensorflow.keras import models, layers
from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt

# import pandas as pd
# import numpy as np
# from tensorflow.keras import layers, models
# from sklearn.model_selection import train_test_split

# # 1. Load CSV
# df = pd.read_csv("data.csv")

# # 2. Split features and labels
# X = df.drop("label", axis=1).values
# y = df["label"].values

# # 3. Normalize
# X = X / 255.0

# # 4. Reshape (CRITICAL STEP)
# X = X.reshape(-1, 28, 28, 1)   # assuming 28x28 images

# # 5. Train-test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

(X_train, y_train), (X_test, y_test) = cifar10.load_data()

X_train = X_train / 255.0
X_test = X_test / 255.0

print("Train shape: ", X_train.shape)
print("Test shape: ", X_test.shape)

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation = "relu", input_shape = (32, 32, 3)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation = 'relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation = 'relu'),

    layers.Flatten(),
    layers.Dense(64, activation = 'relu'),
    layers.Dense(10, activation = 'softmax')
])

model.compile(
    optimizer = 'adam',
    loss = 'sparse_categorical_crossentropy',
    metrics = ['accuracy']
)

history = model.fit(
    X_train, y_train,
    epochs = 3,
    validation_data = (X_test, y_test)
    )

test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test Accuracy: ", test_acc)



plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.xlabel('epochs')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])
plt.show()