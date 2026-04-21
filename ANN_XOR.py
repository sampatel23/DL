# Generated from: ANN_XOR.ipynb
# Converted at: 2026-04-21T06:20:09.759Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import numpy as np
import pandas as pd


X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

np.random.seed(0)

W1 = np.random.randn(2,4)
b1 = np.zeros((1,4))
W2 = np.random.randn(4,1)
b2 = np.zeros((1,1))

lr = 0.5

def sigmoid(z):
  return 1 / (1 + np.exp(-z))

def sigmoid_deriv(z):
  return sigmoid(z) * (1 - sigmoid(z))

for _ in range(10000):
  Z1 = X @ W1 + b1
  A1 = sigmoid(Z1)
  Z2 = A1 @ W2 + b2
  A2 = sigmoid(Z2)

  dZ2 = A2 - y
  dW2 = A1.T @ dZ2
  db2 = dZ2.sum(axis=0, keepdims=True)

  dZ1 = (dZ2 @ W2.T) * A1 * (1 - A1)
  dW1 = X.T @ dZ1
  db1 = dZ1.sum(axis=0, keepdims=True)

  W2 -= lr*dW2
  b2 -= lr*db2
  W1 -= lr*dW1
  b1 -= lr*db1

print((A2 > 0.5).astype(int).flatten())



import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

np.random.seed(42)
W1 = np.random.randn(2,4)
b1 = np.zeros((1,4))
W2 = np.random.randn(4,1)
b2 = np.zeros((1,1))

lr = 0.5

for _ in range(20000):
    # Forward
    Z1 = X @ W1 + b1
    A1 = sigmoid(Z1)
    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)

    # Backward
    dZ2 = A2 - y
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0, keepdims=True)

    dZ1 = (dZ2 @ W2.T) * A1 * (1 - A1)
    dW1 = X.T @ dZ1
    db1 = dZ1.sum(axis=0, keepdims=True)

    # Update
    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1

print((A2 > 0.5).astype(int).flatten())