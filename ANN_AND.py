# Generated from: ANN_AND.ipynb
# Converted at: 2026-04-21T06:20:38.633Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import numpy as np
import pandas as pd

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def perceptron(X, y, lr = 0.1, epochs = 100):
  w = np.zeros(X.shape[1])
  b = 0
  for _ in range(epochs):
    for xi, yi in zip(X,y):
      pred = int(sigmoid(np.dot(xi, w) + b) >= 0.5)
      error = yi - pred
      w += lr * error * xi
      b += lr * error
  return w, b

X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([0, 0, 0, 1])
w, b = perceptron(X, y)

print([int(sigmoid(np.dot(xi,w)+b)>=0.5) for xi in X])