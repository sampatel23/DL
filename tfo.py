# Generated from: tfo.ipynb
# Converted at: 2026-04-21T06:23:28.918Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import tensorflow as tf

# 1. Create tensors
a = tf.constant([1, 2, 3])
b = tf.constant([4, 5, 6])

print("Tensor a:", a)
print("Tensor b:", b)

print("Addition:", tf.add(a, b))
print("Subtraction:", tf.subtract(a, b))
print("Multiplication:", tf.multiply(a, b))
print("Division:", tf.divide(a, b))

A = tf.constant([[1, 2], [3, 4]])
B = tf.constant([[5, 6], [7, 8]])

print("Matrix Multiply:", tf.matmul(A, B))

print("Shape of A:", A.shape)

reshaped = tf.reshape(a, (3,1))
print("Reshaped a:\n", reshaped)

zeros = tf.zeros((2,2))
ones = tf.ones((2,2))

print("Zeros:\n", zeros)
print("Ones:\n", ones)