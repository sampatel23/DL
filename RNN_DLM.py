# Generated from: RNN_DLM.ipynb
# Converted at: 2026-04-21T06:19:35.196Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# import pandas as pd
# from tensorflow.keras.preprocessing.text import Tokenizer
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# from tensorflow.keras import layers, models
# df = pd.read_csv("data.csv")

# texts = df['review']
# labels = df['label']

# # Convert text → numbers
# tokenizer = Tokenizer(num_words=10000)
# tokenizer.fit_on_texts(texts)
# X = tokenizer.texts_to_sequences(texts)

# # Padding
# X = pad_sequences(X, maxlen=200)


(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=10000)

X_train = pad_sequences(X_train, maxlen=200)
X_test = pad_sequences(X_test, maxlen=200)

model = models.Sequential([
    layers.Embedding(input_dim=10000, output_dim=64, input_length=200),
    layers.SimpleRNN(64),
    layers.Dense(1, activation = 'sigmoid')
])

model.compile(
    optimizer = 'adam',
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)

model.fit(X_train, y_train, epochs = 3, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print("Accuracy: ", acc)