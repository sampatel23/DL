# Generated from: 6N7.ipynb
# Converted at: 2026-04-21T06:20:17.702Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.applications import VGG16

# import tensorflow as tf
# from tensorflow.keras import layers, models
# from tensorflow.keras.applications import VGG16
# from tensorflow.keras.preprocessing.image import ImageDataGenerator

# # 1. Data (folder structure required)
# train_datagen = ImageDataGenerator(rescale=1./255)
# train_data = train_datagen.flow_from_directory(
#     'dataset/train',
#     target_size=(224,224),
#     batch_size=32,
#     class_mode='categorical'
# )

# test_datagen = ImageDataGenerator(rescale=1./255)
# test_data = test_datagen.flow_from_directory(
#     'dataset/test',
#     target_size=(224,224),
#     batch_size=32,
#     class_mode='categorical'
# )

# # 2. Load VGG16 without top
# base_model = VGG16(
#     weights='imagenet',
#     include_top=False,
#     input_shape=(224,224,3)
# )

# # 3. Freeze base layers
# for layer in base_model.layers:
#     layer.trainable = False

# # 4. Add custom classifier
# x = base_model.output
# x = layers.Flatten()(x)
# x = layers.Dense(128, activation='relu')(x)
# x = layers.Dropout(0.5)(x)
# output = layers.Dense(train_data.num_classes, activation='softmax')(x)

# model = models.Model(inputs=base_model.input, outputs=output)

# # 5. Compile
# model.compile(
#     optimizer='adam',
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# # 6. Train
# model.fit(train_data, epochs=5, validation_data=test_data)

# # 7. Evaluate
# model.evaluate(test_data)

(X_train, y_train), (X_test, y_test) = cifar10.load_data()

X_train = X_train / 255.0
X_test = X_test / 255.0

X_train = tf.image.resize(X_train, (224,224))
X_test = tf.image.resize(X_test, (224,224))

base_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = layers.Flatten()(x)
x = layers.Dense(128, activation='relu')(x)
output = layers.Dense(10, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # IMPORTANT
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

# 9. Evaluate
model.evaluate(X_test, y_test)



# 


import tensorflow as tf
from tensorflow.keras import layers
import numpy as np

# Load data
(X_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

# Normalize
X_train = X_train / 255.0
X_train = X_train.reshape(-1, 28, 28, 1)

# Generator
generator = tf.keras.Sequential([
    layers.Dense(128, activation='relu', input_dim=100),
    layers.Dense(784, activation='sigmoid'),
    layers.Reshape((28,28,1))
])

# Discriminator
discriminator = tf.keras.Sequential([
    layers.Flatten(input_shape=(28,28,1)),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Compile discriminator
discriminator.compile(optimizer='adam', loss='binary_crossentropy')

# GAN
discriminator.trainable = False

gan = tf.keras.Sequential([generator, discriminator])
gan.compile(optimizer='adam', loss='binary_crossentropy')

# Training
for epoch in range(1000):
    # Real images
    idx = np.random.randint(0, X_train.shape[0], 32)
    real = X_train[idx]

    # Fake images
    noise = np.random.normal(0,1,(32,100))
    fake = generator.predict(noise, verbose=0)

    # Train discriminator
    discriminator.train_on_batch(real, np.ones((32,1)))
    discriminator.train_on_batch(fake, np.zeros((32,1)))

    # Train generator
    noise = np.random.normal(0,1,(32,100))
    gan.train_on_batch(noise, np.ones((32,1)))

# Generate images
noise = np.random.normal(0,1,(5,100))
images = generator.predict(noise)

print(images.shape)