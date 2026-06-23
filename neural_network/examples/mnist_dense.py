"""
MNIST digit classification using a fully-connected (dense) neural network.
Images are flattened to 784-dimensional vectors before training.
Run from the neural_network/ directory: python examples/mnist_dense.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from core import Network, Dense, Activation, tanh, softmax
from core.read_MNIST import MnistDataloader, one_hot

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "core", "archive")

mnist = MnistDataloader(
    training_images_filepath=os.path.join(DATA_DIR, "train-images-idx3-ubyte", "train-images-idx3-ubyte"),
    training_labels_filepath=os.path.join(DATA_DIR, "train-labels-idx1-ubyte", "train-labels-idx1-ubyte"),
    test_images_filepath=os.path.join(DATA_DIR, "t10k-images-idx3-ubyte", "t10k-images-idx3-ubyte"),
    test_labels_filepath=os.path.join(DATA_DIR, "t10k-labels-idx1-ubyte", "t10k-labels-idx1-ubyte"),
)
(x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = mnist.load_data()

N_TRAIN = 1000
N_TEST  = 500

np.random.seed(0)

# Flatten (784,) and normalize, shape → (784, N)
x_train = np.array(x_train_raw)[:N_TRAIN].reshape(N_TRAIN, -1).T / 255.0
y_train = one_hot(np.array(y_train_raw)[:N_TRAIN])

x_val = np.array(x_test_raw)[:N_TEST].reshape(N_TEST, -1).T / 255.0
y_val = one_hot(np.array(y_test_raw)[:N_TEST])

network = Network(
    layers=[
        Dense(input_size=784, output_size=128),
        Activation(size=128, function=tanh),
        Dense(input_size=128, output_size=10),
        Activation(size=10, function=softmax),
    ],
    learning_rate=0.5,
)

print(f"Training dense network on {N_TRAIN} samples...")
print("Architecture: 784 → Dense(128) → Tanh → Dense(10) → Softmax  (cross-entropy loss)\n")

network.train(x_train, y_train, epochs=300, log_every=50, loss='cross_entropy')

print("\nEvaluating on validation set...")
predictions = network.forward_propagation(x_val)
predicted_labels = np.argmax(predictions, axis=0)
true_labels = np.argmax(y_val, axis=0)
accuracy = np.mean(predicted_labels == true_labels) * 100
print(f"  Validation accuracy: {accuracy:.1f}%")

print("\nSample predictions (first 10):")
for i in range(10):
    print(f"  True: {true_labels[i]}  Predicted: {predicted_labels[i]}")
