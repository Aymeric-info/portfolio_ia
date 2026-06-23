"""
MNIST digit classification using a Convolutional Neural Network built from scratch.
Run from the neural_network/ directory: python examples/mnist_cnn.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from core import Network, Dense, Activation, Convolutional, MaxPooling, Flatten, tanh, softmax
from core.read_MNIST import MnistDataloader, one_hot

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "core", "archive")

mnist = MnistDataloader(
    training_images_filepath=os.path.join(DATA_DIR, "train-images-idx3-ubyte", "train-images-idx3-ubyte"),
    training_labels_filepath=os.path.join(DATA_DIR, "train-labels-idx1-ubyte", "train-labels-idx1-ubyte"),
    test_images_filepath=os.path.join(DATA_DIR, "t10k-images-idx3-ubyte", "t10k-images-idx3-ubyte"),
    test_labels_filepath=os.path.join(DATA_DIR, "t10k-labels-idx1-ubyte", "t10k-labels-idx1-ubyte"),
)
(x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = mnist.load_data()

N_TRAIN = 2000
N_TEST  = 500

x_train = np.array(x_train_raw)[:N_TRAIN].reshape(N_TRAIN, 1, 28, 28) / 255.0
y_train = one_hot(np.array(y_train_raw)[:N_TRAIN])

x_val = np.array(x_test_raw)[:N_TEST].reshape(N_TEST, 1, 28, 28) / 255.0
y_val = one_hot(np.array(y_test_raw)[:N_TEST])

KERNEL_SIZE  = 3
DEPTH        = 8
POOL_SIZE    = 2
FLAT_SIZE    = ((28 - KERNEL_SIZE + 1) // POOL_SIZE) ** 2 * DEPTH

network = Network(
    layers=[
        Convolutional(input_channels=1, kernel_size=KERNEL_SIZE, depth=DEPTH),
        MaxPooling(size=POOL_SIZE),
        Flatten(),
        Dense(input_size=FLAT_SIZE, output_size=128),
        Activation(size=128, function=tanh),
        Dense(input_size=128, output_size=10),
        Activation(size=10, function=softmax),
    ],
    learning_rate=0.01,
)

print(f"Training CNN on {N_TRAIN} samples, validating on {N_TEST} samples...")
print(f"Architecture: Conv({DEPTH} filters, {KERNEL_SIZE}x{KERNEL_SIZE}) → MaxPool({POOL_SIZE}) → Dense(128) → Dense(10) → Softmax\n")

network.train_CNN(x_train, y_train, x_val=x_val, y_val=y_val, epochs=5, loss='cross_entropy')

print("\nFinal evaluation on validation set:")
val_acc = network.evaluate_CNN(x_val, y_val)
print(f"  Validation accuracy: {val_acc:.1f}%")
