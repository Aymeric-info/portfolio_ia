"""
XOR problem solved with a simple fully-connected neural network.
Run from the neural_network/ directory: python examples/xor_demo.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from core import Network, Dense, Activation, tanh, sigmoid

np.random.seed(42)

input_data = np.array([[0, 0, 1, 1],
                        [0, 1, 0, 1]])
output_data = np.array([[0, 1, 1, 0]])

network = Network(
    layers=[
        Dense(input_size=2, output_size=8),
        Activation(size=8, function=tanh),
        Dense(input_size=8, output_size=4),
        Activation(size=4, function=tanh),
        Dense(input_size=4, output_size=1),
        Activation(size=1, function=sigmoid),
    ],
    learning_rate=0.1,
)

print("Training XOR network (2→8→4→1)...")
network.train(input_data, output_data, epochs=10000, log_every=2000)

print("\nFinal predictions:")
predictions = network.forward_propagation(input_data)
all_correct = True
for i in range(4):
    x = input_data[:, i]
    pred = predictions[0, i]
    label = output_data[0, i]
    correct = abs(pred - label) < 0.1
    if not correct:
        all_correct = False
    print(f"  {x[0]} XOR {x[1]} = {label}  →  {pred:.4f}  {'✓' if correct else '✗'}")

print(f"\n{'All correct!' if all_correct else 'Some predictions off — try re-running (random init).'}")
