import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_prime(x):
    s = sigmoid(x)
    return s * (1 - s)


def tanh(x):
    return np.tanh(x)

def tanh_prime(x):
    return 1 - np.tanh(x) ** 2


def relu(x):
    return np.maximum(0, x)

def relu_prime(x):
    return (x > 0).astype(float)


def softmax(x):
    # numerically stable: subtract row max before exp
    e = np.exp(x - np.max(x, axis=0, keepdims=True))
    return e / np.sum(e, axis=0, keepdims=True)

def softmax_prime(x):
    # element-wise approximation (diagonal of Jacobian)
    # only used when softmax is paired with MSE; for cross-entropy this layer is skipped
    s = softmax(x)
    return s * (1 - s)


prime = {
    sigmoid: sigmoid_prime,
    tanh: tanh_prime,
    relu: relu_prime,
    softmax: softmax_prime,
}