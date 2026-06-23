# Neural Networks from Scratch

A pure NumPy implementation of feedforward and convolutional neural networks, built without any deep learning framework.

## Features

- **Dense (fully-connected) layer** with Xavier initialization
- **Convolutional layer** with arbitrary depth and kernel size
- **MaxPooling** and **Flatten** layers for CNN pipelines
- **Activation functions**: Sigmoid, Tanh, ReLU (with their derivatives)
- **Backpropagation** via gradient descent for both dense and CNN architectures

## Project structure

```
neural_network/
├── core/
│   ├── activation_functions.py   # Sigmoid, Tanh, ReLU + derivatives
│   ├── layers.py                 # Dense, Activation, Convolutional, MaxPooling, Flatten
│   ├── network.py                # Network class: forward, backward, train
│   └── read_MNIST.py             # MNIST binary-format loader + one-hot encoding
└── examples/
    ├── xor_demo.py               # 2-layer network solves XOR
    ├── mnist_dense.py            # Dense network on flattened MNIST images
    └── mnist_cnn.py              # CNN on raw 28×28 MNIST images
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

All examples are run from the `neural_network/` directory.

```bash
# XOR sanity check (~seconds)
python examples/xor_demo.py

# Dense network on MNIST (~minutes, CPU)
python examples/mnist_dense.py

# CNN on MNIST (~hours, CPU — reduce N_TRAIN for a quick test)
python examples/mnist_cnn.py
```

---

## Theory

### Forward propagation

Let $A_0 = X \in \mathbb{R}^{n_0 \times m}$ be the input batch of $m$ examples. Each layer computes:

$$A_k = \varphi_k(W_k A_{k-1} + b_k) = \varphi_k(Z_k)$$

where $W_k \in \mathbb{R}^{n_k \times n_{k-1}}$, $b_k \in \mathbb{R}^{n_k}$, and $\varphi_k$ is an activation function.

### Loss function

Mean Squared Error over the batch:

$$\mathcal{L} = \frac{1}{m} \sum_{i=1}^{m} \bigl(A_N^{(i)} - y^{(i)}\bigr)^2$$

### Backpropagation

Starting from the output gradient $dA_N = \frac{\partial \mathcal{L}}{\partial A_N} = \frac{2}{m}(A_N - Y)$, we propagate backwards:

$$dZ_k = \varphi_k'(Z_k) \odot dA_k$$
$$dA_{k-1} = W_k^T \, dZ_k$$

Weight updates ($\alpha$ = learning rate):

$$W_k \leftarrow W_k - \alpha \, \frac{1}{m} dZ_k A_{k-1}^T, \qquad b_k \leftarrow b_k - \alpha \, \frac{1}{m} \sum dZ_k$$

### Convolutional Neural Network

A CNN processes raw 2D images (channels, height, width) before flattening into a dense head.

**Forward pass** of a convolutional layer with depth $d$ and kernel size $k$:

$$O_d[h, w] = \sum_c \text{corr2d}(I_c, K_{d,c})[h, w] + b_d$$

**Backward pass** computes kernel gradients via cross-correlation and propagates input gradients via full convolution — allowing the kernels to learn local features (edges, textures) automatically.

A **MaxPooling** layer reduces spatial dimensions by retaining only the maximum activation in each $p \times p$ window, and routes gradients back through the argmax positions during backpropagation.
