import numpy as np
from .activation_functions import prime
from scipy import signal

# Layer class will allow us to write : input = layer.forward(input)
class Layer:
    def __init__(self):
        self.input = None
        self.output = None


### DENSE (or LINEAR) LAYER
class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

        # Xavier/Glorot initialization
        self.weights = np.random.randn(output_size, input_size) * np.sqrt(1.0 / input_size)
        self.bias = np.zeros((output_size, 1))
    
    def forward(self, input):
        self.input = input  # we store the input for backpropagation
        self.preactivation = np.dot(self.weights, self.input) + self.bias
        return self.preactivation
    
    def backward(self, preactivation_gradient, learning_rate):
        # preactivation_gradient stands for "dz" (see the README.md)
        
        m = preactivation_gradient.shape[1]

        # we calculate the input gradient to send to the backward function of the activation layer
        input_gradient = np.dot(self.weights.T, preactivation_gradient)

        self.weights -= learning_rate*np.dot(preactivation_gradient, self.input.T)/m
        self.bias -= learning_rate*np.sum(preactivation_gradient, axis=1, keepdims=True)/m

        return input_gradient


### ACTIVATION LAYER (non linear)
class Activation(Layer):
    def __init__(self, size, function):
        super().__init__()
        self.size = size
        self.function  = function
        self.function_prime = prime[function]
    
    def forward(self, input):
        self.input = input
        return self.function(input)
    
    def backward(self, input_gradient, learning_rate):
        preactivation_gradient = self.function_prime(self.input)*input_gradient
        return preactivation_gradient

# WHAT FOLLOWS IS USED FOR CNN NETWORK
"""
## CONVOLUTION
def convolution2D(input_matrix, kernel):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    # extending the input to solve edge issues
    ext_h = (kernel_height-1)//2
    ext_w = (kernel_width-1)//2
    input_extended = np.zeros((input_height+2*ext_h, input_width+2*ext_w))
    input_extended[ext_h:input_height+ext_h, ext_w:input_width+ext_w] = input_matrix

    output = np.zeros((input_height+2*ext_h, input_width+2*ext_w))

    for i in range(ext_h, output.shape[0]-ext_h):
        for j in range(ext_w, output.shape[1]-ext_w):
            output[i, j] = np.sum(input_extended[(i-ext_h):(i+ext_h+1), (j-ext_w):(j+ext_w+1)]*kernel)

    return output[ext_h:(output.shape[0]-ext_h), ext_w:(output.shape[1]-ext_w)]
"""

### CONVOLUTIONAL LAYER
class Convolutional(Layer):
    def __init__(self, input_channels, kernel_size, depth):
        super().__init__()
        fan_in = input_channels * kernel_size * kernel_size
        self.kernels = np.random.randn(depth, input_channels, kernel_size, kernel_size) * np.sqrt(2.0 / fan_in)
        self.biases = np.zeros((depth, 1))

    def forward(self, input):
        self.input = input
        depth, input_channels, kernel_size, _ = self.kernels.shape

        output_h = input.shape[1] - kernel_size + 1
        output_w = input.shape[2] - kernel_size + 1

        output = np.zeros((depth, output_h, output_w))

        for num in range(depth):
            for color in range(input_channels):
                output[num] += signal.convolve2d(input[color], self.kernels[num, color], 'valid')
            output[num] += self.biases[num]
        
        return output
    
    def backward(self, output_gradient, learning_rate):
        """
        gradient : shape (depth, height, width)
        """
        depth, input_channels, _, _ = self.kernels.shape
        kernels_gradient = np.zeros(self.kernels.shape)
        input_gradient = np.zeros(self.input.shape)

        for num in range(depth):
            for color in range(input_channels):
                kernels_gradient[num, color] = signal.correlate2d(self.input[color], output_gradient[num], 'valid')
                input_gradient[color] += signal.convolve2d(output_gradient[num], self.kernels[num, color], 'full')
        
        self.kernels -= learning_rate*kernels_gradient
        self.biases -= learning_rate*np.sum(output_gradient, axis=(1, 2)).reshape(depth, 1)

        return input_gradient

### MAX POOLING LAYER
class MaxPooling(Layer):
    def __init__(self, size):
        super().__init__()
        self.size = size
        
    def forward(self, input):
        self.input = input
        self.depth, self.input_height, self.input_width = self.input.shape
        self.output_h = self.input_height // self.size
        self.output_w = self.input_width // self.size        
        
        output = np.zeros((self.depth, self.output_h, self.output_w))

        for num in range(self.depth):
            for i in range(self.output_h):
                for j in range(self.output_w):
                    start_i = i*self.size
                    start_j = j*self.size
                    output[num, i, j] = np.max(self.input[num, start_i:(start_i+self.size), start_j:(start_j+self.size)])
        
        return output

    def backward(self, output_gradient, learning_rate):
        input_gradient = np.zeros((self.depth, self.input_height, self.input_width))

        for num in range(self.depth):
            for i in range(self.output_h):
                for j in range(self.output_w):
                    start_i = i*self.size
                    start_j = j*self.size
                    i_max, j_max = np.unravel_index(np.argmax(self.input[num, start_i:(start_i+self.size), start_j:(start_j+self.size)]), (self.size, self.size))
                    input_gradient[num, start_i+i_max, start_j+j_max] = output_gradient[num, i, j]
        
        return input_gradient

### RESHAPE LAYER
class Flatten(Layer):
    def __init__(self):
        super().__init__()
        self.input_shape = None

    def forward(self, input):
        self.input_shape = input.shape
        
        return np.reshape(input, (-1, 1))   #numpy tips to flatten whatever it receives

    def backward(self, output_gradient, learning_rate):
        return np.reshape(output_gradient, self.input_shape)