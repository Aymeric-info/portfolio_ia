import numpy as np


class Network:
    def __init__(self, layers: list, learning_rate: float):
        self.layers = layers
        self.learning_rate = learning_rate

    def forward_propagation(self, input_data):
        output = input_data
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backpropagation(self, output, output_data, loss='mse'):
        m = output_data.shape[1] if output_data.ndim > 1 else 1

        if loss == 'cross_entropy':
            # Combined gradient of cross-entropy + softmax at Z_N = (A_N - Y).
            # Not pre-divided by m: Dense.backward handles the /m averaging.
            # The last activation layer (softmax) is skipped because its gradient
            # is already absorbed into this formula.
            gradient = output - output_data
            layers_to_update = self.layers[::-1][1:]
        else:
            # MSE: dL/dA_N = 2/m * (A_N - Y). Dense.backward divides by m again,
            # giving effective step 2/m² — compensated by the learning rate.
            gradient = (2 / m) * (output - output_data)
            layers_to_update = self.layers[::-1]

        for layer in layers_to_update:
            gradient = layer.backward(gradient, self.learning_rate)

    def train(self, input_data, output_data, epochs=1000, log_every=100, loss='mse'):
        for i in range(epochs):
            output = self.forward_propagation(input_data)
            self.backpropagation(output, output_data, loss=loss)

            if (i + 1) % log_every == 0:
                if loss == 'cross_entropy':
                    eps = 1e-8
                    l = -np.mean(np.sum(output_data * np.log(output + eps), axis=0))
                else:
                    l = np.mean((output - output_data) ** 2)
                print(f"Epoch {i+1}/{epochs} - Loss: {l:.5f}")

    def train_CNN(self, x_train, y_train, x_val=None, y_val=None, epochs=10, loss='mse'):
        m = x_train.shape[0]
        for epoch in range(epochs):
            tot_loss = 0.0
            correct = 0
            for i in range(m):
                x = x_train[i]
                y = y_train[:, i].reshape(-1, 1)
                output = self.forward_propagation(x)
                self.backpropagation(output, y, loss=loss)

                if loss == 'cross_entropy':
                    eps = 1e-8
                    tot_loss += -np.sum(y * np.log(output + eps))
                else:
                    tot_loss += np.mean((output - y) ** 2)

                if np.argmax(output) == np.argmax(y):
                    correct += 1

            avg_loss = tot_loss / m
            acc = correct / m * 100
            log = f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Train Acc: {acc:.1f}%"

            if x_val is not None and y_val is not None:
                val_acc = self.evaluate_CNN(x_val, y_val)
                log += f" - Val Acc: {val_acc:.1f}%"

            print(log)

    def evaluate_CNN(self, x, y):
        correct = 0
        for i in range(x.shape[0]):
            output = self.forward_propagation(x[i])
            if np.argmax(output) == np.argmax(y[:, i]):
                correct += 1
        return correct / x.shape[0] * 100
