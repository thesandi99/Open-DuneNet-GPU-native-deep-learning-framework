# feed forward and backward methods

import numpy as np

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, x * alpha)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)

def sigmoid(x):
    # Add clipping for numerical stability
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def binary_cross_entropy(y_pred, y_true):
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def binary_cross_entropy_derivative(y_pred, y_true):
    # Clip predictions to avoid division by zero
    y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
    return (y_pred - y_true) / (y_pred * (1 - y_pred) * len(y_true))

def softmax(x):
    """Numerically stable softmax activation function."""
    # Subtract max for numerical stability (prevents overflow)
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)

def categorical_cross_entropy(y_pred_probs, y_true_one_hot):
    """Categorical Cross-Entropy loss."""
    # Clip predictions to avoid log(0)
    y_pred_probs = np.clip(y_pred_probs, 1e-12, 1. - 1e-12)
    return -np.mean(np.sum(y_true_one_hot * np.log(y_pred_probs), axis=1))

def mean_squared_error(y_pred, y_true):
    """Measures the difference between two grids."""
    return np.mean((y_pred - y_true)**2)

def mean_squared_error_derivative(y_pred, y_true):
    """The gradient of the MSE loss."""
    return 2 * (y_pred - y_true) / y_pred.size

def calculate_accuracies(pred_grids, true_grids):
    """Calculates pixel-wise and grid-wise accuracy."""
    # Round predictions to nearest integer for color comparison
    pred_grids_rounded = np.round(pred_grids).astype(int)
    
    # Pixel accuracy
    pixel_correct = np.sum(pred_grids_rounded == true_grids)
    total_pixels = true_grids.size
    pixel_acc = (pixel_correct / total_pixels) * 100
    
    # Grid accuracy (all-or-nothing)
    grid_correct = 0
    for i in range(len(pred_grids)):
        if np.array_equal(pred_grids_rounded[i], true_grids[i]):
            grid_correct += 1
    grid_acc = (grid_correct / len(pred_grids)) * 100
    
    return pixel_acc, grid_acc

class Dune:
    """2-layer Neural Network."""
    def __init__(self, input_size, hidden_size):
        # Using hidden_size for output_size as it's an intermediate layer
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.B1 = np.zeros((1, hidden_size))
        
        self.W2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2. / hidden_size)
        self.B2 = np.zeros((1, hidden_size))
        
        self.params = [self.W1, self.B1, self.W2, self.B2]
        self.grads = [np.zeros_like(p) for p in self.params]

    def forward(self, X):
        """H = LeakyReLU(X @ W1 + B1) -> y = H @ W2 + B2"""
        self.X = X
        self.Z1 = self.X @ self.W1 + self.B1
        self.A1 = leaky_relu(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.B2
        return self.Z2

    def backward(self, d_loss_over_Z2):
        """
        Receives gradient from the next layer and propagates it backwards.
        d_loss_over_Z2 is the gradient of the final loss w.r.t the output of this layer.
        """
        m = self.X.shape[0]

        # Gradients for W2 and B2
        self.grads[3] = np.sum(d_loss_over_Z2, axis=0, keepdims=True) # dL/dB2
        self.grads[2] = self.A1.T @ d_loss_over_Z2 # dL/dW2
        
        # Propagate gradient back to A1
        d_loss_over_A1 = d_loss_over_Z2 @ self.W2.T
        
        # Propagate gradient through LeakyReLU
        d_loss_over_Z1 = d_loss_over_A1 * leaky_relu_derivative(self.Z1)

        # Gradients for W1 and B1
        self.grads[1] = np.sum(d_loss_over_Z1, axis=0, keepdims=True) # dL/dB1
        self.grads[0] = self.X.T @ d_loss_over_Z1 # dL/dW1
        
        # Return gradient for the previous layer (input X)
        d_loss_over_X = d_loss_over_Z1 @ self.W1.T
        return d_loss_over_X

class DuneIntermediate:
    """A simplified and corrected custom attention-like mechanism."""
    def __init__(self, input_size, intermediate_size):
        self.input_size = input_size
        self.intermediate_size = intermediate_size

        # Renamed to make purpose clearer
        self.W_query = np.random.randn(input_size, intermediate_size) * np.sqrt(2. / input_size)
        self.W_key = np.random.randn(input_size, intermediate_size) * np.sqrt(2. / input_size)
        self.W_out = np.random.randn(input_size, input_size) * np.sqrt(2. / input_size)

        self.params = [self.W_query, self.W_key, self.W_out]
        self.grads = [np.zeros_like(p) for p in self.params]

    def forward(self, X):
        self.X = X
        
        # Q = X @ W_q, K = X @ W_k
        self.Q = self.X @ self.W_query
        self.K = self.X @ self.W_key
        
        # Energy scores: E = Q @ K.T
        self.E = self.Q @ self.K.T
        
        # Attention weights: A = sigmoid(E)
        self.A = sigmoid(self.E / np.sqrt(self.intermediate_size)) # Scaled for stability
        
        # Apply attention to a linear transformation of X
        # Output = A @ (X @ W_out)
        self.transformed_X = self.X @ self.W_out
        self.output = self.A @ self.transformed_X
        
        return self.output

    def backward(self, d_loss_over_output):
        # Gradient for W_out
        self.grads[2] = self.X.T @ (self.A.T @ d_loss_over_output)

        # Propagate gradient back to A and transformed_X
        d_loss_over_A = d_loss_over_output @ self.transformed_X.T
        d_loss_over_transformed_X = self.A.T @ d_loss_over_output

        # Propagate gradient through sigmoid
        d_loss_over_E = d_loss_over_A * sigmoid_derivative(self.E / np.sqrt(self.intermediate_size))
        d_loss_over_E /= np.sqrt(self.intermediate_size)

        # Propagate gradient back to Q and K
        d_loss_over_Q = d_loss_over_E @ self.K
        d_loss_over_K = d_loss_over_E.T @ self.Q

        # Gradient for W_query and W_key
        self.grads[0] = self.X.T @ d_loss_over_Q # dL/dW_query
        self.grads[1] = self.X.T @ d_loss_over_K # dL/dW_key

        # Propagate gradient back to input X
        d_loss_over_X_from_Q = d_loss_over_Q @ self.W_query.T
        d_loss_over_X_from_K = d_loss_over_K @ self.W_key.T
        d_loss_over_X_from_Wout = d_loss_over_transformed_X @ self.W_out.T
        
        return d_loss_over_X_from_Q + d_loss_over_X_from_K + d_loss_over_X_from_Wout


class HeadClassifier:
    """Combines inputs and classifies. Corrected and simplified."""
    def __init__(self, combined_input_size, output_size):
        self.fc = np.random.randn(combined_input_size, output_size) * np.sqrt(2. / combined_input_size)
        self.B = np.zeros((1, output_size))
        self.params = [self.fc, self.B]
        self.grads = [np.zeros_like(p) for p in self.params]

    def forward(self, X_combined):
        self.X_combined = X_combined
        self.output = self.X_combined @ self.fc + self.B
        return self.output

    def backward(self, d_loss_over_output):
        # Gradients for fc and B
        self.grads[1] = np.sum(d_loss_over_output, axis=0, keepdims=True) # dL/dB
        self.grads[0] = self.X_combined.T @ d_loss_over_output # dL/dfc
        
        # Propagate gradient back to the combined input
        d_loss_over_X_combined = d_loss_over_output @ self.fc.T
        return d_loss_over_X_combined


class AdamOptimizer:
    """Your Adam optimizer was well-implemented. No changes needed."""
    def __init__(self, all_params, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.params = all_params
        self.lr = learning_rate
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def step(self, all_grads):
        self.t += 1
        for i, (param, grad) in enumerate(zip(self.params, all_grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad**2)
            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)


class MyAGIModel:
    def __init__(self, input_size, hidden_size, intermediate_size, output_size):
        # The input to DuneIntermediate is the same as the main input
        self.dune_path = Dune(input_size, hidden_size)
        self.intermediate_path = DuneIntermediate(input_size, intermediate_size)
        
        # The head classifier takes the concatenated output of the two paths
        combined_size = hidden_size + input_size # output of Dune + output of DuneIntermediate
        self.head = HeadClassifier(combined_size, output_size)
        
        # Collect all parameters and gradients
        self.params = self.dune_path.params + self.intermediate_path.params + self.head.params
        self.grads = self.dune_path.grads + self.intermediate_path.grads + self.head.grads

    def forward(self, X):
        # Pass input through both paths
        dune_out = self.dune_path.forward(X)
        inter_out = self.intermediate_path.forward(X)

        # Combine the outputs
        self.combined_out = np.concatenate((dune_out, inter_out), axis=1)

        # Pass through the final head
        final_raw_output = self.head.forward(self.combined_out)
        return final_raw_output

    def backward(self, d_loss_over_final_output):
        # Backprop through the head
        d_loss_over_combined = self.head.backward(d_loss_over_final_output)

        # Split the gradient for the two paths
        dune_hidden_size = self.dune_path.W2.shape[1]
        d_loss_over_dune_out = d_loss_over_combined[:, :dune_hidden_size]
        d_loss_over_inter_out = d_loss_over_combined[:, dune_hidden_size:]

        # Backprop through both paths
        d_loss_over_X1 = self.dune_path.backward(d_loss_over_dune_out)
        d_loss_over_X2 = self.intermediate_path.backward(d_loss_over_inter_out)
        
        # The total gradient w.r.t X is the sum from both paths
        return d_loss_over_X1 + d_loss_over_X2

    def get_all_grads(self):
        # Helper to collect gradients from all sub-modules
        return self.dune_path.grads + self.intermediate_path.grads + self.head.grads