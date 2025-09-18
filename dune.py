# dune orignal

# special "skip connection" architecture

import cupy as cp

def leaky_relu(x, alpha=0.01):
    """Leaky Rectified Linear Unit activation function."""
    return cp.where(x > 0, x, x * alpha)

def leaky_relu_derivative(x, alpha=0.01):
    """Derivative of the Leaky ReLU function."""
    return cp.where(x > 0, 1, alpha)

def mean_squared_error(y_pred, y_true):
    """Calculates the mean squared error loss."""
    return cp.mean((y_pred - y_true)**2)

def mean_squared_error_derivative(y_pred, y_true):
    """Calculates the derivative of the mean squared error loss."""
    # The derivative is 2 * (y_pred - y_true), but we average it over the batch size and output size
    return 2 * (y_pred - y_true) / y_pred.size

class Dune:
    """A two-layer feed-forward block that serves as the main processing path."""
    def __init__(self, input_size, hidden_size):
        # Initialize weights 
        self.W1 = cp.random.randn(input_size, hidden_size) * cp.sqrt(2. / input_size)
        self.B1 = cp.zeros((1, hidden_size))
        
        self.W2 = cp.random.randn(hidden_size, hidden_size) * cp.sqrt(2. / hidden_size)
        self.B2 = cp.zeros((1, hidden_size))
        
        self.params = [self.W1, self.B1, self.W2, self.B2]
        self.grads = [cp.zeros_like(p) for p in self.params]

    def forward(self, X):
        """Performs the forward pass through the block."""
        self.X = X
        
        # First linear layer
        self.Z1 = self.X @ self.W1 + self.B1
        self.A1 = leaky_relu(self.Z1)
        
        # Second linear layer
        self.Z2 = self.A1 @ self.W2 + self.B2
        return self.Z2

    def backward(self, d_loss_over_Z2):
        """Performs backpropagation to calculate gradients for this block."""
        # Gradients for W2 and B2
        self.grads[3] = cp.sum(d_loss_over_Z2, axis=0, keepdims=True)  # grad for B2
        self.grads[2] = self.A1.T @ d_loss_over_Z2                     # grad for W2

        # Propagate gradient back to the activation A1
        d_loss_over_A1 = d_loss_over_Z2 @ self.W2.T
        # Propagate gradient through the Leaky ReLU activation
        d_loss_over_Z1 = d_loss_over_A1 * leaky_relu_derivative(self.Z1)
        
        # Gradients for W1 and B1
        self.grads[1] = cp.sum(d_loss_over_Z1, axis=0, keepdims=True)  # grad for B1
        self.grads[0] = self.X.T @ d_loss_over_Z1                     # grad for W1
        
        # Return the gradient with respect to the input X, to be passed to the previous layer (if any)
        return d_loss_over_Z1 @ self.W1.T

class HeadClassifier:
    """A final linear layer to produce the output grid."""
    def __init__(self, combined_input_size, output_size):
        # Initialize weights for the final output layer
        self.fc = cp.random.randn(combined_input_size, output_size) * cp.sqrt(2. / combined_input_size)
        self.B = cp.zeros((1, output_size))
        
        self.params = [self.fc, self.B]
        self.grads = [cp.zeros_like(p) for p in self.params]

    def forward(self, X_combined):
        """Performs the forward pass to get the final flattened grid prediction."""
        self.X_combined = X_combined
        self.output = self.X_combined @ self.fc + self.B
        return self.output

    def backward(self, d_loss_over_output):
        """Performs backpropagation for the final layer."""
        # Gradients for the final layer weights (fc) and biases (B)
        self.grads[1] = cp.sum(d_loss_over_output, axis=0, keepdims=True) # grad for B
        self.grads[0] = self.X_combined.T @ d_loss_over_output            # grad for fc
        
        # Return the gradient with respect to the combined input, to be propagated back
        return d_loss_over_output @ self.fc.T

class AdamOptimizer:
    """Implements the Adam optimization algorithm."""
    def __init__(self, all_params, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.params = all_params
        self.lr = learning_rate
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        # First moment vector (momentum)
        self.m = [cp.zeros_like(p) for p in self.params]
        # Second moment vector (adaptive learning rate)
        self.v = [cp.zeros_like(p) for p in self.params]
        self.t = 0

    def step(self, all_grads):
        """Performs a single optimization step (parameter update)."""
        self.t += 1
        for i, (param, grad) in enumerate(zip(self.params, all_grads)):
            # Update biased first and second moment estimates
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad**2)
            
            # Compute bias-corrected moment estimates
            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)
            
            # Update parameters
            param -= self.lr * m_hat / (cp.sqrt(v_hat) + self.epsilon)

class MyAGIModel:
    """The main model class that wires all components together."""
    def __init__(self, input_size, hidden_size, output_size):
        self.dune_path = Dune(input_size, hidden_size)
        
        # The head will receive both the processed features and the original input
        # This is a skip connection, which is a very powerful technique
        combined_size = hidden_size + input_size
        self.head = HeadClassifier(combined_size, output_size)
        
        # Collect all parameters from all components for the optimizer
        self.params = self.dune_path.params + self.head.params

    def forward(self, X):
        """Defines the data flow through the model."""
        
        dune_out = self.dune_path.forward(X)
        self.combined_out = cp.concatenate((dune_out, X), axis=1)
        return self.head.forward(self.combined_out)

    def backward(self, d_loss_over_final_output):
        """Defines the backward flow of gradients."""
        # Backpropagate through the head
        d_loss_over_combined = self.head.backward(d_loss_over_final_output)
        dune_hidden_size = self.dune_path.W2.shape[1]
        d_loss_over_dune_out = d_loss_over_combined[:, :dune_hidden_size]
        d_loss_over_X_from_skip = d_loss_over_combined[:, dune_hidden_size:]
        d_loss_over_X_from_dune = self.dune_path.backward(d_loss_over_dune_out)
        
        # The total gradient for X is the sum from both paths (main path + skip connection)
        return d_loss_over_X_from_dune + d_loss_over_X_from_skip

    def get_all_grads(self):
        """Collects all gradients from all components."""
        return self.dune_path.grads + self.head.grads
