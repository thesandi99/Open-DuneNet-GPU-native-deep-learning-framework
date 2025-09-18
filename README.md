# DuneNet: A High-Performance Neural Network with Residual Connections

DuneNet is a minimalist, GPU-accelerated neural network built from scratch in Python using **CuPy**. It features a powerful and elegant architecture centered around a **skip connection**, a technique that enables deeper, more effective learning. This project serves as a demonstration of core neural network principles, including modern weight initialization, activation functions, and a from-scratch implementation of the Adam optimizer.

## Core Features

*   **GPU Acceleration:** All operations are implemented with CuPy to run at high speed on NVIDIA GPUs.
*   **Skip-Connection Architecture:** The core `MyAGIModel` combines the output of a processing block with the original input, preventing information loss and improving gradient flow. This is inspired by the principles behind groundbreaking architectures like ResNet.
*   **Modern Techniques:** Implements best practices like **He Initialization** for weights and the **Leaky ReLU** activation function to prevent the "dying ReLU" problem.
*   **From-Scratch Adam Optimizer:** A complete implementation of the Adam optimization algorithm, demonstrating a fundamental understanding of model training.
*   **Modular Design:** The code is cleanly separated into logical components (`Dune` block, `HeadClassifier`, `Optimizer`), making it easy to understand, maintain, and extend.

---

## How It Works: The Architecture

The power of DuneNet lies in its data flow. Instead of a simple sequential path, it provides a "shortcut" for the original data to reach the final decision-making layer.

The process is as follows:

1.  **Input (`X`)** is fed into the main processing block, `Dune`.
2.  The **`Dune` block**, a two-layer network, creates a set of high-level, abstract features from the input. Let's call this `dune_out`.
3.  **The Skip Connection:** The model then concatenates the processed features (`dune_out`) with the **original, untouched input (`X`)**.
4.  This **combined vector** is fed into the final `HeadClassifier`, which produces the model's output.

This architecture ensures that the final layer has access to both the raw, detailed information from the original input and the intelligent, abstract features created by the network.

---

## The Math Behind the Model

DuneNet is built on fundamental calculus and linear algebra concepts. Here are the key formulas used:

### Forward Propagation

*   **Linear Layer:**
    $$ Z = X \cdot W + B $$
*   **Leaky ReLU Activation:**
    $$ \text{LeakyReLU}(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \le 0 \end{cases} $$
    (where `α` is a small constant, typically 0.01)
*   **Loss Function (Mean Squared Error):**
    $$ \mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} (y_{\text{pred}, i} - y_{\text{true}, i})^2 $$

### Backpropagation (Gradient Calculation)

*   **Derivative of MSE Loss:**
    $$ \frac{\partial \mathcal{L}}{\partial y_{\text{pred}}} = \frac{2}{N} (y_{\text{pred}} - y_{\text{true}}) $$
*   **Derivative of Leaky ReLU:**
    $$ \frac{d}{dx}\text{LeakyReLU}(x) = \begin{cases} 1 & \text{if } x > 0 \\ \alpha & \text{if } x \le 0 \end{cases} $$
Gradients for weights and biases are calculated using the chain rule, propagating the error backward through the network.

### Adam Optimizer

The Adam optimizer uses moving averages of the gradient and its squared value to adapt the learning rate for each parameter.

1.  **Update biased first moment estimate (momentum):**
    $$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t $$
2.  **Update biased second raw moment estimate (adaptive learning rate):**
    $$ v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 $$
3.  **Compute bias-corrected estimates:**
    $$ \hat{m}_t = \frac{m_t}{1 - \beta_1^t} $$
    $$ \hat{v}_t = \frac{v_t}{1 - \beta_2^t} $$
4.  **Update parameters:**
    $$ \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} $$

---

## How to Use

```python
import cupy as cp

# 1. Define model dimensions
input_size = 784  # e.g., for a 28x28 image
hidden_size = 512
output_size = 10  # e.g., for 10 classes

# 2. Create the model and optimizer
model = MyAGIModel(input_size, hidden_size, output_size)
optimizer = AdamOptimizer(model.params, learning_rate=0.001)

# 3. Create dummy data 
batch_size = 64
X_batch = cp.random.randn(batch_size, input_size)
y_batch = cp.random.randn(batch_size, output_size)

# Training Loop
# 4. Forward pass
predictions = model.forward(X_batch)

# 5. Calculate loss
loss = mean_squared_error(predictions, y_batch)
print(f"Loss: {loss.item()}")

# 6. Backward pass
d_loss = mean_squared_error_derivative(predictions, y_batch)
model.backward(d_loss)

# 7. Update weights
all_gradients = model.get_all_grads()
optimizer.step(all_gradients)
```

## Dependencies
*   [CuPy](https://cupy.dev/) (a NumPy/SciPy-compatible array library for GPU-accelerated computing)

# Future Model Path's

```python

my-agi-project/
├── models/
│   ├── __init__.py
│   ├── base_model.py      
│   └── dune.py            # MyAGIModel classes
│   └── attention.py       # Future self-attention block
│
├── layers/
│   ├── __init__.py
│   ├── activations.py     # leaky_relu, relu, sigmoid, tanh
│   └── loss_functions.py  # mean_squared_error, cross_entropy
│
├── optimizers/
│   ├── __init__.py
│   └── adam.py            # AdamOptimizer class
│   └── sgd.py             # Future optimizers like SGD, RMSprop
│
├── data/
│   ├── __init__.py
│   └── data_loader.py     # Classes for loading and preprocessing datasets
│
├── configs/
│   └── dune_config.yml    # A YAML file for hyperparameters (lr, hidden_size, etc.)
│
├── scripts/
│   ├── train.py           # The main script to start a training job
│   └── evaluate.py        # A script to test a trained model
│
├── saved_models/
│   └── .gitkeep           # A placeholder to keep the directory in version control
│
├── .gitignore
├── README.md
└── requirements.txt

```