# Character-Level Name Generator using a Feedforward Neural Network

A character-level neural network built from scratch in **PyTorch** by following Andrej Karpathy's *makemore* series and extending it through additional architecture experiments.

---

# Problem Statement

The objective of this project is to train a feedforward neural network that learns character-level patterns from a dataset of names and predicts the next character given the previous three characters.

The project was initially implemented as a baseline model and then progressively improved through architecture experiments while documenting every change and its impact on model performance.

# Name Generation

After training, the model generates new names by predicting one character at a time. Starting with an empty context (`...`), it repeatedly:

1. Converts the current context into embeddings.
2. Passes them through the trained neural network.
3. Computes probabilities for the next character using Softmax.
4. Samples the next character from the probability distribution.
5. Updates the context and repeats until the end-of-word token is generated.



---

# Technologies Used

- Python
- PyTorch
- NumPy

---

# Dataset

The dataset consists of names.

Each training sample is created using a context length (block size) of **3**, where the model learns to predict the next character from the previous three characters.

Example:

```text
Input : "cha"
Target: "t"
```

---

# Baseline Architecture

```text
Input Characters
        │
        ▼
Embedding Layer (28 → 4)
        │
        ▼
Flatten
        │
        ▼
Hidden Layer (120 neurons)
        │
      ReLU
        │
        ▼
Output Layer (28 classes)
```

---

# Baseline Model

The baseline model was implemented completely from scratch without using `nn.Linear` or optimizers.

The implementation includes:

- Manual forward propagation
- Manual backpropagation
- Manual gradient descent
- Embedding layer using `nn.Embedding`
- Cross Entropy Loss
- Training and validation logging

Several learning rates were experimented with before selecting the best performing configuration.

---

# Baseline Results

| Metric | Value |
|---------|------:|
| Training Loss | **2.1453** |
| Validation Loss | **2.1675** |

### Observation

The baseline model learned meaningful character relationships but quickly reached a plateau. Increasing the number of epochs produced only marginal improvements, indicating that the model capacity had become the limiting factor.

---

# Motivation for Improving the Architecture

To improve the model's representational capacity, the following architectural changes were introduced:

- Increased embedding dimension from **4 → 8**
- Added a second hidden layer
- Maintained **120 neurons** in both hidden layers

Initially, the deeper network was initialized using standard `torch.randn()` initialization.

This resulted in:

- exploding activations
- extremely large logits
- very high cross entropy loss
- unstable training (NaN losses)

The issue was resolved by replacing the initialization with **He (Kaiming) initialization**, which is specifically designed for ReLU activation functions.

---

# Upgraded Architecture

```text
Input Characters
        │
        ▼
Embedding Layer (28 → 8)
        │
        ▼
Flatten
        │
        ▼
Hidden Layer 1 (120 neurons)
        │
      ReLU
        │
        ▼
Hidden Layer 2 (120 neurons)
        │
      ReLU
        │
        ▼
Output Layer (28 classes)
```

---

# Upgraded Model

The upgraded model includes:

- 8-dimensional embeddings
- Two hidden layers
- ReLU activation
- He (Kaiming) weight initialization
- Manual forward propagation
- Manual backpropagation
- Manual gradient descent
- Training log for every experiment

---

# Results

| Metric | Baseline | Upgraded |
|--------|---------:|---------:|
| Embedding Dimension | 4 | 8 |
| Hidden Layers | 1 | 2 |
| Hidden Neurons | 120 | 120 + 120 |
| Weight Initialization | Standard `torch.randn` | He (Kaiming) |
| Training Loss | **2.1453** | **1.8975** |
| Validation Loss | **2.1675** | **1.9188** |
| Test Loss | — | **1.9184** |

---

# Final Observation

The upgraded architecture significantly outperformed the baseline model.

Increasing the embedding dimension, introducing a second hidden layer, and applying He (Kaiming) initialization improved both training and generalization performance.

The close agreement between the validation loss (**1.9188**) and test loss (**1.9184**) indicates that the final model generalizes well to unseen data without significant overfitting.

---

# Key Learnings

Throughout this project I gained hands-on experience with:

- Character-level language modeling
- Embedding layers
- Feedforward neural networks
- ReLU activation
- Cross Entropy Loss
- Backpropagation
- Gradient Descent
- Hyperparameter tuning
- Weight initialization
- He (Kaiming) initialization
- Training, validation and test evaluation
- Debugging exploding activations and unstable training

---

# Future Improvements

Possible future improvements include:

- Batch Normalization
- Learning Rate Scheduling
- Residual Connections
- Mini-batch Training
- Transformer-based language models
- Character-level RNN/LSTM models

---