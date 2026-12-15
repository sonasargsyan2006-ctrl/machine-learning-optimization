# Machine Learning Optimization

A collection of Python implementations and practical experiments exploring optimization algorithms used in Machine Learning and Deep Learning.

## Overview

This repository demonstrates how different gradient-based optimization algorithms work and how they influence the training and convergence process of machine learning models.

The main goal is to explore the underlying principles of different optimizers, compare their behavior, and understand their practical applications in Machine Learning.

## Algorithms Covered

- **Gradient Descent (GD)** — A classic implementation of gradient-based optimization.
- **Stochastic Gradient Descent (SGD)** — An optimization method that updates model parameters using individual training samples.
- **Moving Average** — Exponentially Weighted Moving Average (EWMA).
- **Momentum** — Gradient Descent with momentum to reduce oscillations and accelerate convergence.
- **RMSprop** — An adaptive learning rate optimization algorithm.
- **Adam** — An adaptive optimization algorithm combining Momentum and RMSprop concepts.
- **TensorFlow Optimization** — Practical implementation of built-in TensorFlow/Keras optimizers.

## Project Structure

```text id="qv6c1n"
machine-learning-optimization/
├── README.md
└── optimizers_code/
    ├── README.md
    ├── s02_gd.py
    ├── s03_sgd.py
    ├── s04_ma.py
    ├── s05_momentum.py
    ├── s06_rmsprop.py
    ├── s07_adam.py
    ├── s08_compare.py
    ├── s09_guidelines.py
    └── s10_tf.py
```

## Technologies

- **Python** — Algorithm implementation.
- **NumPy** — Numerical computations.
- **Matplotlib** — Data visualization and plotting results.
- **TensorFlow** — Deep learning optimization implementations.

## Setup and Run Instructions

### 1. Clone the repository

```bash id="m3zq6h"
git clone https://github.com/sonasargsyan2006-ctrl/machine-learning-optimization.git
```

### 2. Navigate to the project directory

```bash id="p8h5vu"
cd machine-learning-optimization/optimizers_code
```

### 3. Install dependencies

```bash id="f6k3wb"
pip install numpy matplotlib tensorflow
```

### 4. Run an optimization script

For example:

```bash id="n2r8jc"
python s02_gd.py
```

You can also run other scripts individually:

```bash id="b5x7dy"
python s03_sgd.py
python s04_ma.py
python s05_momentum.py
python s06_rmsprop.py
python s07_adam.py
python s08_compare.py
python s09_guidelines.py
python s10_tf.py
```

**Note:** Make sure Python and pip are installed on your system. Additional dependencies may be required depending on the implementation of individual scripts.

## Learning Objectives

- Understand the fundamentals of gradient-based optimization.
- Explore different optimization strategies.
- Compare the behavior of various optimizers.
- Understand the relationship between learning rates and convergence.
- Apply optimization algorithms in practical Machine Learning experiments.

## Author

**Sona Sargsyan**

Information Systems Student | Machine Learning & AI

[GitHub Profile](https://github.com/sonasargsyan2006-ctrl)
