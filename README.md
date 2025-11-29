# Polynomial Regression Model

A Python implementation of polynomial regression with degree comparison, demonstrating how different polynomial degrees fit complex non-linear data.

## Overview

This project implements polynomial regression to fit a complex 8th-degree polynomial function with added noise. The model iterates through polynomial degrees 1-7 to visualize how different degrees approximate the underlying data pattern.

## Features

- **Synthetic Dataset Generation**: Creates a custom 8th-degree polynomial with random noise
- **Multi-Degree Training**: Automatically trains models from degree 1 to 7
- **Feature Scaling**: Implements StandardScaler for improved model performance
- **Visualization**: Generates scatter plots comparing predictions vs actual data for each degree

## Dataset

The synthetic dataset is generated using the following polynomial function:

```
Y = 1.3X⁸ - 1.4X⁷ - 0.8X⁶ + 0.6X⁵ - 0.3X⁴ + 0.5X³ + 1.2X² - 0.6X + noise
```

- **Sample Size**: 50 data points
- **Input Range**: Random values between 0 and 1
- **Noise**: Small random noise added for realism

## Requirements

```bash
numpy
matplotlib
scikit-learn
```

## Installation

```bash
pip install numpy matplotlib scikit-learn
```

## Usage

Simply run the script to:
1. Generate and visualize the synthetic dataset
2. Train polynomial regression models of degrees 1-7
3. Display prediction plots for each degree

```python
python polynomial_regression.py
```

## Code Structure

### 1. Data Generation
```python
X = np.random.rand(50,1)
Y = (1.3*(X**8) - 1.4*(X**7) - ... + noise)
```

### 2. Model Training Loop
For each polynomial degree (1-7):
- Transform features using `PolynomialFeatures`
- Standardize features using `StandardScaler`
- Train `LinearRegression` model
- Generate predictions and visualize results

### 3. Visualization
Each iteration produces a scatter plot showing:
- **Blue dots**: Actual data points
- **Orange dots**: Model predictions

## Key Components

| Component | Purpose |
|-----------|---------|
| `PolynomialFeatures` | Generates polynomial and interaction features |
| `StandardScaler` | Normalizes features to improve convergence |
| `LinearRegression` | Fits linear model to polynomial features |

## Expected Results

- **Lower degrees (1-3)**: Underfitting - model too simple to capture complexity
- **Mid degrees (4-6)**: Better fit - captures general pattern
- **Higher degrees (7+)**: Potential overfitting - may fit noise

## Learning Objectives

This project demonstrates:
- How polynomial regression extends linear regression for non-linear relationships
- The impact of polynomial degree on model fit
- Feature engineering through polynomial transformations
- The importance of feature scaling in regression

## Future Improvements

- [ ] Add R² score and MSE metrics for each degree
- [ ] Implement train/test split for validation
- [ ] Add cross-validation for optimal degree selection
- [ ] Create side-by-side comparison plot
- [ ] Export best model for deployment

## License

MIT License

## Author

Your Name

## Acknowledgments

Built using scikit-learn's polynomial features and linear regression modules.
