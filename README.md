# UMLAUT: Unbiased Machine Learning Algorithm Using Topology
DOI: 10.5281/zenodo.21418160 
A highly optimized NumPy/SciPy implementation of the **UMLAUT** framework, originally conceptualized by **Ivano Baronchelli et al. (2021)**. 

UMLAUT is a versatile, non-parametric multi-dimensional statistical engine designed to solve complex Estimation (Regression) and Classification tasks. Unlike standard $k$-Nearest Neighbors ($k$-NN) frameworks that treat all features equally, UMLAUT implements an intelligent auto-tuning heuristic that dynamically computes customized dimension-scaling weights for every single evaluation point on the fly.

---

## 🚀 Key Features

* **Component-Wise Rank Scaling:** Automatically normalizes features into uniform cumulative percentile ranks, preventing variables with large absolute magnitudes from overpowering smaller, highly predictive metrics.
* **Iterative Dimensional Weight Optimization:** Evaluates local target dispersion ($\sigma$) within a dynamically adapted neighborhood and iteratively optimizes feature exponents to maximize predictive power.
* **Robust Missing Data Handling:** Built-in "No-Value-Vector" (`NVV`) masking safely ignores corrupted, unmeasured, or missing attributes without compromising data structural integrity.
* **Dual Pipeline Scope:** Fully equipped to handle continuous coordinate approximations (`regression`) and categorical multi-class boundary partitions (`classification`).
* **Advanced Diagnostics:** Extracts localized uncertainty distributions, optimized feature priorities, and empirical Probability Density Functions (PDF).

---

## 🛠️ Installation & Requirements

Ensure you have a modern Python environment (>= 3.8) with `numpy` and `scipy` installed.

```bash
pip install numpy scipy pandas matplotlib


Quick Start & Code Examples
----------
For a more complete explanation of the various parameters see the documentation.md file.
For additional examples, see the examples in the "Examples" folder.

1. Continuous Numerical Regression

import numpy as np
from UMLAUT import umlaut

# 1. Prepare Training Data (M_ELE = 5 samples, N_DIM = 3 features)
# Features: [Feature_A, Feature_B, Feature_C]
AI = np.array([
    [1.5,  50.0,  1200.0],
    [1.8,  80.0,  3500.0],
    [1.6,  -99.0, 1800.0],  # Contains a missing value in Feature_B
    [1.9,  95.0,  4200.0],
    [1.4,  45.0,  950.0]
])

# Continuous Target Values (O_DIM = 1)
BI = np.array([4.2, 8.5, 5.1, 9.8, 3.5])

# 2. Prepare Test Instances (L_ELE = 1 sample)
AO = np.array([[1.75, 75.0, 2900.0]])

# 3. Define the No-Value-Vector placeholder
NVV = np.array([-99.0, -99.0, -99.0])

# 4. Run UMLAUT Regression
predictions, uncertainties, feature_weights, *rest = umlaut(
    AI=AI, BI=BI, AO=AO, NVV=NVV,
    CLN=2,                      # Number of closest neighbors
    scope="regression", 
    AVERAGE="weighted"          # Distance-weighted average
)

print("--- REGRESSION RESULTS ---")
print(f"Estimated Target : {predictions[0]:.4f}")
print(f"Local Uncertainty: {uncertainties[0]:.4f}")
print(f"Optimized Feature Weights: {feature_weights[0]}")


2. Categorical Multi-Class Classification

import numpy as np
from UMLAUT import umlaut

# 1. Prepare Training Data
AI = np.array([
    [1.5,  50.0],
    [1.8,  80.0],
    [1.6,  62.0],
    [1.9,  90.0]
])

# Categorical Discrete Labels ('yes' or 'no')
BI = np.array(['no', 'yes', 'no', 'yes'])

# 2. Test Instance
AO = np.array([[1.72, 74.0]])
NVV = np.array([-99.0, -99.0])
allowed_classes = np.array(['yes', 'no'])

# 3. Run UMLAUT Classification
predicted_class, local_unc, weights, class_probs, *rest = umlaut(
    AI=AI, BI=BI, AO=AO, NVV=NVV,
    CLN=2,
    scope="classification",
    AVERAGE="mode",             # Absolute majority voting
    CLAS_VECT=allowed_classes,
    BAL=True                    # Enable class frequency balancing
)

print("--- CLASSIFICATION RESULTS ---")
print(f"Predicted Class : {predicted_class[0]}")
print(f"Confidence Map  : {dict(zip(allowed_classes, class_probs[0]))}")

