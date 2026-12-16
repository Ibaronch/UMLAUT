# UMLAUT 2.0.0: Unbiased Machine Learning Algorithm Using Topology

DOI:    [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.5772785.svg)](https://doi.org/10.5281/zenodo.5772785)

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
pip install numpy scipy
```

`UMLAUT.py` needs only `numpy` and `scipy`; the scripts in the `Examples` folder also use `pandas` and `matplotlib`:

```bash
pip install pandas matplotlib
```

**Where to put `UMLAUT.py`:** UMLAUT is a single file. Copy `UMLAUT.py` into your working folder, i.e. the folder of the
script that imports it (`from UMLAUT import umlaut`). To run the example scripts, copy it into the `Examples` folder
first:

```bash
cp UMLAUT.py Examples/
cd Examples
python ex1.py
```

Without this copy the scripts stop with `ModuleNotFoundError: No module named 'UMLAUT'`.

---

## Quick Start & Code Examples

For a more complete explanation of the various parameters see the documentation.md file.
For additional examples, see the examples in the "Examples" folder (copy `UMLAUT.py` there first, see above).

**Note on the size of the training set:** an input feature is used only if it has at least `3 × CLN` valid
(non-missing) values in the training set. If no feature satisfies this condition, the test instance is skipped and its
outputs keep their placeholder values (estimate 0 or `None`, uncertainty and feature weights -99).

### 1. Continuous Numerical Regression

```python
import numpy as np
from UMLAUT import umlaut

# 1. Prepare Training Data (M_ELE = 8 samples, N_DIM = 3 features)
# Features: [Feature_A, Feature_B, Feature_C]
AI = np.array([
    [1.5,  50.0,  1200.0],
    [1.8,  80.0,  3500.0],
    [1.6,  -99.0, 1800.0],  # Contains a missing value in Feature_B
    [1.9,  95.0,  4200.0],
    [1.4,  45.0,  950.0],
    [1.7,  65.0,  2500.0],
    [2.0,  105.0, 4800.0],
    [1.55, 55.0,  1500.0]
])

# Continuous Target Values (O_DIM = 1)
BI = np.array([4.2, 8.5, 5.1, 9.8, 3.5, 6.8, 11.0, 4.7])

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
```

### 2. Categorical Multi-Class Classification

```python
import numpy as np
from UMLAUT import umlaut

# 1. Prepare Training Data (M_ELE = 8 samples, N_DIM = 2 features)
AI = np.array([
    [1.5,  50.0],
    [1.8,  80.0],
    [1.6,  62.0],
    [1.9,  90.0],
    [1.55, 55.0],
    [1.85, 85.0],
    [1.65, 60.0],
    [1.75, 78.0]
])

# Categorical Discrete Labels ('yes' or 'no')
BI = np.array(['no', 'yes', 'no', 'yes', 'no', 'yes', 'no', 'yes'])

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
```

---

## Version history

### V2.0.0 — PyUMLAUT 2
Bug-fix release; it replaces the beta version 2.0.beta.
- `test=True` works also without `CLN`.
- `GETPDF=True` with `def_x_PDF=True` no longer fails.
- With several outputs, each PDF uses its own grid column (before, the PDFs of all the outputs after the first were
  zero).
- `IN_SCALINGS` accepts a 1D vector (needed by `Examples/ex3.py`).
- A warning reports the test instances skipped for lack of usable data.
- The examples in this README and in `documentation.md` work (their training sets were smaller than `3 × CLN`).
- `Examples`: `ex5.py` and `ex6.py` work also with pandas 3. The folder no longer contains a copy of `UMLAUT.py`: copy it
  there from the main folder to run the scripts.
- Version number in the code: `UMLAUT.Version` and `UMLAUT.__version__`; `python UMLAUT.py` prints it.

### V2.0.beta — PyUMLAUT
First Python version of the UMLAUT software (Baronchelli et al. 2021).

### V1.0 — Little snail
First release of the UMLAUT software (Baronchelli et al. 2021): IDL version (function), without particular effort to
optimize the code.

---

## Citation

If you use UMLAUT in a publication, please cite Baronchelli et al. (2021), "Identification of single spectral lines in
large spectroscopic surveys using UMLAUT: an Unsupervised Machine Learning Algorithm based on Unbiased Topology",
ApJS 257, 67 (arXiv:2111.01807), and the Zenodo DOI
[10.5281/zenodo.5772785](https://doi.org/10.5281/zenodo.5772785) (all versions; the page also gives the DOI of each version).
