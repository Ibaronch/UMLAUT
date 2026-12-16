# UMLAUT.py 2.0.0 — Full Parameter Reference & Usage Guide

This document provides an exhaustive, production-grade manual for `UMLAUT.py`. It covers data dimensionality constraints, every input/output variable, mathematical behaviors, and fully functional integration blueprints.

---

## 📐 1. Dimensionality Matrix & Constants

Before configuring parameters, you must ensure your input arrays strictly adhere to these four dimensionality barriers:

*   **$M_{ELE}$ (Training Set Instances):** Total number of row records in the training library.
*   **$N_{DIM}$ (Input Feature Space):** Total number of columns (independent variables) shared identically by both training (`AI`) and test (`AO`) matrices.
*   **$L_{ELE}$ (Test Set Instances):** Total number of evaluation points that require destination mapping/predictions.
*   **$O_{DIM}$ (Target Output Space):** Total number of dependent dimensions simultaneously evaluated (e.g., coordinates, multi-class flags).

---

## 🛠️ 2. Comprehensive Input Parameter Reference

### `AI`
*   **Type:** `array_like` (Float)
*   **Shape:** $(M_{ELE}, N_{DIM})$
*   **Description:** The complete matrix of input features characterizing the Training Set library.

### `BI`
*   **Type:** `array_like` (Float for Regression / String or Object for Classification)
*   **Shape:** $(M_{ELE}, O_{DIM})$
*   **Description:** The historical target variables matrix of the Training Set. If a 1D vector is passed, the engine internally up-shapes it into a 2D single-column matrix.

### `AO`
*   **Type:** `array_like` (Float)
*   **Shape:** $(L_{ELE}, N_{DIM})$
*   **Description:** The Input Features Matrix for the Test Dataset containing the features of the samples whose target parameters are completely unknown.

### `NVV`
*   **Type:** `array_like` (Float)
*   **Shape:** $(N_{DIM},)$
*   **Description:** The "No-Value Vector". Contains arbitrary specific placeholder values (e.g., `-99.0`) indicating missing, corrupted, or unmeasured data points within specific columns. UMLAUT ignores these points during math queries.

### `CLN`
*   **Type:** `int`, optional
*   **Default:** `int((M_ELE / 50) + 1)`
*   **Description:** Closest Neighbors Number. Defines the neighborhood search depth allocated globally around test targets.
*   **Note:** An input feature is used only if it has at least `3 × CLN` valid (non-missing) values in the training set. Test instances for which no feature satisfies this condition are skipped: their outputs keep the placeholder values (estimate 0 or `None`, uncertainty and feature weights -99) and a warning reports how many instances were skipped.

### `MIN_CLN`
*   **Type:** `int`, optional
*   **Default:** Equal to `CLN`
*   **Description:** The minimum neighbor floor threshold allowed when adaptive optimization reduces searching windows.

### `TYPE_CLN`
*   **Type:** `str`, optional (Choices: `'fixed'`, `'min_max'`)
*   **Default:** `'fixed'`
*   **Description:** Neighborhood window scaling rules:
    *   `'fixed'`: Neighborhood size is static and locked to `CLN`.
    *   `'min_max'`: Shrinks the evaluation window toward `MIN_CLN` dynamically if localized subset variances remain underneath global limits. (Enforced as `'fixed'` in classification).

### `AVERAGE`
*   **Type:** `str`, optional
*   **Default:** `'mean'` (Regression) / `'mode'` (Classification)
*   **Description:** The mathematical reconstruction operator used to compile nearest neighborhood responses:
    *   **Regression Choices:** 
        *   `'mean'`: Standard arithmetic average.
        *   `'median'`: Statistical median (robust against severe local anomalies).
        *   `'weighted'`: Distance-weighted average decaying via a Gaussian profile.
        *   `'fit'`: Solves a local multivariate linear regression model using a hyperplane fitted directly over the closest neighbors.
    *   **Classification Choices:**
        *   `'mode'`: Standard majority voting system across isolated neighbors.
        *   `'weighted'`: Distance-weighted vote accumulation favoring closer matches.

### `test`
*   **Type:** `bool`, optional
*   **Default:** `False`
*   **Description:** Self-Test Flag. Set to `True` if evaluating the Training Set against itself. It forces the algorithm to ignore the 0-th closest item (which would be the identity match itself), avoiding trivial over-fitting contamination. To compensate, `CLN` (given or default) is internally increased by 1.

### `fit_thresh`
*   **Type:** `float`, optional
*   **Default:** `None`
*   **Description:** Safety multiplier constraint used exclusively during `AVERAGE='fit'`. If the local linear matrix inversion yields an unstable projection exceeding `fit_thresh * standard_deviation`, the engine safely rolls back to `'weighted'`.

### `scope`
*   **Type:** `str`, optional (Choices: `'regression'`, `'classification'`)
*   **Default:** `'regression'`
*   **Description:** Determines whether the pipeline processes continuous spatial metrics or discrete labels.

### `CLAS_VECT`
*   **Type:** `array_like`, optional
*   **Default:** `None` (Self-generates using `np.unique(BI)`)
*   **Description:** Explicit collection containing every discrete allowed class string flag.

### `BAL`
*   **Type:** `bool`, optional
*   **Default:** `False`
*   **Description:** Class Balancing Switch. If `True`, it weights votes inversely proportional to their overall baseline frequency in the training library, preventing highly skewed majority classes from crushing rare event classes.

### `GETPDF`
*   **Type:** `bool`, optional
*   **Default:** `False`
*   **Description:** Flag to compute and extract the complete empirical Probability Density Function (PDF) profile for the continuous outputs (Regression only).

### `def_x_PDF`
*   **Type:** `bool`, optional
*   **Default:** `False`
*   **Description:** If `True`, forces the automatic distribution of a uniform 100-point linear coordinate system spanning the global min-max boundaries found in `BI` (one grid column per output), even if `X_PDF` is given. The same default grid is used when `X_PDF` is not given.

### `X_PDF`
*   **Type:** `array_like`, optional
*   **Default:** `None`
*   **Description:** Custom-defined coordinate system grid layout passed by the user to bin and map the calculated PDF curves. Either one column shared by all the outputs, or one column per output (shape: grid points × $O_{DIM}$).

### `PSM`
*   **Type:** `int`, optional
*   **Default:** `None`
*   **Description:** PDF Smoothing Parameter. Specifies the window size for a moving average convolution filter to smooth the generated PDF profiles.

### `SO_TYPE`
*   **Type:** `str`, optional (Choices: `'sigma'`, `'perc'`, `'mix'`)
*   **Default:** `'sigma'`
*   **Description:** Specifies how estimation uncertainties are quantified:
    *   `'sigma'`: Standard deviation of the target values in the neighborhood.
    *   `'perc'`: Maximum distance between the 50th percentile and the 16th/84th percentiles.
    *   `'mix'`: Arithmetic average of `'sigma'` and `'perc'`.

### `OPTIMIZE_DIM`
*   **Type:** `str`, optional (Choices: `'yes'`, `'no'`)
*   **Default:** `'yes'`
*   **Description:** Enables or disables the core iterative dimensional exploration loop. (Forced to `'no'` in classification).

### `IN_SCALINGS`
*   **Type:** `array_like`, optional
*   **Default:** `None`
*   **Description:** Custom initialization matrix of shape $(N_{DIM}, O_{DIM})$ for feature exponent scaling factors. A 1D vector of $N_{DIM}$ values is applied to every output.

---

## 📤 3. Return Output Structures

UMLAUT returns a tuple containing exactly **7 objects**. If specific options are disabled, their corresponding slots return `None`.

1.  **`BO` (`ndarray`):** Target estimates matrix of shape $(L_{ELE}, O_{DIM})$.
2.  **`SO` (`ndarray`):** Prediction uncertainty metrics of shape $(L_{ELE}, O_{DIM})$.
3.  **`out_scalings` (`ndarray`):** Optimized feature weights selected per point, shaped $(L_{ELE}, N_{DIM}, O_{DIM})$.
4.  **`clas_prob` (`ndarray` or `None`):** Category probability distributions, shaped $(L_{ELE}, \text{Classes}, O_{DIM})$.
5.  **`clas_unc` (`ndarray` or `None`):** Category classification error bounds, shaped $(L_{ELE}, \text{Classes}, O_{DIM})$.
6.  **`pdf_outputs` (`ndarray` or `None`):** Evaluated continuous PDF curves matrix, shaped $(L_{ELE}, \text{GridPoints}, O_{DIM})$.
7.  **`X_PDF` (`ndarray` or `None`):** Real binned coordinates assigned to mapping structures.

---

## 💡 4. Advanced Production Example (Adaptive Local Fit with Missing Values)

This example utilizes UMLAUT's most sophisticated configurations: handling missing data (`-99.0`), applying adaptive neighborhood boundaries (`min_max`), and executing Local Linear Hyper-Plane Fitting (`fit`) with uncertainty mapping.

```python
import numpy as np
from UMLAUT import umlaut

# --- 1. SETUP SIMULATED EXPERIMENTAL DATA ---
# Let's create a training library (M_ELE = 14, N_DIM = 4)
# Each feature needs at least 3 x CLN = 12 valid values (see the note on CLN)
# Features: [Temperature, Pressure, Concentration, Humidity]
AI = np.array([
    [298.5,  1.0,   0.05,  45.0],
    [310.2,  1.5,   0.12,  55.0],
    [285.0,  0.8,   0.02,  -99.0],  # Missing humidity entry
    [325.4,  2.1,   0.25,  68.0],
    [290.1,  0.9,   0.04,  40.0],
    [305.7,  1.3,   0.10,  50.0],
    [318.9,  1.8,   0.20,  62.0],
    [300.0,  -99.0, 0.08,  48.0],   # Missing pressure entry
    [295.0,  0.95,  0.03,  43.0],
    [308.0,  1.4,   0.11,  53.0],
    [315.0,  1.7,   0.17,  59.0],
    [322.0,  2.0,   0.23,  65.0],
    [288.0,  0.85,  0.03,  42.0],
    [302.5,  1.15,  0.09,  49.0]
])

# Multi-dimensional targets (O_DIM = 2 continuous metrics, e.g., Yield %, Reaction Velocity)
BI = np.array([
    [78.2,  2.4],
    [85.4,  3.1],
    [69.1,  1.8],
    [92.8,  4.2],
    [72.5,  2.0],
    [81.0,  2.7],
    [89.3,  3.8],
    [76.0,  2.3],
    [74.8,  2.2],
    [83.6,  2.9],
    [87.5,  3.5],
    [91.2,  4.0],
    [70.9,  1.9],
    [79.6,  2.6]
])

# Test data instance needing a prediction (L_ELE = 1)
AO = np.array([[303.0, 1.2, 0.09, 52.0]])

# Define our missing value vector pattern
NVV = np.full(4, -99.0)

# --- 2. EXECUTE ADVANCED UMLAUT PIPELINE ---
BO, SO, out_scalings, _, _, pdf_outputs, x_bins = umlaut(
    AI=AI, BI=BI, AO=AO, NVV=NVV,
    CLN=4,                          # Search depth boundary
    MIN_CLN=2,                      # Allow shrinkage down to 2 items
    TYPE_CLN='min_max',             # Adaptive multi-scale neighborhood contraction
    AVERAGE='fit',                  # Local Linear Regression
    fit_thresh=2.5,                 # Stability gradient boundary fallback
    scope='regression',
    SO_TYPE='mix',                  # Combined Standard Deviation & Percentile Error
    OPTIMIZE_DIM='yes',             # Run iterative weight optimization
    GETPDF=True,                    # Extract explicit PDF distribution curves
    def_x_PDF=True                  # Auto-generate a 100-point uniform coordinate grid
)

# --- 3. PARSE AND DISPLAY DIAGNOSTICS ---
print("==================================================")
print("         UMLAUT INFERENCE ENGINE REPORT           ")
print("==================================================")
for target_idx in range(BI.shape[1]):
    print(f"\n🎯 Target Dimension {target_idx + 1}:")
    print(f"   ↳ Prediction (BO): {BO[0, target_idx]:.4f}")
    print(f"   ↳ Uncertainty (SO): {SO[0, target_idx]:.4f}")
    print(f"   ↳ Normalized Feature Scalings chosen:")
    print(f"     [Temp: {out_scalings[0, 0, target_idx]:.2f}, "
          f"Press: {out_scalings[0, 1, target_idx]:.2f}, "
          f"Conc: {out_scalings[0, 2, target_idx]:.2f}, "
          f"Humid: {out_scalings[0, 3, target_idx]:.2f}]")
    
    # Check the structural peak inside our generated PDF profile
    max_pdf_bin_idx = np.argmax(pdf_outputs[0, :, target_idx])
    pdf_peak_coordinate = x_bins[max_pdf_bin_idx, target_idx]
    print(f"   ↳ Empirical PDF Peak Location: {pdf_peak_coordinate:.4f}")
print("==================================================")
```
