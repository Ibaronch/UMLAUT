"""
===============================================================================
        UMLAUT (Unbiased Machine Learning Algorithm Using Topology)
===============================================================================
    Original Algorithm and IDL Engine by: Ivano Baronchelli (Jan 2021)
    Python Optimized Core: Fully compatible with NumPy & SciPy workflows.

OVERVIEW:
    UMLAUT is a non-parametric, multi-dimensional statistical framework designed
    to solve complex Estimation (Regression) and Classification problems. 
    Unlike standard k-Nearest Neighbors (k-NN) architectures that treat all 
    dimensions equally, UMLAUT implements an iterative Optimization Engine 
    that automatically rescales each input feature dimension. 

    By evaluating the localized dispersion (variance or standard deviation) of the 
    target variables within a selected neighborhood, UMLAUT dynamically determines 
    which input channels carry the highest predictive power for each specific 
    test evaluation point, tailoring individual custom feature-weights on the fly.

===============================================================================
    DIMENSIONALITY CONVENTIONS & MATHEMATICAL NOMENCLATURE:
===============================================================================
    M_ELE : The total number of rows (samples/instances) in the TRAINING SET.
            Represents the historical reference library available to the engine.
            
    N_DIM : The total number of columns (features/attributes/variables) in the 
            INPUT space (e.g., Height, Weight, Income, Foot Size). 
            Both Training inputs (AI) and Test inputs (AO) must share this size.
            
    L_ELE : The total number of rows (samples/instances) in the TEST SET.
            Represents the target evaluation dataset currently being predicted.
            
    O_DIM : The total number of output target parameters (labels or coordinates)
            to be simultaneously computed or predicted by the algorithm 
            (e.g., Book Score, Forearm Length).

===============================================================================
    DETAILED INPUT PARAMETERS SCHEMATICS:
===============================================================================
    AI : array_like Matrix of shape (M_ELE, N_DIM)
        The primary Input Matrix for the Training Dataset. Each column contains 
        a continuous numerical feature characterizing the training library.

    BI : array_like Matrix or Vector of shape (M_ELE, O_DIM)
        The Target Output Matrix for the Training Dataset. 
        - Under 'regression' scope: Contains float values (continuous variables).
        - Under 'classification' scope: Contains categorical discrete flags 
          or strings (e.g., 'yes', 'no').

    AO : array_like Matrix of shape (L_ELE, N_DIM)
        The Input Matrix for the Test Dataset containing the features of the 
        samples whose outputs are completely unknown and need to be estimated.

    NVV : array_like Vector of shape (N_DIM,)
        The "No-Value Vector". Contains arbitrary specific placeholder values 
        (e.g., -99.0) indicating missing, corrupted, or unmeasured data points 
        within specific columns. UMLAUT ignores these points during math queries.

    CLN : int, optional
        "Closest Neighbors Number". The target depth or number of nearest neighbors 
        to isolate around each test point. If omitted, it automatically defaults to:
        int((M_ELE / 50) + 1).
        An input feature is used only if it has at least 3*CLN valid (non-missing)
        values in the training set. Test instances for which no feature satisfies
        this condition are skipped: their outputs keep the placeholder values
        (estimate 0 or None, uncertainty and feature weights -99) and a warning
        reports how many instances were skipped.

    MIN_CLN : int, optional
        The lower limit threshold allowed for neighbor counting when the system is configured
        to use variable or adaptive neighborhood depths (TYPE_CLN='min_max').

    TYPE_CLN : str, optional (Choices: 'fixed' or 'min_max')
        - 'fixed': The neighborhood size is static and strictly locked to CLN.
        - 'min_max': Adaptive optimization loop that shrinks the neighborhood 
          window towards MIN_CLN if local variance remains underneath reference boundaries.

    AVERAGE : str, optional (Reconstruction Operator)
        - For 'regression' scope:
          * 'mean'     : Standard arithmetic average of the neighbors.
          * 'median'   : Statistical median (robust against severe local anomalies).
          * 'weighted' : Distance-weighted average decaying via a Gaussian profile.
          * 'fit'      : Solves a local multivariate linear regression model 
                         using a hyperplane fitted directly over the closest neighbors.
        - For 'classification' scope:
          * 'mode'     : Standard majority voting system across isolated neighbors.
          * 'weighted' : Distance-weighted vote accumulation favoring closer matches.

    test : bool, optional
        "Self-Test Flag". Set to True if evaluating the Training Set against itself. 
        It forces the algorithm to ignore the 0-th closest item (which would be 
        the identity match itself), avoiding trivial over-fitting contamination.
        To compensate, CLN (given or default) is internally increased by 1.

    fit_thresh : float, optional
        Safety multiplier constraint used exclusively during AVERAGE='fit'. If the 
        local linear matrix inversion yields an unstable projection exceeding 
        (fit_thresh * standard_deviation), the engine safely rolls back to 'weighted'.

    scope : str, optional (Choices: 'regression' or 'classification')
        Determines whether the problem behaves as a continuous numerical 
        approximation ('regression') or a discrete categorical separation ('classification').

    CLAS_VECT : array_like, optional
        Explicit vector of unique categorical label strings defined for classification 
        (e.g., ['yes', 'no']). If omitted, it self-generates using np.unique(BI).

    BAL : bool, optional
        "Class Balancing Switch". If True, it weights votes inversely proportional 
        to their overall baseline frequency in the training library, preventing 
        highly skewed majority classes from crushing rare event classes.

    GETPDF : bool, optional
        Flag to compute and extract the complete empirical Probability Density 
        Function (PDF) profile for the continuous outputs (Regression only).

    def_x_PDF : bool, optional
        If True, forces the automatic distribution of a uniform 100-point linear
        coordinate system spanning the global min-max boundaries found in BI
        (one grid column per output), even if X_PDF is given. The same default
        grid is used when X_PDF is not given.

    X_PDF : array_like, optional
        Custom-defined coordinate system grid layout passed by the user to bin
        and map the calculated PDF curves. Either one column shared by all the
        outputs, or one column per output (shape: grid points x O_DIM).

    PSM : int, optional
        "PDF Smoothing Parameter". Specifies the window size for a moving average 
        convolution filter to smooth the generated PDF profiles.

    SO_TYPE : str, optional (Choices: 'sigma', 'perc', 'mix')
        Specifies how estimation uncertainties are quantified:
        - 'sigma' : Standard deviation of the target values in the neighborhood.
        - 'perc'  : Maximum distance between the 50th percentile and the 16th/84th percentiles.
        - 'mix'   : Arithmetic average of 'sigma' and 'perc'.

    OPTIMIZE_DIM : str, optional (Choices: 'yes' or 'no')
        Enables or disables the core iterative dimensional exploration loop.

    IN_SCALINGS : array_like, optional of shape (N_DIM, O_DIM) or (N_DIM,)
        Custom initialization matrix for feature exponent scaling factors.
        A 1D vector of N_DIM values is applied to every output.

===============================================================================
    DETAILED RETURN VALUES SCHEMATICS:
===============================================================================
    BO : ndarray of shape (L_ELE, O_DIM)
        The Final Estimated Outputs Matrix. Contains calculated continuous float 
        values or decoded categorical class strings for every element in the Test Set.

    SO : ndarray of shape (L_ELE, O_DIM)
        The Uncertainty Matrix. Stores calculated data dispersions (errors) or 
        unweighted misclassification boundaries matching each prediction in BO.

    out_scalings : ndarray of shape (L_ELE, N_DIM, O_DIM)
        The Feature Weight Allocation Matrix. Reveals the final normalized scaling 
        factors chosen for each input dimension per evaluation point.

    clas_prob : ndarray or None
        Normalized posterior class assignment probabilities (Classification only).

    clas_unc : ndarray or None
        Normalized posterior class assignment uncertainties (Classification only).

    pdf_outputs : ndarray or None
        Normalized discrete empirical PDF distribution curves (Regression only).

    X_PDF : ndarray or None
        The exact coordinate array bins used to structure the returned pdf_outputs.

===============================================================================
    VERSIONING:
===============================================================================
    V2.0.beta --> V2.0.0 (Dec 16 2026)
    - test=True works also without CLN.
    - GETPDF=True with def_x_PDF=True no longer fails.
    - With several outputs, each PDF uses its own grid column (before, the PDFs
      of all the outputs after the first were zero).
    - IN_SCALINGS accepts a 1D vector (needed by Examples/ex3.py).
    - A warning reports the test instances skipped for lack of usable data.
    - Version number in the code (Version, __version__).

    V1.0 --> V2.0.beta (Jul 17 2026)
    - First Python version of UMLAUT (V1.0: IDL version, Dec 10 2021).
===============================================================================
"""

Name = "UMLAUT"
Version = "2.0.0"  # Major.Minor.Patch: major = incompatible changes; minor = new backward-compatible functions; patch = backward-compatible bug fixes
Years = "2021-2026"
Developer = "Ivano Baronchelli"
__version__ = Version

import numpy as np
from scipy.stats import mode
import warnings

def umlaut(
    AI, BI, AO, NVV, CLN=None, MIN_CLN=None, TYPE_CLN='fixed',
    AVERAGE=None, test=False, fit_thresh=None, scope='regression',
    CLAS_VECT=None, BAL=False, GETPDF=False, def_x_PDF=False,
    X_PDF=None, PSM=None, SO_TYPE='sigma', OPTIMIZE_DIM='yes',
    IN_SCALINGS=None
):
    # -----------------------------------------------------------------
    # STEP 1: TYPING STANDARDIZATION & INTERIOR STRUCTURAL SHAPING
    # -----------------------------------------------------------------
    # Ensure all coordinate arrays are correctly formatted as NumPy arrays
    AI = np.array(AI, dtype=float)
    AO = np.array(AO, dtype=float)
    BI = np.array(BI)
    NVV = np.array(NVV, dtype=float)
    
    # If the training target BI is passed as a 1D vector, expand it into a 2D column matrix
    if BI.ndim == 1:
        BI = BI[:, np.newaxis]
        
    # Extract structural constraints based on standardized dimension properties
    M_ELE, N_DIM = AI.shape  # M_ELE: Training Samples, N_DIM: Input Features
    L_ELE, _ = AO.shape      # L_ELE: Test Samples to process
    O_DIM = BI.shape[1]      # O_DIM: Target Output Parameters
    
    # Enforce lower-case uniform formatting across user configurations
    scope = scope.lower()
    SO_TYPE = SO_TYPE.lower()
    TYPE_CLN = TYPE_CLN.lower()
    
    # Enforce default settings if classification scope is requested
    if scope == 'classification':
        TYPE_CLN = 'fixed'
        OPTIMIZE_DIM = 'no'
        if AVERAGE is None:
            AVERAGE = 'mode'
    else:
        OPTIMIZE_DIM = OPTIMIZE_DIM.lower()
        if AVERAGE is None:
            AVERAGE = 'mean'
            
    AVERAGE = AVERAGE.lower()
    
    # Auto-calculate default neighborhood depth if undefined by user
    # (done before the self-test adjustment below, which needs a defined CLN)
    if CLN is None:
        CLN = int((M_ELE / 50) + 1)
        warnings.warn(f"CLN not defined. Assumed default CLN = {CLN}")

    # Adjust indexing boundaries if performing self-testing on training samples
    # to skip the 0-th nearest neighbor (which is the element itself)
    closest_idx = 1 if test else 0
    if test:
        CLN = CLN + 1

    if MIN_CLN is None:
        MIN_CLN = CLN
    if TYPE_CLN == 'fixed':
        MIN_CLN = CLN
        
    min_cln_eff = closest_idx + MIN_CLN
    
    # -----------------------------------------------------------------
    # STEP 2: PDF COORDINATE GRID INITIALIZATION (REGRESSION ONLY)
    # -----------------------------------------------------------------
    pdf_outputs = None
    if GETPDF and scope == 'regression':
        # Allocate default structural bins spanning min-max bounds if requested
        if X_PDF is None or def_x_PDF:
            n_pdf_points = 100
            X_PDF = np.zeros((n_pdf_points, O_DIM))
            for oo in range(O_DIM):
                bi_col = BI[:, oo].astype(float)
                X_PDF[:, oo] = np.linspace(np.min(bi_col), np.max(bi_col), n_pdf_points)
        else:
            X_PDF = np.array(X_PDF, dtype=float)
            if X_PDF.ndim == 1:
                X_PDF = X_PDF[:, np.newaxis]
        
        # Instantiate 3D destination matrix: (Test samples, Grid Coordinate points, Target Dimensions)
        pdf_outputs = np.zeros((L_ELE, X_PDF.shape[0], O_DIM))

    # Calculate global baseline target dispersions to use as optimization references
    sigma_compare = np.zeros(O_DIM)
    if scope == 'regression':
        for oo in range(O_DIM):
            bi_col = BI[:, oo].astype(float)
            p16, p84 = np.percentile(bi_col, [16, 84])
            perc_sigma = 0.5 * np.abs(p84 - p16)
            sigma_compare[oo] = 0.5 * (perc_sigma + np.std(bi_col))

    # -----------------------------------------------------------------
    # STEP 3: NON-PARAMETRIC COMPONENT-WISE RANK SCALING
    # -----------------------------------------------------------------
    # Transform variable values to relative rank percentiles [0.0, 1.0]. 
    # This standardizes the feature spaces, preventing variables with large 
    # absolute magnitudes (e.g., Income) from mathematically overpowering 
    # variables with small magnitudes (e.g., Height) during distance calculations.
    AI_NEW = np.copy(AI)
    AO_NEW = np.copy(AO)
    
    for ee in range(N_DIM):
        # Substitute non-finite values with the designated No-Value placeholder
        AI_NEW[~np.isfinite(AI_NEW[:, ee]), ee] = NVV[ee]
        AO_NEW[~np.isfinite(AO_NEW[:, ee]), ee] = NVV[ee]
        
        # Isolate entries containing valid numerical values
        valid_train_mask = AI[:, ee] != NVV[ee]
        if not np.any(valid_train_mask):
            continue
            
        valid_train_vals = AI[valid_train_mask, ee]
        sorted_indices = np.argsort(valid_train_vals)
        ranks = np.arange(len(sorted_indices)) / float(len(sorted_indices))
        
        # Map uniform cumulative percentile distributions onto Training features
        AI_NEW[np.where(valid_train_mask)[0][sorted_indices], ee] = ranks
        
        # Linearly interpolate Test values against established Training rank distributions
        valid_test_mask = AO[:, ee] != NVV[ee]
        if np.any(valid_test_mask):
            sorted_train_vals = valid_train_vals[sorted_indices]
            AO_NEW[valid_test_mask, ee] = np.interp(
                AO[valid_test_mask, ee],
                sorted_train_vals,
                ranks,
                left=ranks[0],
                right=ranks[-1]
            )
            
    # Allocate main output matrices
    BO = np.zeros((L_ELE, O_DIM)) if scope == 'regression' else np.empty((L_ELE, O_DIM), dtype=object)
    SO = np.full((L_ELE, O_DIM), -99.0)
    
    # Initialize classification target structures if scope matches
    clas_prob = None
    clas_unc = None
    if scope == 'classification':
        if CLAS_VECT is None:
            CLAS_VECT = np.unique(BI)
        CLAS_VECT = np.array(CLAS_VECT)
        n_classes = len(CLAS_VECT)
        clas_prob = np.zeros((L_ELE, n_classes, O_DIM))
        clas_unc = np.zeros((L_ELE, n_classes, O_DIM))

    out_scalings = np.full((L_ELE, N_DIM, O_DIM), -99.0)

    # Initial feature scalings: a 1D vector of N_DIM values (e.g. the averaged
    # out_scalings of a previous single-output run) is applied to every output
    if IN_SCALINGS is not None:
        IN_SCALINGS = np.array(IN_SCALINGS, dtype=float)
        if IN_SCALINGS.ndim == 1:
            IN_SCALINGS = np.tile(IN_SCALINGS[:, np.newaxis], (1, O_DIM))

    # Counters of test instances skipped for lack of usable data (reported at the end)
    n_skip_nofeat = 0    # the test instance has no valid input feature
    n_skip_fewtrain = 0  # no feature has at least 3*CLN valid training values
    n_skip_common = 0    # too few training samples are valid in all the used features

    # -----------------------------------------------------------------
    # STEP 4: MAIN ITERATIVE EVALUATION ENGINE (LOOP PER TEST INSTANCE)
    # -----------------------------------------------------------------
    for ll in range(L_ELE):
        # Identify valid columns present inside the specific test instance under review
        vdk = np.where(AO_NEW[ll, :] != NVV)[0]
        if len(vdk) == 0:
            n_skip_nofeat += 1
            continue

        # Isolate training samples that share valid data across the selected active columns
        vect_valid_m = np.ones(M_ELE, dtype=bool)
        active_vdk = []
        for d in vdk:
            invalid_train = AI_NEW[:, d] == NVV[d]
            # Ensure we maintain a large enough sample size pool relative to search depth
            if (M_ELE - np.sum(invalid_train)) < 3 * CLN:
                continue
            vect_valid_m[invalid_train] = False
            active_vdk.append(d)
            
        active_vdk = np.array(active_vdk)
        if len(active_vdk) == 0:
            n_skip_fewtrain += 1
            continue

        m_ele_ok_idx = np.where(vect_valid_m)[0]
        m_ele_ok = len(m_ele_ok_idx)
        if m_ele_ok < min_cln_eff:
            n_skip_common += 1
            continue

        # Initialize dimension weight exponents (starting all features at 1.0)
        n_exp = np.ones((len(active_vdk), O_DIM))
        if IN_SCALINGS is not None:
            n_exp = IN_SCALINGS[active_vdk, :]
            
        # Define internal parameters for the optimization routine
        n_exp_s = 1.0                   # Explored modification step size
        prize1, prize2, prize3 = 0.2, -0.1, 0.4  # Reward and penalty scales
        max_mm = 25                     # Maximum optimization iterations
        reduction_factor = 2.0          # Step decay factor
        
        exit_flags = np.array(['no'] * O_DIM, dtype=object)
        
        # -------------------------------------------------------------
        # ITERATIVE FEATURE DIMENSIONAL WEIGHT OPTIMIZATION
        # -------------------------------------------------------------
        # This loop tests changes to feature weights. If increasing a 
        # feature's weight reduces the standard deviation of target values 
        # in the neighborhood, that feature is rewarded with higher priority.
        mm = 0
        while mm < max_mm and np.any(exit_flags == 'no'):
            for oo in range(O_DIM):
                if exit_flags[oo] != 'no':
                    continue
                
                # Compute baseline distance profiles using current dimensional scales
                proj_d0 = (AI_NEW[m_ele_ok_idx[:, None], active_vdk] - AO_NEW[ll, active_vdk]) * n_exp[:, oo]
                dist_base = np.sum(proj_d0**2, axis=1)
                idx_sd = np.argsort(dist_base)
                
                if scope == 'regression':
                    sigma_a = np.std(BI[m_ele_ok_idx[idx_sd[closest_idx:CLN]], oo].astype(float))
                else:
                    sigma_a = 0.0
                
                if OPTIMIZE_DIM == 'no':
                    exit_flags[oo] = 'yes'
                    continue
                
                vect_exp = np.zeros(len(active_vdk))
                pc_sig_b_save = np.zeros(len(active_vdk))
                
                # Test incremental updates on each feature systematically
                for nn_idx, nn in enumerate(active_vdk):
                    n_exp_temp = n_exp[:, oo].copy()
                    n_exp_temp[nn_idx] += n_exp_s
                    
                    proj_d_temp = (AI_NEW[m_ele_ok_idx[:, None], active_vdk] - AO_NEW[ll, active_vdk]) * n_exp_temp
                    dist_temp = np.sum(proj_d_temp**2, axis=1)
                    idx_sd_temp = np.argsort(dist_temp)
                    
                    if scope == 'regression':
                        sigma_b = np.std(BI[m_ele_ok_idx[idx_sd_temp[closest_idx:CLN]], oo].astype(float))
                    else:
                        sigma_b = 0.0
                        
                    pc_sig_b_save[nn_idx] = sigma_b
                    
                    # Reward or penalize the tested dimension based on local variance changes
                    if sigma_b < sigma_a:
                        n_exp[nn_idx, oo] += prize1 * n_exp_s
                        vect_exp[nn_idx] = 1
                    else:
                        if n_exp[nn_idx, oo] > 0:
                            n_exp[nn_idx, oo] = max(0.0, n_exp[nn_idx, oo] + prize2 * n_exp_s)
                            
                # Shrink the step size if no variance improvements are found
                if np.sum(vect_exp) <= 0:
                    n_exp_s /= reduction_factor
                    if n_exp_s < 0.01:
                        exit_flags[oo] = 'yes'
                else:
                    best_dim = np.argmin(pc_sig_b_save)
                    n_exp[best_dim, oo] += prize3 * n_exp_s
                    
            mm += 1

        # Normalize scaling vectors relative to the maximum dominant dimension
        for oo in range(O_DIM):
            max_val = np.max(n_exp[:, oo])
            if max_val > 0:
                out_scalings[ll, active_vdk, oo] = n_exp[:, oo] / max_val

        # Finalize true distance maps based on the optimized dimensional projections
        proj_d_final = (AI_NEW[m_ele_ok_idx[:, None], active_vdk] - AO_NEW[ll, active_vdk])[:, :, np.newaxis] * n_exp[np.newaxis, :, :]
        distances = np.sqrt(np.sum(proj_d_final**2, axis=1))
        
        # -------------------------------------------------------------
        # STEP 5: TARGET VALUE ESTIMATION AND DISPERSION ASSEMBLY
        # -------------------------------------------------------------
        for oo in range(O_DIM):
            idx_sd = np.argsort(distances[:, oo])
            new_cln = CLN
            
            # Dynamically shrink neighborhood depth if variance remains stable (min_max mode)
            if TYPE_CLN == 'min_max' and scope == 'regression':
                sigma_ref = sigma_compare[oo]
                for tt in range(min_cln_eff, CLN + 1):
                    subset = BI[m_ele_ok_idx[idx_sd[closest_idx:tt]], oo].astype(float)
                    p16, p84 = np.percentile(subset, [16, 84])
                    p_sig = 0.5 * (p84 - p16)
                    if p_sig <= sigma_ref and p_sig > 0:
                        sigma_ref = p_sig
                        new_cln = tt

            # --- PROCESS BRANCH A: CONTINUOUS PARAMETERS REGRESSION ---
            if scope == 'regression':
                bo_subset = BI[m_ele_ok_idx[idx_sd[closest_idx:new_cln]], oo].astype(float)
                raw_subset = BI[m_ele_ok_idx[idx_sd[closest_idx:CLN]], oo].astype(float)
                sig_val = np.std(raw_subset)
                p16, p50, p84 = np.percentile(raw_subset, [16, 50, 84])
                perc_val = max(abs(p50 - p16), abs(p84 - p50))
                
                # Assign calculated uncertainty based on chosen metric configuration
                if SO_TYPE == 'sigma':
                    SO[ll, oo] = sig_val
                elif SO_TYPE == 'perc':
                    SO[ll, oo] = perc_val
                else:
                    SO[ll, oo] = 0.5 * (sig_val + perc_val)

                # Reconstruct local target solution using the selected averaging method
                if AVERAGE == 'median':
                    BO[ll, oo] = np.nanmedian(bo_subset)
                elif AVERAGE == 'mean':
                    BO[ll, oo] = np.nanmean(bo_subset)
                elif AVERAGE in ['weighted', 'fit']:
                    # Calculate Gaussian distance weight decays
                    weights = np.exp(-0.5 * ((np.arange(1, m_ele_ok - closest_idx + 1) / float(new_cln - closest_idx)) ** 2))
                    bo_all = BI[m_ele_ok_idx[idx_sd[closest_idx:]], oo].astype(float)
                    bo_weighted = np.sum(bo_all * weights) / np.sum(weights)
                    
                    if AVERAGE == 'weighted':
                        BO[ll, oo] = bo_weighted
                    else:
                        # Local Hyper-Plane Linear Least-Squares Reconstruction (FIT mode)
                        cln_fit = max(len(active_vdk) + 1, new_cln)
                        X_regr = AI_NEW[m_ele_ok_idx[idx_sd[closest_idx:cln_fit]], :][:, active_vdk] * n_exp[:, oo]
                        Y_regr = BI[m_ele_ok_idx[idx_sd[closest_idx:cln_fit]], oo].astype(float)
                        
                        X_design = np.hstack([np.ones((len(X_regr), 1)), X_regr])
                        try:
                            beta, _, _, _ = np.linalg.lstsq(X_design, Y_regr, rcond=None)
                            test_point = np.hstack([1.0, AO_NEW[ll, active_vdk] * n_exp[:, oo]])
                            bo_fit = np.dot(test_point, beta)
                        except np.linalg.LinAlgError:
                            bo_fit = np.nanmean(bo_subset)
                            
                        # Fallback to standard weighted mean if fit outputs explode beyond safety limits
                        if fit_thresh is not None:
                            if abs(bo_fit - np.nanmean(bo_subset)) > fit_thresh * SO[ll, oo]:
                                bo_fit = bo_weighted
                        BO[ll, oo] = bo_fit
                        
                # -----------------------------------------------------
                # SUB-ROUTINE: PROBABILITY DENSITY FUNCTION (PDF) GENERATION
                # -----------------------------------------------------
                if GETPDF and pdf_outputs is not None:
                    pdf0 = np.zeros(len(BI[:, oo]))
                    ll2 = closest_idx
                    while ll2 < m_ele_ok:
                        target_val = BI[m_ele_ok_idx[idx_sd[ll2]], oo]
                        w1a = np.exp(-0.5 * (((1.0 + ll2 - closest_idx) / float(new_cln - closest_idx)) ** 2))
                        
                        idx_usd = np.where(BI[:, oo] == target_val)[0]
                        if len(idx_usd) > 0:
                            pdf0[idx_usd] = pdf0[idx_usd] + w1a
                        ll2 += 1

                    # Accumulate structural weights into the bins of the PDF grid
                    # (default grid or user grid: def_x_PDF only selects the grid, in STEP 2).
                    # Each output uses its own grid column when X_PDF has one column per output.
                    xc = oo if X_PDF.shape[1] == O_DIM else 0
                    for usr in range(len(X_PDF) - 1):
                        usr_idc = np.where((BI[:, oo] >= X_PDF[usr, xc]) & (BI[:, oo] < X_PDF[usr + 1, xc]))[0]
                        if len(usr_idc) > 0:
                            pdf_outputs[ll, usr, oo] = np.sum(pdf0[usr_idc])

                    # Apply local flat kernel smoothing if window constraints are provided
                    if PSM is not None and PSM > 0:
                        window = int(PSM)
                        if window % 2 == 0:
                            window += 1
                        if window > 1 and len(pdf_outputs[ll, :, oo]) > window:
                            edge_arr = np.zeros(window)
                            padded = np.concatenate([edge_arr, pdf_outputs[ll, :, oo], edge_arr])
                            smoothed = np.convolve(padded, np.ones(window) / window, mode='same')
                            pdf_outputs[ll, :, oo] = smoothed[window:-window]

                    max_final = np.max(pdf_outputs[ll, :, oo])
                    if max_final > 0:
                        pdf_outputs[ll, :, oo] = pdf_outputs[ll, :, oo] / max_final

            # --- PROCESS BRANCH B: CATEGORICAL CLASSIFICATION ---
            elif scope == 'classification':
                subset_classes = BI[m_ele_ok_idx[idx_sd[closest_idx:new_cln]], oo]
                all_classes = BI[m_ele_ok_idx[idx_sd], oo]
                
                for jj, label in enumerate(CLAS_VECT):
                    nel_pox1 = np.sum(subset_classes == label)
                    bfact = np.sum(all_classes == label) / float(len(all_classes)) if np.any(all_classes == label) else 1e-5
                    
                    # Method 1: Discrete Local Mode Voting Density
                    if AVERAGE == 'mode':
                        prob = nel_pox1 / float(new_cln - closest_idx)
                        unc = np.sqrt(nel_pox1) / float(new_cln - closest_idx)
                        if BAL:
                            prob /= bfact
                            unc /= bfact
                    # Method 2: Distance-Weighted Local Voting Density
                    elif AVERAGE == 'weighted':
                        matching_indices = np.where(all_classes[closest_idx:] == label)[0] + 1
                        w_matching = np.exp(-0.5 * ((matching_indices / float(new_cln - closest_idx)) ** 2))
                        w_all = np.exp(-0.5 * (((1 + np.arange(m_ele_ok - closest_idx)) / float(new_cln - closest_idx)) ** 2))
                        
                        prob = np.sum(w_matching) / np.sum(w_all)
                        unc = np.sqrt(nel_pox1) / float(new_cln - closest_idx)
                        if BAL:
                            prob /= bfact
                            unc /= bfact
                    
                    clas_prob[ll, jj, oo] = prob if nel_pox1 > 0 else 0.0
                    clas_unc[ll, jj, oo] = unc if nel_pox1 > 0 else -99.0
                    
                # Normalize probability vectors across classes
                norm_p = np.sum(clas_prob[ll, :, oo])
                if norm_p > 0:
                    clas_prob[ll, :, oo] /= norm_p
                    clas_unc[ll, :, oo] /= norm_p
                    
                # Assign the class label with the highest confidence level
                best_idx = np.argmax(clas_prob[ll, :, oo])
                BO[ll, oo] = CLAS_VECT[best_idx]
                SO[ll, oo] = clas_unc[ll, best_idx, oo]

    # Report the test instances skipped above (their outputs keep the placeholder values)
    n_skipped = n_skip_nofeat + n_skip_fewtrain + n_skip_common
    if n_skipped > 0:
        warnings.warn(
            f"{n_skipped} of {L_ELE} test instances were skipped and keep placeholder outputs "
            f"(estimate 0 or None, uncertainty and feature weights -99): "
            f"{n_skip_nofeat} without valid input features; "
            f"{n_skip_fewtrain} because no input feature has at least {3 * CLN} valid "
            f"training values (3 x the neighbor depth); "
            f"{n_skip_common} because fewer than {min_cln_eff} training samples are valid "
            f"in all the used features."
        )

    # -----------------------------------------------------------------
    # STEP 6: MATRIX SQUEEZING AND DIMENSIONALITY COLLAPSING
    # -----------------------------------------------------------------
    # Flatten shapes into simpler 1D arrays if the target domain contains only 1 dimension.
    if O_DIM == 1:
        BO = BO.flatten()
        SO = SO.flatten()
        out_scalings = out_scalings[:, :, 0]
        if clas_prob is not None:
            clas_prob = clas_prob[:, :, 0]
            clas_unc = clas_unc[:, :, 0]
        if pdf_outputs is not None:
            pdf_outputs = pdf_outputs[:, :, 0]
        if X_PDF is not None:
            X_PDF = X_PDF.flatten()

    return BO, SO, out_scalings, clas_prob, clas_unc, pdf_outputs, X_PDF


if __name__ == "__main__":
    # UMLAUT is used by importing umlaut(); running this file directly only shows the version
    print(Name + ' ' + Version + '\n' + Developer + ' ' + Years)
