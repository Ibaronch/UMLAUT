import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from UMLAUT import umlaut  # Ensure UMLAUT.py is in the same directory

def load_data(filename, col_names):
    """
    Robustly reads the space-separated data files, handling un-commented headers,
    and returns a DataFrame matching the requested column structure.
    """
    # Read everything without structural constraints first
    df = pd.read_csv(filename, delim_whitespace=True, comment=';', header=None)
    
    # If the first row contains text header elements instead of numbers, drop it
    if isinstance(df.iloc[0, 0], str) and not df.iloc[0, 0].replace('.', '', 1).isdigit():
        df = df.iloc[1:].reset_index(drop=True)
        
    # Slice only the required number of columns needed by our structure
    df = df.iloc[:, :len(col_names)]
    df.columns = col_names
    return df

def ex6():
    """
     Example 6
     Similar to Example 2, but instead of computing the output parameter
     through a regression process, here we use UMLAUT for CLASSIFICATION
     purposes. In particular, we replace the continuous variable "book
     score" (ranging from 0.0 to 10.0) with a discrete parameter
     called "book_appreciation" (with "yes" or "no" as only possibilities).
     - book_appreciation='yes' when Book_score > 5 and
     - book_appreciation='no' when Book_score <= 5
     UMLAUT doesn't have any knowledge of the Book_score parameter.
     In the final plots we show the results of the classification process
     performed by UMLAUT. In the y-axes, we show the book score parameter
     while in the x-axes we show the various parameters exploited by UMLAUT
     for its classification. Different UMLAUT classifications are shown
     using different colors. A perfect classification (100% accuracy)
     would result in all the red squares located above the horizonatal
     line (corresponding to Book_score = 5) and all the yellow squares
     located below the same line.
  """
    
    # Define expected columns (The last column contains string labels: 'yes' or 'no')
    train_cols = ['ID_trai', 'height', 'foot_size', 'weight', 'forearm_le', 'income', 'Book_score', 'Book_apprec']
    test_cols = ['ID_test', 'B_height', 'B_foot_size', 'B_weight', 'B_forearm_le', 'B_income', 'B_Book_score', 'B_Book_apprec']

    # Safely load training and test sets
    train_df = load_data("Set_training.txt", train_cols)
    test_df = load_data("Set_Test.txt", test_cols)

    # Extract NumPy arrays with appropriate types
    height = train_df['height'].values.astype(float)
    foot_size = train_df['foot_size'].values.astype(float)
    weight = train_df['weight'].values.astype(float)
    forearm_le = train_df['forearm_le'].values.astype(float)
    income = train_df['income'].values.astype(float)
    Book_score = train_df['Book_score'].values.astype(float)
    Book_apprec = train_df['Book_apprec'].values.astype(str)  # String labels for classification

    B_height = test_df['B_height'].values.astype(float)
    B_foot_size = test_df['B_foot_size'].values.astype(float)
    B_weight = test_df['B_weight'].values.astype(float)
    B_forearm_le = test_df['B_forearm_le'].values.astype(float)
    B_income = test_df['B_income'].values.astype(float)
    B_Book_score = test_df['B_Book_score'].values.astype(float)
    B_Book_apprec = test_df['B_Book_apprec'].values.astype(str)  # String labels for verification

    print("Data successfully loaded. Displaying dataset properties...")
    print("👉 NOTE: Close the current plot window to advance to the next step.")

    # =================================================================
    # SHOW PROPERTIES OF THE DATA SETS
    # =================================================================
    # Plot 1: Height vs Foot Size
    plt.figure(figsize=(7, 5))
    plt.scatter(height, foot_size, color='blue', marker='o', alpha=0.6, label='Training Set')
    plt.scatter(B_height, B_foot_size, color='red', marker='x', s=30, label='Test Set')
    plt.xlim([1.30, 2.10])
    plt.ylim([3.0, 13.5])
    plt.xlabel('Height')
    plt.ylabel('Foot Size')
    plt.title('Input data (test set in red)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

    # Plot 2: Height vs Forearm Length
    plt.figure(figsize=(7, 5))
    plt.scatter(height, forearm_le, color='blue', marker='o', alpha=0.6, label='Training Set')
    plt.scatter(B_height, B_forearm_le, color='red', marker='x', s=30, label='Test Set')
    plt.xlim([1.30, 2.10])
    plt.ylim([30.0, 60.0])
    plt.xlabel('Height')
    plt.ylabel('Forearm length')
    plt.title('Input data (test set in red)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

    # Plot 3: Height vs Weight
    plt.figure(figsize=(7, 5))
    plt.scatter(height, weight, color='blue', marker='o', alpha=0.6, label='Training Set')
    plt.scatter(B_height, B_weight, color='red', marker='x', s=30, label='Test Set')
    plt.xlim([1.30, 2.10])
    plt.ylim([40.0, 100.0])
    plt.xlabel('Height')
    plt.ylabel('Weight')
    plt.title('Input data (test set in red)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

    # Plot 4: Height vs Income
    plt.figure(figsize=(7, 5))
    plt.scatter(height, income, color='blue', marker='o', alpha=0.6, label='Training Set')
    plt.scatter(B_height, B_income, color='red', marker='x', s=30, label='Test Set')
    plt.xlim([1.30, 2.10])
    plt.ylim([900, 4500])
    plt.xlabel('Height')
    plt.ylabel('Income')
    plt.title('Input data (test set in red)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

    # =================================================================
    # RUN UMLAUT FOR CLASSIFICATION
    # =================================================================
    # Assemble multidimensional input and output feature matrices
    AI = np.column_stack((height, foot_size, weight, forearm_le, income))
    BI = Book_apprec              # Target classification categorical labels ('yes'/'no')
    AO = np.column_stack((B_height, B_foot_size, B_weight, B_forearm_le, B_income))
    NVV = np.array([-99.0, -99.0, -99.0, -99.0, -99.0])
    CLAS_VECT = np.array(['yes', 'no'])  # Set of unique allowed target classes

    print("\nRunning UMLAUT (Classification Mode)...")
    # Execute UMLAUT specifying the 'classification' scope[cite: 6]
    BO, SO, out_scalings, clas_prob, clas_unc, _, _ = umlaut(
        AI, BI, AO, NVV, CLN=10, AVERAGE='weighted', scope="classification", CLAS_VECT=CLAS_VECT
    )

    # Ensure BO values are clean string labels for matching
    BO = BO.astype(str)

    # =================================================================
    # COMPARE UMLAUT CLASSIFICATION WITH ACTUAL CLASSIFICATION
    # =================================================================
    correct_matches = np.sum(BO == B_Book_apprec)
    accuracy_pct = (correct_matches / float(len(BO))) * 100.0

    print('.............................................')
    print('Number of correct classifications (and %):')
    print(f"{correct_matches} ( {accuracy_pct:.2f} %)")
    print('.............................................')
    input("Press ENTER to start classification analysis plots...")

    # =================================================================
    # OTHER ANALYSIS & VISUALIZATION
    # =================================================================
    # Identify sample indexes assigned to 'yes' and 'no' classes by UMLAUT[cite: 6]
    idx_yes = np.where(BO == 'yes')[0]
    idx_no = np.where(BO == 'no')[0]

    # Setup the features to iterate through for structural correlation plots[cite: 6]
    test_features = [
        (B_height, [1.40, 2.10], 'Height'),
        (B_weight, [40.0, 100.0], 'Weight'),
        (B_foot_size, [3.0, 13.5], 'Foot size'),
        (B_forearm_le, [30.0, 60.0], 'Forearm length'),
        (B_income, [900, 4500], 'Income')
    ]

    for feat_values, xrange_val, label in test_features:
        plt.figure(figsize=(7, 5))
        
        # Plot full background baseline (all test items as small markers)
        plt.scatter(feat_values, B_Book_score, color='gray', marker='.', alpha=0.4, label='All Test Data')
        
        # Horizontal reference line at Book_score = 5 (The theoretical classification boundary)[cite: 6]
        plt.axhline(y=5.0, color='black', linestyle='-', linewidth=1.2, label='Boundary (Score=5)')
        
        # Overlay points classified as 'yes' by UMLAUT (Red squares / or customized color)[cite: 6]
        if len(idx_yes) > 0:
            plt.scatter(feat_values[idx_yes], B_Book_score[idx_yes], 
                        color='red', marker='s', s=35, label="UMLAUT: 'yes'")
            
        # Overlay points classified as 'no' by UMLAUT (Yellow squares)[cite: 6]
        if len(idx_no) > 0:
            plt.scatter(feat_values[idx_no], B_Book_score[idx_no], 
                        color='gold', marker='s', s=35, label="UMLAUT: 'no'")

        plt.xlim(xrange_val)
        plt.ylim([0.0, 10.0])
        plt.xlabel(label)
        plt.ylabel('Book score')
        plt.title('TEST set classification (UMLAUT)')
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()

    print("\nAnalysis completed successfully.")

if __name__ == "__main__":
    ex6()
