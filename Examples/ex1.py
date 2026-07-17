import numpy as np
import matplotlib.pyplot as plt

from UMLAUT import umlaut

def ex1():

    """
    Simple example of use of UMLAUT (Python version)

    We consider 24 people (M = 24), for whom we know their height, foot size, 
    weight, and forearm length (N = 4 parameters, stacked into the 'AI' matrix). 
    Some data points are missing (set to the Null Value Vector 'NVV' as -99). 
    For all 24 people, we also know their evaluation of a book titled 
    "Physically average people are wonderful" (stored in the 'BI' target array).
    
    Given this training set, we use UMLAUT to forecast the evaluation that will 
    be given to the same book by 3 additional people (L = 3, stacked into the 
    'AO' analysis matrix) who are not included in the training set. For these 
    individuals, we know the N parameters, but not the book score, which we 
    aim to estimate.
    
    For this Python example, the 'umlaut' function is configured as follows:
    - We take into account only the closest 4 data points (CLN = 4) in the 
    multi-dimensional parameter space.
    - The predicted output is the mathematical average (AVERAGE = 'mean') of the 
book evaluations given by these 4 closest neighbors.
    - Dimension scaling is not optimized (OPTIMIZE_DIM = 'no').
    """
    
    # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    # TRAINING SET 
    # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    height = np.array([1.50, 1.78, -99., 1.73, 1.57, 1.70, 1.66, 1.62, 1.71, 1.63, 1.45, 1.73, 1.55, 1.58, 1.71, -99., 1.78, 1.88, 1.69, 1.63, 1.66, 1.73, 1.80, 1.86])
    foot_size = np.array([4, 12, 8, 8, 5, 9, 6, 6, 9, 8, 5, 7, 5, -99., 8, 9, 11, 14, 6, 6, 7, 8, 11, 12])
    weight = np.array([58.0, 59.0, 57.0, 73.0, 48.0, 64.0, -99., 50.0, 71.0, 52.0, 35.0, 65.0, 45.0, 48.0, 73.0, 78.0, 71.0, 73.0, 60.0, 52.0, 51.0, 65.0, 82.1, 81.0])
    forearm_le = np.array([38.0, 48.3, 42.7, 44.2, 40.2, 44.6, 43.3, 41.1, -99., 40.9, 36.6, 45.1, 38.9, 39.2, 44.6, 46.3, 45.9, -99., 43.6, 41.5, 42.3, 45.2, 47.1, 48.8])
    Book_score = np.array([4.0, 5.0, 5.0, 6.0, 5.0, 9.0, 7.0, 6.0, 7.0, 6.0, 3.0, 6.0, 3.0, 5.0, 7.0, 7.0, 6.0, 3.0, 8.0, 5.0, 7.0, 8.0, 3.0, 1.0])

    # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    # ANALYSIS data point (3 people)
    # XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    B_height = np.array([1.49, 1.70, 1.83])
    B_foot_size = np.array([5, 8, 13])
    B_weight = np.array([51.0, 72.0, 82.1])
    B_forearm_le = np.array([38.5, 42.6, 47.9])

    def show_blocking_plot(x, y, bx, by, xtitle, ytitle, title, xlim, ylim):
        """Helper function to show a stable blocking plot. Close the window to proceed."""
        plt.figure(figsize=(7, 5))
        plt.scatter(x, y, marker='+', color='blue', s=60, label='Training Set')
        plt.scatter(bx, by, marker='*', color='red', s=80, label='Analysis Set')
        plt.xlabel(xtitle)
        plt.ylabel(ytitle)
        plt.title(title)
        plt.xlim(xlim)
        plt.ylim(ylim)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        print(f"Showing plot: {title} ({xtitle} vs {ytitle}). CLOSE the plot window to continue...")
        plt.show()  # This blocks execution safely until the window is closed

    # Plot 1: Height vs Foot Size
    show_blocking_plot(height, foot_size, B_height, B_foot_size, 
                       'Height', 'Foot Size', 'Input data', [1.30, 1.90], [3.0, 13.5])

    # Plot 2: Height vs Forearm length
    show_blocking_plot(height, forearm_le, B_height, B_forearm_le, 
                       'Height', 'Forearm length', 'Input data', [1.30, 1.90], [30.0, 50.0])

    # Plot 3: Height vs Weight
    show_blocking_plot(height, weight, B_height, B_weight, 
                       'Height', 'Weight', 'Input data', [1.30, 1.90], [40.0, 85.0])

    # --- Prepare Matrices for UMLAUT ---
    AI = np.column_stack((height, foot_size, weight, forearm_le))
    BI = Book_score
    AO = np.column_stack((B_height, B_foot_size, B_weight, B_forearm_le))
    NVV = np.array([-99.0, -99.0, -99.0, -99.0])

    # Guess "B_Book_score" for the three analysis people, using UMLAUT
    # We pass the positional arguments first, then specify the keyword arguments
    BO, SO, _, _, _, _, _ = umlaut(
        AI,                  # 1st positional: AI
        BI,                  # 2nd positional: BI
        AO,                  # 3rd positional: AO
        NVV,                 # 4th positional: NVV
        CLN=4,               # Number of closest points (K=4)
        TYPE_CLN='fixed',    # Neighborhood type
        AVERAGE='mean',      # Method of average
        OPTIMIZE_DIM='no',   # No dimension scaling optimization
        scope='regression'   # Mode is regression
    )
    # Plot 4: Height vs Book score (UMLAUT Output)
    show_blocking_plot(height, Book_score, B_height, BO, 
                       'Height', 'Book score', 'UMLAUT output', [1.30, 1.90], [0.0, 10.0])

    # Plot 5: Weight vs Book score (UMLAUT Output)
    show_blocking_plot(weight, Book_score, B_weight, BO, 
                       'Weight', 'Book score', 'UMLAUT output', [40.0, 85.0], [0.0, 10.0])

    # Plot 6: Foot size vs Book score (UMLAUT Output)
    show_blocking_plot(foot_size, Book_score, B_foot_size, BO, 
                       'Foot size', 'Book score', 'UMLAUT output', [3.0, 13.5], [0.0, 10.0])

    # Plot 7: Forearm length vs Book score (UMLAUT Output)
    show_blocking_plot(forearm_le, Book_score, B_forearm_le, BO, 
                       'Forearm length', 'Book score', 'UMLAUT output', [30.0, 50.0], [0.0, 10.0])

    # Print Estimated Book Scores
    print("\n[UMLAUT Estimation Results]")
    # Flatten the arrays to ensure they are 1D for proper scalar formatting
    BO_flat = np.atleast_1d(BO).flatten()
    SO_flat = np.atleast_1d(SO).flatten()
    
    for i, score in enumerate(BO_flat):
        print(f" Person {i}: Estimated Book Score = {score:.4f} (Uncertainty SO = {SO_flat[i]:.4f})")


    print("\nExecution completed successfully.")

if __name__ == "__main__":
    ex1()
