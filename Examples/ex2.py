import numpy as np
import matplotlib.pyplot as plt
# Assuming umlaut is imported from your local project structure
from UMLAUT import umlaut 

def ex2():
    """
    Example 2 (Python version)
    
    Similarly to Example 1, in this example we consider 4 parameters
    (height, foot size, weight and forearm length) that correlate with
    the [N+1]-th parameter: the evaluation given by the people
    considered to a book titled "Physically average people are
    wonderful".
    
    With respect to Example 1, in this example:
    - We add an input parameter that does not correlate with the other
      ones and/or with the [N+1]-th parameter (income). Consequently, N=5.
    - We consider independent training and test sets that are much larger.
      The two samples are read from external files.
    - The output is obtained as a multidimensional linear fit (AVERAGE='fit')
      measured by taking into account the 10 closest data points (CLN=10).
    - The input dimensions are optimized so that meaningful information
      has larger weights (OPTIMIZE_DIM='yes').
    """

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # READ TRAINING AND TEST SETS FROM FILES
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    try:
        # Load only the first 7 numeric columns (indices 0 to 6), skipping the header and ignoring 'Book_apprec'
        train_data = np.loadtxt("Set_training.txt", skiprows=1, usecols=range(7))
        test_data = np.loadtxt("Set_Test.txt", skiprows=1, usecols=range(7))
    except FileNotFoundError as e:
        print(f"Error loading dataset files: {e}")
        print("Please ensure 'Set_training.txt' and 'Set_Test.txt' are in the working directory.")
        return
    
    # Extract training variables
    ID_trai = train_data[:, 0]
    height = train_data[:, 1]
    foot_size = train_data[:, 2]
    weight = train_data[:, 3]
    forearm_le = train_data[:, 4]
    income = train_data[:, 5]
    Book_score = train_data[:, 6]

    # Extract test/analysis variables
    ID_test = test_data[:, 0]
    B_height = test_data[:, 1]
    B_foot_size = test_data[:, 2]
    B_weight = test_data[:, 3]
    B_forearm_le = test_data[:, 4]
    B_income = test_data[:, 5]
    B_Book_score = test_data[:, 6]
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # READ TRAINING AND TEST SETS FROM FILES - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM 

    # Helper function to replicate IDL plots
    def show_blocking_plot(x, y, bx, by, xtitle, ytitle, title, xlim, ylim):
        """Helper function to show a stable blocking plot. Close the window to proceed."""
        plt.figure(figsize=(7, 5))
        plt.scatter(x, y, marker='+', color='blue', s=40, label='Training Set')
        plt.scatter(bx, by, marker='*', color='red', s=40, label='Test Set')
        plt.xlabel(xtitle)
        plt.ylabel(ytitle)
        plt.title(title)
        plt.xlim(xlim)
        plt.ylim(ylim)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        print(f"Showing plot: {title} ({xtitle} vs {ytitle}). CLOSE the plot window to continue...")
        plt.show()

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PROPERTIES OF THE DATA SETS
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM 
    
    # Plot 1: Height vs Foot Size
    show_blocking_plot(height, foot_size, B_height, B_foot_size,
                       'Height', 'Foot Size', 'Input data (test set in red)', [1.30, 2.10], [3.0, 13.5])

    # Plot 2: Height vs Forearm length
    show_blocking_plot(height, forearm_le, B_height, B_forearm_le,
                       'Height', 'Forearm length', 'Input data (test set in red)', [1.30, 2.10], [30.0, 60.0])

    # Plot 3: Height vs Weight
    show_blocking_plot(height, weight, B_height, B_weight,
                       'Height', 'Weight', 'Input data (test set in red)', [1.30, 2.10], [40.0, 100.0])

    # Plot 4: Height vs Income
    show_blocking_plot(height, income, B_height, B_income,
                       'Height', 'Income', 'Input data (test set in red)', [1.30, 2.10], [900, 4500])

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PROPERTIES OF THE DATA SETS - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM 


    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # RUN UMLAUT
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # Stack features into arrays of shape (M, 5) and (L, 5)
    AI = np.column_stack((height, foot_size, weight, forearm_le, income))
    BI = Book_score
    AO = np.column_stack((B_height, B_foot_size, B_weight, B_forearm_le, B_income))
    NVV = np.array([-99.0, -99.0, -99.0, -99.0, -99.0])

    print("\nRunning UMLAUT...")
    
    # Run regression with dimension optimization
    # The 3rd argument returned is the scaling matrix (OUT_SCALINGS)
    BO, SO, out_scalings, _, _, _, _ = umlaut(
        AI, BI, AO, NVV,
        CLN=10,
        AVERAGE='fit',
        OPTIMIZE_DIM='yes',
        scope='regression'
    )
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # RUN UMLAUT - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM


    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PARAMETER SCALING COMPUTED BY UMLAUT
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # Compute the average weights across all analysis points
    in_scalings = np.mean(out_scalings, axis=0)

    print('\nParameters scaling:')
    print("(height, foot_size, weight, forearm_le, income)")
    print(in_scalings)

    # Plot the scaling weights
    plt.figure(figsize=(7, 5))
    plt.plot(np.arange(1, 6), in_scalings, marker='o', color='blue', linestyle='-')
    plt.title('Average weights of the input parameters')
    plt.xlabel('Parameter')
    plt.ylabel('Weight')
    plt.xticks(np.arange(1, 6))
    plt.grid(True, linestyle='--', alpha=0.5)
    print("Showing plot: Average weights of the input parameters. CLOSE the plot window to continue...")
    plt.show()
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PARAMETER SCALING COMPUTED BY UMLAUT - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM


    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # COMPARE UMLAUT ESTIMATION WITH ACTUAL VALUE OF THE OUT PARAMETER
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # Ensure BO is 1D for array mathematics and plots
    BO_flat = np.atleast_1d(BO).flatten()

    plt.figure(figsize=(7, 5))
    plt.scatter(B_Book_score, BO_flat, marker='+', color='blue', s=40, label='Estimations')
    plt.plot([0, 10], [0, 10], color='red', linestyle='--', label='1:1 Line')
    plt.title('Result of the test')
    plt.xlabel('Actual book score')
    plt.ylabel('Estimated book score')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    print("Showing plot: Result of the test. CLOSE the plot window to continue...")
    plt.show()

    # Calculate standard deviation of the residuals
    residuals = B_Book_score - BO_flat
    estimation_uncertainty = np.std(residuals, ddof=1)

    print('.............................................')
    print('Uncertainty on the estimation of the output')
    print('(sigma associated to estimated book score):')
    print(f"{estimation_uncertainty:.6f}")
    print('.............................................')
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # COMPARE UMLAUT ESTIMATION WITH ACTUAL VALUE OF THE OUT PARAMETER - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM


    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # OTHER ANALYSIS
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # Height vs Book score
    show_blocking_plot(height, Book_score, B_height, BO_flat,
                       'Height', 'Book score', 'UMLAUT output (in red)', [1.40, 2.10], [0.0, 10.0])

    # Weight vs Book score
    show_blocking_plot(weight, Book_score, B_weight, BO_flat,
                       'Weight', 'Book score', 'UMLAUT output (in red)', [40.0, 100.0], [0.0, 10.0])

    # Foot size vs Book score
    show_blocking_plot(foot_size, Book_score, B_foot_size, BO_flat,
                       'Foot size', 'Book score', 'UMLAUT output (in red)', [3.0, 13.5], [0.0, 10.0])

    # Forearm length vs Book score
    show_blocking_plot(forearm_le, Book_score, B_forearm_le, BO_flat,
                       'Forearm length', 'Book score', 'UMLAUT output (in red)', [30.0, 60.0], [0.0, 10.0])

    # Income vs Book score
    show_blocking_plot(income, Book_score, B_income, BO_flat,
                       'income', 'Book score', 'UMLAUT output', [900, 4500], [0.0, 10.0])
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # OTHER ANALYSIS - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM

    print("\nExecution completed successfully.")

if __name__ == "__main__":
    ex2()
