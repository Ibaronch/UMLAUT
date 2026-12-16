import numpy as np
import matplotlib.pyplot as plt
# Assicurati che l'import rispecchi la posizione del tuo file UMLAUT.py
from UMLAUT import umlaut 

def ex4():
    """
    Example 4 (Python version)
    
    This example is similar to Example 2. The only difference is that
    here UMLAUT computes a probability distribution function (PDF).
    1) The estimation of the output parameter performed by UMLAUT
    (BO) is independent from the computation of the PDF. For example,
    UMLAUT can estimate the value of the output parameter using the mean
    computed over the closest data points, or using a multi-dimensional
    fit (as in this example). The computation of the PDF is not
    influenced by the method used to compute the output parameter.
    2) The PDF provided by UMLAUT can be used to estimate the output
    parameter using methods that are different from those already
    available in UMLAUT ("mean", "median", "mode", "weighted", and
    "fit"). For example, the user can decide to use the position of the
    peak of the PDF or the weighted average of the PDF as best estimator
    of the output parameter. Similarly, an alternative estimation of the
    uncertainty associated with the output parameter can be obtained
    from the PDF. 
    - In this program, we show how to properly compute an output PDF using
    UMLAUT, and we show how the output parameter can be obtained from
    this PDF.
  
    """
# MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # READ TRAINING AND TEST SETS FROM FILES
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    try:
        train_data = np.loadtxt("Set_training.txt", skiprows=1, usecols=range(7))
        test_data = np.loadtxt("Set_Test.txt", skiprows=1, usecols=range(7))
    except FileNotFoundError as e:
        print(f"Error loading dataset files: {e}")
        return

    ID_trai = train_data[:, 0]
    height = train_data[:, 1]
    foot_size = train_data[:, 2]
    weight = train_data[:, 3]
    forearm_le = train_data[:, 4]
    income = train_data[:, 5]
    Book_score = train_data[:, 6]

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

    # Funzione di supporto per i grafici bloccanti standard
    def show_blocking_plot(x, y, bx, by, xtitle, ytitle, title, xlim, ylim):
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
        print(f"Showing plot: {title} ({xtitle} vs {ytitle}). CLOSE the window to continue...")
        plt.show()

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PROPERTIES OF THE DATA SETS
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM 
    show_blocking_plot(height, foot_size, B_height, B_foot_size, 'Height', 'Foot Size', 'Input data (test set in red)', [1.30, 2.10], [3.0, 13.5])
    show_blocking_plot(height, forearm_le, B_height, B_forearm_le, 'Height', 'Forearm length', 'Input data (test set in red)', [1.30, 2.10], [30.0, 60.0])
    show_blocking_plot(height, weight, B_height, B_weight, 'Height', 'Weight', 'Input data (test set in red)', [1.30, 2.10], [40.0, 100.0])
    show_blocking_plot(height, income, B_height, B_income, 'Height', 'Income', 'Input data (test set in red)', [1.30, 2.10], [900, 4500])

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # RUN UMLAUT
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    AI = np.column_stack((height, foot_size, weight, forearm_le, income))
    BI = Book_score
    AO = np.column_stack((B_height, B_foot_size, B_weight, B_forearm_le, B_income))
    NVV = np.array([-99.0, -99.0, -99.0, -99.0, -99.0])

    X_PDF = np.arange(51) / 5.0 

    print("\nRunning UMLAUT...")
    BO, SO, _, _, _, PDF, _ = umlaut(
        AI, BI, AO, NVV,
        CLN=10,
        AVERAGE='fit',
        OPTIMIZE_DIM='yes',
        GETPDF=True,      
        X_PDF=X_PDF,      
        PSM=2,            
        scope='regression'
    )
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # RUN UMLAUT - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM

    BO_flat = np.atleast_1d(BO).flatten()
    BO_PDF = np.full_like(BO_flat, -99.0)
    QQ = ''

    print("\nProcessing PDFs and estimating output parameters...")
    for HH in range(len(BO_flat)):
        
        current_pdf = PDF[HH, :]
        max_val = np.max(current_pdf)
        
        if max_val > 0:
            IDX_max = np.where(current_pdf >= 0.8 * max_val)[0]
            BO_PDF[HH] = np.mean(X_PDF[IDX_max])
        else:
            BO_PDF[HH] = np.nan
            
        print(f"Index {HH:02d} -> Estimated Score from PDF: {BO_PDF[HH]:.4f}")

        if QQ.strip().upper() != 'Q' and not np.isnan(BO_PDF[HH]):
            plt.figure(figsize=(8, 5))
            plt.plot(X_PDF, current_pdf, color='blue', linewidth=2, label='PDF')
            plt.axvline(x=B_Book_score[HH], color='green', linestyle='--', linewidth=2, label='Actual score')
            plt.axvline(x=BO_PDF[HH], color='orange', linestyle='--', linewidth=2, label='Score from PDF')
            
            plt.text(B_Book_score[HH] + 0.1, 1.025, 'Actual score', color='green')
            plt.text(BO_PDF[HH] + 0.1, 1.125, 'Score from PDF', color='orange')
            
            plt.xlim([-0.5, 10.5])
            plt.ylim([0, 1.2])
            plt.title('Probability distribution function (press "Q" in terminal to quit loop)')
            plt.xlabel('Book score')
            plt.ylabel('Estimated probability')
            plt.grid(True, linestyle='--', alpha=0.5)
            
            plt.show(block=False)
            plt.pause(0.1)
            
            QQ = input("Press ENTER to see the next PDF, or type 'Q' + ENTER to skip: ")
            plt.close()

    # Confronto finale
    plt.figure(figsize=(7, 5))
    plt.scatter(B_Book_score, BO_PDF, marker='+', color='blue', s=40, label='PDF Estimations')
    plt.plot([0, 10], [0, 10], color='red', linestyle='--', label='1:1 Line')
    plt.title('Result of the test')
    plt.xlabel('Actual book score')
    plt.ylabel('Estimated book score (PDF)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    print("\nShowing plot: Result of the test. CLOSE the window to continue...")
    plt.show()

    print('.............................................')
    print('Uncertainty on the estimation of the output')
    print(f"{np.std(B_Book_score - BO_PDF, ddof=1):.6f}")
    print('.............................................')

    # Altri grafici di analisi finale
    show_blocking_plot(height, Book_score, B_height, BO_PDF, 'Height', 'Book score', 'UMLAUT output (in red)', [1.40, 2.10], [0.0, 10.0])
    show_blocking_plot(weight, Book_score, B_weight, BO_PDF, 'Weight', 'Book score', 'UMLAUT output (in red)', [40.0, 100.0], [0.0, 10.0])
    show_blocking_plot(foot_size, Book_score, B_foot_size, BO_PDF, 'Foot size', 'Book score', 'UMLAUT output (in red)', [3.0, 13.5], [0.0, 10.0])
    show_blocking_plot(forearm_le, Book_score, B_forearm_le, BO_PDF, 'Forearm length', 'Book score', 'UMLAUT output (in red)', [30.0, 60.0], [0.0, 10.0])
    show_blocking_plot(income, Book_score, B_income, BO_PDF, 'income', 'Book score', 'UMLAUT output', [900, 4500], [0.0, 10.0])

    print("\nExecution completed successfully.")

if __name__ == "__main__":
    ex4()
