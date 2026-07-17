import numpy as np
import matplotlib.pyplot as plt
# Assicurati che l'import rispecchi la posizione del tuo file UMLAUT.py
from UMLAUT import umlaut 

def ex2B():
    """
    Example 2-B (Python version)
    
    Difference with Example 2:
    - The same sample used for training UMLAUT is also used to test
      it. The "test=True" (equivalent to IDL's /test keyword) of UMLAUT is 
      set to this purpose. This configuration allows the user to estimate 
      accuracy and precision of UMLAUT exploiting the entire available 
      reference dataset (no need to divide it into training and test sets), 
      WITHOUT INTRODUCING OVERFITTING PROBLEMS. This is possible thanks to
      the so-called "leave one out" validation strategy. (see Baronchelli
      et al. 2020 for more details). This possibility presents some
      interesting advantages. First of all, there is no need to create 
      multiple datasets from a given reference sample (less coding
      required outside UMLAUT). UMLAUT can be directly inputed with the
      entire reference sample. Secondarily, if the amount of data that
      can be used to train and test UMLAUT is limited, then dividing the
      sample in two separate samples reduces the accuracy. Using the
      entire sample allows to use more data, resulting in a more precise
      estimation of the actual accuracy. Note: the difference in the
      estimated accuracy between the two different approaches (ex2 and
      ex2B) is low when large training and test sets are used.
    IMPORTANT:  We stress on the fact that no overfitting is introduced;
    see literature on the "leave one out strategy" (Allen 1974; Stone
    1974; Hastie et al. 2001) and Baronchelli et al 2021 for theoretical
    and empirical demonstrations of this approach. 
    """

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # READ COMPLETE SAMPLE FROM FILE
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    try:
        # Carichiamo solo le prime 7 colonne numeriche saltando l'intestazione
        complete_data = np.loadtxt("Set_complete.txt", skiprows=1, usecols=range(7))
    except FileNotFoundError as e:
        print(f"Error loading dataset file: {e}")
        print("Please ensure 'Set_complete.txt' is in the working directory.")
        return

    # Estrazione variabili di training dal dataset completo
    ID_trai = complete_data[:, 0]
    height = complete_data[:, 1]
    foot_size = complete_data[:, 2]
    weight = complete_data[:, 3]
    forearm_le = complete_data[:, 4]
    income = complete_data[:, 5]
    Book_score = complete_data[:, 6]

    # Impostiamo il set di test identico a quello di training
    ID_test = ID_trai
    B_height = height
    B_foot_size = foot_size
    B_weight = weight
    B_forearm_le = forearm_le
    B_income = income
    B_Book_score = Book_score
    # I set di training e test sono ora IDENTICI!
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # READ COMPLETE SAMPLE FROM FILE - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM 


    # Funzione di supporto per i grafici bloccanti (stile IDL)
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
        print(f"Showing plot: {title} ({xtitle} vs {ytitle}). CLOSE the plot window to continue...")
        plt.show()

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PROPERTIES OF THE DATA SETS
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM 
    show_blocking_plot(height, foot_size, B_height, B_foot_size,
                       'Height', 'Foot Size', 'Input data (test set in red)', [1.30, 2.10], [3.0, 13.5])

    show_blocking_plot(height, forearm_le, B_height, B_forearm_le,
                       'Height', 'Forearm length', 'Input data (test set in red)', [1.30, 2.10], [30.0, 60.0])

    show_blocking_plot(height, weight, B_height, B_weight,
                       'Height', 'Weight', 'Input data (test set in red)', [1.30, 2.10], [40.0, 100.0])

    show_blocking_plot(height, income, B_height, B_income,
                       'Height', 'Income', 'Input data (test set in red)', [1.30, 2.10], [900, 4500])
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PROPERTIES OF THE DATA SETS - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM 


    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # RUN UMLAUT
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # Prepariamo gli array di input
    AI = np.column_stack((height, foot_size, weight, forearm_le, income))
    BI = Book_score
    AO = np.column_stack((B_height, B_foot_size, B_weight, B_forearm_le, B_income))
    NVV = np.array([-99.0, -99.0, -99.0, -99.0, -99.0])

    print("\nRunning UMLAUT (with test / leave-one-out option)...")
    
    # Eseguiamo UMLAUT passando test=True (corrispondente a /test in IDL)
    BO, SO, out_scalings, _, _, _, _ = umlaut(
        AI, BI, AO, NVV,
        CLN=10,
        AVERAGE='fit',
        OPTIMIZE_DIM='yes',
        test=True, # Attiva la validazione leave-one-out
        scope='regression'
    )
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # RUN UMLAUT - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM


    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PARAMETER SCALING COMPUTED BY UMLAUT
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    in_scalings = np.mean(out_scalings, axis=0)

    print('\nParameters scaling:')
    print("(height, foot_size, weight, forearm_le, income)")
    print(in_scalings)

    # Grafico dei pesi medi delle dimensioni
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

    # Calcolo della deviazione standard campionaria (sigma in IDL -> ddof=1)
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
    ex2B()
