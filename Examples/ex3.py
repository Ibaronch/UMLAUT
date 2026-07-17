import numpy as np
import matplotlib.pyplot as plt
import time
# Assicurati che l'import rispecchi la posizione del tuo file UMLAUT.py
from UMLAUT import umlaut 

def ex3():
    """
    Example 3 (Python version)
    
    Similarly to Examples 2 and 2B, in this example we consider 5
    parameters (height, foot size, weight, forearm length and income),
    one of which (income) does not correlate with the [N+1]-th
    parameter. Also in this case the [N+1]-th parameter is represented
    by the evaluation given by the people considered to a book
    titled "Physically average people are wonderful". 
    
    Compared to Example 2, in this test:
    - UMLAUT is run two times. During the first run, UMLAUT computes the
      scaling factors associated to each of the input parameters, for
      each of the analysis data considered (OUT_SCALINGS). In the second
      run, we input UMLAUT with the average scaling factors (IN_SCALINGS,
      one single value for each of the input parameters). In the second
      run, we prevent UMLAUT from further scaling the input parameters
      by setting the option OPTIMIZE_DIM to 'no'.
    
    The configuration adopted in this example allows UMLAUT to clearly
    separate the training phase, in which the scaling parameters are
    computed, from the analysis phase, where the knowledge learnt by
    UMLAUT is applied to the analysis dataset.
    PROs and CONs of this approach:
    PROs:
    - While the first run (training phase) is slow, the second one
    (analysis) is fast. When a very large amount of data has to be
    analyzed using UMLAUT, whereas the traning dataset is small, the
    configuration shown in this example allows to sensibly reduce the
    overall computational time.
    CONs:
    - Compared to the "single UMLAUT run" configuration, the output is
    less precise. In fact, in the single run configuration, the
    training of UMLAUT is performed taking into account the region of
    the parameter space that is close to each specific analysis data
    points considered. Instead, in the double run configuration, the
    training is performed considering the average scaling of the
    parameter space. These scaling factors may be very well suited for
    some of the analysis data points but not for all of them.
    """

    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # READ TRAINING AND TEST SETS FROM FILES
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    try:
        # Carichiamo solo le prime 7 colonne numeriche saltando l'intestazione
        train_data = np.loadtxt("Set_training.txt", skiprows=1, usecols=range(7))
        test_data = np.loadtxt("Set_Test.txt", skiprows=1, usecols=range(7))
    except FileNotFoundError as e:
        print(f"Error loading dataset files: {e}")
        print("Please ensure 'Set_training.txt' and 'Set_Test.txt' are in the working directory.")
        return

    # Estrazione variabili di training
    ID_trai = train_data[:, 0]
    height = train_data[:, 1]
    foot_size = train_data[:, 2]
    weight = train_data[:, 3]
    forearm_le = train_data[:, 4]
    income = train_data[:, 5]
    Book_score = train_data[:, 6]

    # Estrazione variabili di test/analisi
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
    # FIRST UMLAUT RUN
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    AI = np.column_stack((height, foot_size, weight, forearm_le, income))
    BI = Book_score
    AO = np.column_stack((B_height, B_foot_size, B_weight, B_forearm_le, B_income))
    NVV = np.array([-99.0, -99.0, -99.0, -99.0, -99.0])

    print("\nUMLAUT - first run")
    t1 = time.time()
    
    # La prima run ottimizza i pesi delle dimensioni ('yes') e restituisce out_scalings
    _, _, out_scalings, _, _, _, _ = umlaut(
        AI, BI, AO, NVV,
        CLN=10,
        AVERAGE='fit',
        OPTIMIZE_DIM='yes',
        scope='regression'
    )
    
    t2 = time.time()
    print(f"First RUN elapsed Time [s]: {t2 - t1:.4f}")
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # FIRST UMLAUT RUN - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM


    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SHOW PARAMETER SCALING COMPUTED BY UMLAUT
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # Calcoliamo la media dei fattori di scala ricavati (IN_SCALINGS)
    in_scalings = np.mean(out_scalings, axis=0)

    print('\nParameters scaling:')
    print("(height, foot_size, weight, forearm_le, income)")
    print(in_scalings)

    # Grafico dei pesi medi calcolati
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
    # SECOND UMLAUT RUN
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    print("\nUMLAUT - Second run")
    t3 = time.time()
    
    # Nella seconda run blocchiamo l'ottimizzazione ('no') e passiamo IN_SCALINGS precalcolati
    BO, SO, _, _, _, _, _ = umlaut(
        AI, BI, AO, NVV,
        CLN=10,
        AVERAGE='fit',
        OPTIMIZE_DIM='no',
        IN_SCALINGS=in_scalings,
        scope='regression'
    )
    
    t4 = time.time()
    print(f"Second RUN elapsed Time [s]: {t4 - t3:.4f}")
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # SECOND UMLAUT RUN - END
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM

 
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # COMPARE UMLAUT ESTIMATION WITH ACTUAL VALUE OF THE OUT PARAMETER
    # MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM
    # Appiattiamo BO per sicurezza prima del plotting e del calcolo dei residui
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
    ex3()
