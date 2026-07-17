import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from UMLAUT import umlaut

def load_data(filename, col_names):
    """
    Legge il file in modo robusto, isolando solo le prime 7 colonne 
    ed eliminando eventuali intestazioni testuali o colonne extra.
    """
    # Legge il file separando per spazi bianchi senza vincoli sul numero di colonne
    df = pd.read_csv(filename, delim_whitespace=True, comment=';', header=None)
    
    # Se la prima riga contiene del testo non numerico, la scartiamo (header non commentato)
    if isinstance(df.iloc[0, 0], str) and not df.iloc[0, 0].replace('.','',1).isdigit():
        df = df.iloc[1:].reset_index(drop=True)
        
    # Prendiamo SOLO le prime 7 colonne, ignorando l'ottava colonna fantasma del file
    df = df.iloc[:, :7]
    
    # Assegniamo i 7 nomi corretti
    df.columns = col_names
    return df.astype(float)

def ex5():
    """
     Example 5
      Similar to Example 2, but in this case we use UMLAUT to estimate two
      parameters (forearm length and Book score) at the same time instead
      of just one, as in the previous examples.
    """
    # Nomi delle colonne in ordine
    train_cols = ['ID_trai', 'height', 'foot_size', 'weight', 'forearm_le', 'income', 'Book_score']
    test_cols = ['ID_test', 'B_height', 'B_foot_size', 'B_weight', 'B_forearm_le', 'B_income', 'B_Book_score']

    # Caricamento sicuro (converte tutto a float, evitando stringhe nell'array)
    train_df = load_data("Set_training.txt", train_cols)
    test_df = load_data("Set_Test.txt", test_cols)

    # Estrazione array NumPy
    height = train_df['height'].values
    foot_size = train_df['foot_size'].values
    weight = train_df['weight'].values
    forearm_le = train_df['forearm_le'].values
    income = train_df['income'].values
    Book_score = train_df['Book_score'].values

    B_height = test_df['B_height'].values
    B_foot_size = test_df['B_foot_size'].values
    B_weight = test_df['B_weight'].values
    B_forearm_le = test_df['B_forearm_le'].values
    B_income = test_df['B_income'].values
    B_Book_score = test_df['B_Book_score'].values

    print("Dati caricati correttamente. Apertura grafici...")
    print("👉 NOTA: Per avanzare al grafico successivo, CHIUDI la finestra del plot corrente.")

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
    plt.show()  # Blocca l'esecuzione finché non chiudi la finestra

    # Plot 2: Height vs Weight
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

    # Plot 3: Height vs Income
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
    # RUN UMLAUT
    # =================================================================
    AI = np.column_stack((height, foot_size, weight, income))
    BI = np.column_stack((Book_score, forearm_le))  # Array 2D (N, 2) -> O_DIM = 2
    AO = np.column_stack((B_height, B_foot_size, B_weight, B_income))
    NVV = np.array([-99.0, -99.0, -99.0, -99.0])

    print("\nRunning UMLAUT...")
    BO, SO, out_scalings, _, _, _, _ = umlaut(
        AI, BI, AO, NVV, CLN=10, AVERAGE='fit', OPTIMIZE_DIM='yes'
    )
    
    # Estraiamo le due colonne stimate da BO
    BO_book = BO[:, 0]
    BO_forearm = BO[:, 1]

    # =================================================================
    # COMPARE UMLAUT ESTIMATION WITH ACTUAL VALUE OF THE OUT PARAMETERS
    # =================================================================
    # Test Output 1: Book Score
    plt.figure(figsize=(7, 5))
    plt.scatter(B_Book_score, BO_book, color='blue', marker='o')
    plt.plot([-100, 100], [-100, 100], color='red', linestyle='--')
    plt.xlim([min(B_Book_score)-0.5, max(B_Book_score)+0.5])
    plt.ylim([min(BO_book)-0.5, max(BO_book)+0.5])
    plt.title('Result of the test')
    plt.xlabel('Actual book score')
    plt.ylabel('Estimated book score')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()
    
    print('.............................................')
    print('Uncertainty on the estimation of the 1st output')
    print('(sigma associated to estimated book score):')
    print(np.std(B_Book_score - BO_book))
    print('.............................................')

    # Test Output 2: Forearm Length
    plt.figure(figsize=(7, 5))
    plt.scatter(B_forearm_le, BO_forearm, color='blue', marker='o')
    plt.plot([-100, 100], [-100, 100], color='red', linestyle='--')
    plt.xlim([35, 50])
    plt.ylim([35, 50])
    plt.title('Result of the test')
    plt.xlabel('Actual forearm length')
    plt.ylabel('Estimated forearm length')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()
    
    print('.............................................')
    print('Uncertainty on the estimation of the 2nd output')
    print('(sigma associated to estimated forearm length):')
    print(np.array(np.std(B_forearm_le - BO_forearm)))
    print('.............................................')

    # =================================================================
    # OTHER ANALYSIS (UMLAUT Output plots vs Input Features)
    # =================================================================
    features = [
        (height, B_height, [1.40, 2.10], 'Height'),
        (weight, B_weight, [40.0, 100.0], 'Weight'),
        (foot_size, B_foot_size, [3.0, 13.5], 'Foot size'),
        (income, B_income, [900, 4500], 'Income')
    ]

    # --- FIRST PARAMETER (Book score) ---
    for train_f, test_f, xrange_val, label in features:
        plt.figure(figsize=(7, 5))
        plt.scatter(train_f, Book_score, color='blue', marker='o', alpha=0.5, label='Actual (Train)')
        plt.scatter(test_f, BO_book, color='red', marker='x', s=35, label='UMLAUT Output')
        plt.xlim(xrange_val)
        plt.ylim([0, 10.0])
        plt.xlabel(label)
        plt.ylabel('Book score')
        plt.title('UMLAUT output (in red) - Book Score')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()

    # --- SECOND PARAMETER (Forearm length) ---
    for train_f, test_f, xrange_val, label in features:
        plt.figure(figsize=(7, 5))
        plt.scatter(train_f, forearm_le, color='blue', marker='o', alpha=0.5, label='Actual (Train)')
        plt.scatter(test_f, BO_forearm, color='red', marker='x', s=35, label='UMLAUT Output')
        plt.xlim(xrange_val)
        plt.ylim([35, 50])
        plt.xlabel(label)
        plt.ylabel('Forearm length')
        plt.title('UMLAUT output (in red) - Forearm Length')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()

    print("\nAnalysis completed.")

if __name__ == "__main__":
    ex5()
