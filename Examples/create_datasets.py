import numpy as np

def create_datasets():
    # 50 volte la dimensione del campione base
    N_new_el = 50

    # =====================================================================
    # Campione Base per i set di Training e Test
    # =====================================================================
    height = np.array([
        1.55, 1.60, 1.625, 1.65, 1.67, 1.69, 1.70, 1.71, 1.72, 1.73, 
        1.74, 1.745, 1.748, 1.75, 1.752, 1.755, 1.76, 1.77, 1.78, 1.79, 
        1.80, 1.825, 1.85, 1.90
    ])

    foot_size = np.array([
        4.2, 4.4, 4.6, 4.8, 5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 
        6.25, 6.5, 6.75, 6.9, 7.0, 7.1, 7.33, 7.66, 8.0, 8.5, 
        9.0, 9.5, 10.0, 10.5
    ])

    weight = np.array([
        50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0, 64.0, 66.0, 67.0, 
        68.0, 69.0, 70.0, 71.0, 72.0, 73.0, 74.0, 76.0, 78.0, 80.0, 
        82.0, 84.0, 86.0, 88.0
    ])

    forearm_le = np.array([
        38.5, 39.0, 39.5, 40.0, 40.5, 41.0, 41.5, 42.0, 42.25, 42.4, 
        42.5, 42.6, 42.75, 43.0, 43.5, 44.0, 44.5, 45.0, 45.5, 46.0, 
        46.5, 47.0, 47.5, 48.0
    ])

    Book_score = np.array([
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.25, 8.5, 
        8.75, 9.0, 9.0, 8.75, 8.5, 8.25, 8.0, 7.0, 6.0, 5.0, 
        4.0, 3.0, 2.0, 1.0
    ])
    # =====================================================================

    N_el = len(height)  # Numero di elementi nel campione originale (24)
    total_size = N_new_el * N_el # 1200 elementi in totale

    # Pre-allocazione dei vettori per il dataset completo
    new_height = np.zeros(total_size)
    new_foot_size = np.zeros(total_size)
    new_weight = np.zeros(total_size)
    new_forearm_le = np.zeros(total_size)
    new_income = np.zeros(total_size)
    new_Book_score = np.zeros(total_size)
    new_Book_apprec = np.empty(total_size, dtype='<U5')

    # Funzione di supporto per generare il rumore RAN1
    # Equivalente a: 4 variabili uniformi positive e 4 negative
    def get_ran1(size):
        return (np.random.random(size) - np.random.random(size) +
                np.random.random(size) - np.random.random(size) +
                np.random.random(size) - np.random.random(size) +
                np.random.random(size) - np.random.random(size))

    # Generazione dei dati sintetici tramite loop
    for RR in range(N_new_el):
        start_idx = RR * N_el
        end_idx = (RR + 1) * N_el
        
        # Height
        ran = get_ran1(N_el)
        new_height[start_idx:end_idx] = height + np.mean(height) * ran * 0.02
        
        # Foot size
        ran = get_ran1(N_el)
        new_foot_size[start_idx:end_idx] = foot_size + np.mean(foot_size) * ran * 0.05
        
        # Weight
        ran = get_ran1(N_el)
        new_weight[start_idx:end_idx] = weight + np.mean(weight) * ran * 0.1
        
        # Forearm length
        ran = get_ran1(N_el)
        new_forearm_le[start_idx:end_idx] = forearm_le + np.mean(forearm_le) * ran * 0.02
        
        # Income
        ran = get_ran1(N_el)
        new_income[start_idx:end_idx] = 2500 * (1.0 + ran * 0.3)
        
        # Book Score
        ran = get_ran1(N_el)
        new_Book_score[start_idx:end_idx] = Book_score + np.mean(Book_score) * ran * 0.1

    # Classificazione dicotomica dell'apprezzamento del libro
    new_Book_apprec[new_Book_score > 5] = 'yes'
    new_Book_apprec[new_Book_score <= 5] = 'no'

    # RANDOMIZZAZIONE DELL'ORDINE DEI PUNTI (Shuffle)
    idx_ran = np.random.permutation(total_size)
    
    new_height = new_height[idx_ran]
    new_foot_size = new_foot_size[idx_ran]
    new_weight = new_weight[idx_ran]
    new_forearm_le = new_forearm_le[idx_ran]
    new_income = new_income[idx_ran]          # Rimescolato coerentemente
    new_Book_score = new_Book_score[idx_ran]
    new_Book_apprec = new_Book_apprec[idx_ran]

    # =====================================================================
    # SCRITTURA DEI FILE DI TEST E DI TRAINING
    # =====================================================================
    header = "      ID     height   foot_size    weight  forearm_le  income     Book_score  Book_apprec\n"
    
    # Formato di scrittura IDL tradotto: (i8, 1x, 6(f10.4, 1x), A5, 1x)
    row_format = "{:8d} {:10.4f} {:10.4f} {:10.4f} {:10.4f} {:10.4f} {:10.4f} {:<5s} \n"

    # Apriamo i file
    with open("Set_training.txt", "w") as fo1, \
         open("Set_Test.txt", "w") as fo2, \
         open("Set_complete.txt", "w") as fo3:
         
        # Scrittura dell'intestazione
        fo1.write(header)
        fo2.write(header)
        fo3.write(header)

        half_size = total_size // 2

        for MM in range(total_size):
            line = row_format.format(
                MM, new_height[MM], new_foot_size[MM], new_weight[MM], 
                new_forearm_le[MM], new_income[MM], new_Book_score[MM], 
                new_Book_apprec[MM]
            )
            
            # Scrittura divisa a metà tra Training e Test
            if MM < half_size:
                fo1.write(line)  # Training
            else:
                fo2.write(line)  # Test
                
            # Scrittura del dataset completo
            fo3.write(line)

    print("Successo! File 'Set_training.txt', 'Set_Test.txt' e 'Set_complete.txt' generati con successo.")

if __name__ == "__main__":
    create_datasets()
