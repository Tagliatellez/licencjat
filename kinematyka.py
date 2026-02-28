import matplotlib
matplotlib.use('Agg') 

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

# Funkcja do liczenia kąta między dwoma wektorami
def angle(a, b):
    dot_product = np.dot(a, b)
    length_a = np.linalg.norm(a)
    length_b = np.linalg.norm(b)
    clip_dot = np.clip(dot_product / (length_a * length_b), -1.0, 1.0)
    return np.arccos(clip_dot)

# Funkcja ładująca dane z formatu .csv
def loading_data(file, angle_func, pion_decay_channel=False):
    df = pd.read_csv(file)
    
    final_data = []

    total_counts = []
    clean_counts = []

    NEUTRAL_PDGS = {22, -3122, 3122, -3212, 3212,
                        -421, 421, -311, 311, -130, 130, 2000000101, 1000180400, 310, 3322, -3322, 221, 331, 443, 111} 
    PROTON_THRESHOLD = 0.2 # GeV/c

    # Maksymalny numer cząstki w kolumnach pasujących do wzorca "Pdg_liczba"
    particle_indices = [int(x.split('_')[1]) for x in df.columns if x.startswith('Pdg_')]
    if not particle_indices:
        return [], [], []
    max_particle_idx = max(particle_indices)

    # Iteracja po zdarzeniach
    for _, row in df.iterrows():
        charged_particles = [] 
        
        n_total = 0   # Licznik wszystkich cząstek
        n_charged = 0 # Licznik naładowanych cząstek
        has_neutral = False
        
        # Iteracja po cząstkach z tego zdarzenia
        for i in range(1, max_particle_idx + 1):
            pdg_col = f'Pdg_{i}'
            
            if pdg_col in df.columns and row[pdg_col] != 0:
                pid = int(row[f'Pdg_{i}'])
                pdg = row[f'Pdg_{i}']
                px, py, pz = row[f'px_{i}'], row[f'py_{i}'], row[f'pz_{i}']
                E   = row[f'E_{i}']
                momentum = np.linalg.norm([px, py, pz])
                transverse_momentum = np.linalg.norm([px, py])

                if abs(pid) == 2212 and momentum <= PROTON_THRESHOLD:
                    continue

                n_total += 1

                if abs(pid) in NEUTRAL_PDGS:
                    has_neutral = True
                    continue 
                else:
                    n_charged += 1
                    charged_particles.append([E, pdg, px, py, pz, transverse_momentum, momentum])

        # Krotności cząstek
        total_counts.append(n_total)
        if not has_neutral:
            clean_counts.append(n_charged)
        
        if len(charged_particles) == 2 and not has_neutral:
            parts_array = np.array(charged_particles)
            pids = parts_array[:, 1] # Kolumna z PDG
            
            product_particle = -211 if pion_decay_channel else 13

            if product_particle in pids and 2212 in pids:

                p1 = parts_array[parts_array[:, 1] == 2212][0] # Proton
                p2 = parts_array[parts_array[:, 1] == product_particle][0] # Mion lub pion
                
                # Wektory pędu [px, py, pz] są na indeksach 2, 3, 4
                vec1 = p1[2:5]
                vec2 = p2[2:5]
                
                # Kąt między cząstkami (alpha)
                alpha_val = angle_func(vec1, vec2)
                
                # Kąt mionu względem osi Z (theta)
                theta_val = angle_func(np.array([0, 0, 1]), vec2)
                
                total_energy = p1[0] + p2[0]
                
                # Wektor wynikowy
                processed_event = [
                    p1[4], p1[5], p1[6],       # Proton: pz, pT, p
                    p2[4], p2[5], p2[6],       # Mion/pion: pz, pT, p
                    alpha_val * 180 / np.pi,   # Alpha (stopnie)
                    theta_val * 180 / np.pi,   # Theta (stopnie)
                    total_energy               # Energia całkowita
                ]
                
                final_data.append(processed_event)

    # Numpy array [N_events, 9]
    return np.array(final_data).reshape(-1, 9), total_counts, clean_counts

# Funkcja rysująca histogramy krotności
def plot_multiplicity(data1, data2, label1, label2, title, pdf):
    """Rysuje histogramy krotności."""
    bins = np.arange(1.5, 10.5, 1)
    
    #hist1, _ = np.histogram(data1, bins=bins, density=True)
    hist2, _ = np.histogram(data2, bins=bins, density=True)
    
    x = np.arange(2, 10) 
    x = x[:len(hist2)]

    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    
    #ax.bar(x - 0.2, hist1, width=0.4, label=fr'symulacja {label1}', alpha=0.7, color='royalblue')
    ax.bar(x, hist2, width=0.8, label=fr'Symulacja {label2}', alpha=0.7, color='crimson')              #zmienione połozenia i szerokości słupków
    
    ax.set_ylabel('Znormalizowana liczba zdarzeń', fontsize=16)
    ax.set_xlabel(title, fontsize=16)
    ax.set_xticks(x)

    ax.set_xlim(1.5, 9.5)

    #ax.set_title(f'Porównanie krotności: {title}')
    ax.legend(fontsize=16)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Zapis do PDF
    pdf.savefig(fig)
    plt.close(fig)
    
# Funkcja rysująca siatkę histogramów 3x3
def plot_kinematics_grid(data_v1, data_v2, label1, label2, pdf, is_pion_v1, is_pion_v2, pythia_comparison=True):
    """Rysuje siatkę histogramów"""     
    
    if is_pion_v1 == is_pion_v2 and pythia_comparison:
        if is_pion_v1:
            p_text = "pionu"
            p_symbol = r'\pi^-' 
        else:
            p_text = "mionu"
            p_symbol = r'\mu^-' 

        parameter_dict = {
        0: [0, 'Pęd podłużny protonu, $p_z$ [GeV/c]', (0, 2.5)], 
        1: [1, 'Pęd poprzeczny protonu, $p_T$ [GeV/c]', (0, 1.5)], 
        #2: [2, 'Pęd całkowity protonu, $p_{tot}$ [GeV/c]', (0.2, 2.5)], 
        2: [3, fr'Pęd podłużny {p_text} $({p_symbol})$, $p_z$ [GeV/c]', (0, 7)],             #zmieniona numeracja, żeby generować tylko potrzebne wykresy
        3: [4, fr'Pęd poprzeczny {p_text} $({p_symbol})$, $p_T$ [GeV/c]', (0, 1.75)], 
        #5: [5, fr'Pęd całkowity {p_text} $({p_symbol})$, $p_{{tot}}$ [GeV/c]', (0, 7)],  
        4: [6, fr'Kąt rozlotu {p_text} $({p_symbol})$ i protonu, $\alpha$ [stopnie]', (0, 180)], 
        5: [7, fr'Kąt emisji {p_text} $({p_symbol})$ względem wiązki $\nu$, $\theta$ [stopnie]', (0, 75)], 
        #8: [8, fr'Suma energi protonu i {p_text}, $E_p + E_{{p_symbol}}$ [GeV]', (0, 8.5)]
        }

        fig, axs = plt.subplots(3, 2, figsize=(12, 12))
        flat_axs = axs.flatten()

        N_hist = 6 # Liczba histogramów do wygenerowania

    else:
        if is_pion_v1:
            p_symbol1 = r'\pi^-'
        else:
            p_symbol1 = r'\mu^-'

        if is_pion_v2:
            p_symbol2 = r'\pi^-'
        else:
            p_symbol2 = r'\mu^-'

        parameter_dict = {
            #0: [0, 'Pęd podłużny protonu, $p_z$ [GeV/c]', (0, 2.5)], 
            #1: [1, 'Pęd poprzeczny protonu, $p_T$ [GeV/c]', (0, 1.6)], 
            #2: [2, 'Pęd całkowity protonu, $p_{tot}$ [GeV/c]', (0.2, 2.5)], 
            0: [3, fr'Pęd podłużny cząstki $x$, $p_z$ [GeV/c]', (0, 7)],             
            1: [4, fr'Pęd poprzeczny cząstki $x$, $p_T$ [GeV/c]', (0, 1.75)], 
            #5: [5, fr'Pęd całkowity cząstki, $p_{{całk.}}$ [GeV/c]', (0, 7)],  
            2: [6, fr'Kąt rozlotu cząstki $x$ i protonu, $\alpha$ [stopnie]', (0, 180)], 
            3: [7, fr'Kąt emisji cząstki $x$ względem wiązki $\nu$, $\theta$ [stopnie]', (0, 75)], 
            #8: [8, fr'Suma energi protonu i cząstki , $E_p + E_{{p_symbol}}$ [GeV]', (0, 8.5)]
        }

        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        flat_axs = axs.flatten()

        N_hist = 4 # Liczba histogramów do wygenerowania
    
    fig.suptitle(f'{label1} vs {label2} - Kinematyka', fontsize=16)

    for i in range(N_hist): #zmieniona numeracja, żeby generować tylko potrzebne wykresy
        ax = flat_axs[i]
        col_idx, x_label, hist_range = parameter_dict[i]
        
        vals1 = data_v1[:, col_idx]
        vals2 = data_v2[:, col_idx]

        counts1, edges = np.histogram(vals1, bins=50, range=hist_range, density=True)
        counts2, _     = np.histogram(vals2, bins=50, range=hist_range, density=True)
        
        w = edges[2] - edges[1]
        centers = (edges[:-1] + edges[1:]) / 2

        if is_pion_v1 == is_pion_v2:
            ax.bar(centers, counts1, width=w, alpha=0.5, color='royalblue', label=fr'symulacja {label1}')
            ax.bar(centers, counts2, width=w, alpha=0.5, color='crimson', label=fr'symulacja {label2}')
        else:
            ax.bar(centers, counts1, width=w, alpha=0.5, color='royalblue', label=fr'dla $x={p_symbol1}$ symulacji {label1}')
            ax.bar(centers, counts2, width=w, alpha=0.5, color='crimson', label=fr'dla $x={p_symbol2}$ symulacji {label2}')
        
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel('Znormalizowana liczba zdarzeń', fontsize=12)
        
        ax.set_xlim(hist_range)
        
        if i == 0:
            ax.legend(fontsize=10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) 
    
    pdf.savefig(fig)
    plt.close(fig)


# Główna funkcja porównująca dwie wersje symulacji
def compare_simulation_versions(file_v1, file_v2, name_v1, name_v2, pdf, is_pion_v1=False, is_pion_v2=False, all_hist=True):
    print(f"--- Przetwarzanie: {name_v1} vs {name_v2} ---")
    
    type1 = "Pion" if is_pion_v1 else "Muon"
    type2 = "Pion" if is_pion_v2 else "Muon"

    # Strona tytułowa dla sekcji w PDF
    fig = plt.figure(figsize=(10, 6))
    plt.text(0.5, 0.5, f"Porównanie:\n{name_v1} ({type1})\nvs\n{name_v2} ({type2})", 
             ha='center', va='center', fontsize=24)
    plt.axis('off')
    pdf.savefig(fig)
    plt.close(fig)

    d1, tot1, cln1 = loading_data(file_v1, angle, pion_decay_channel=is_pion_v1)
    d2, tot2, cln2 = loading_data(file_v2, angle, pion_decay_channel=is_pion_v2)

    if all_hist:
        plot_multiplicity(tot1, tot2, name_v1, name_v2, "Krotność wszystkich produktów reakcji", pdf=pdf)
        plot_multiplicity(cln1, cln2, name_v1, name_v2, "Krotność naładowanych produktów reakcji", pdf=pdf)

    if len(d1) > 0 and len(d2) > 0:
        plot_kinematics_grid(d1, d2, name_v1, name_v2, pdf=pdf, is_pion_v1=is_pion_v1, is_pion_v2=is_pion_v2)
    else:
        print("Brak danych po filtracji!")


# Uruchomienie i zapis do pliku PDF

# Nazwa pliku wynikowego
output_filename = "Ostateczne_wykresy1.pdf"

print(f"Generowanie raportu do pliku: {output_filename}")

with PdfPages(output_filename) as pdf:
    
    # 1. Numu 4.6 vs 6.6
    #compare_simulation_versions('numu_data_4p6.csv', 'numu_data_6p6.csv', r'$\nu_\mu$ genie342 pythia6', r'$\nu_\mu$ genie362 pythia6', pdf=pdf)
    
    # 2. Numu 6.6 vs 6.8
    compare_simulation_versions('numu_data_6p6.csv', 'numu_data_6p8.csv', r'$\nu_\mu$ w GENIE 3.6.2 i PYTHIA 6', r'$\nu_\mu$ w GENIE 3.6.2 i PYTHIA 8', pdf=pdf)
    
    # 3. Nutau 4.6 vs 6.6
    #compare_simulation_versions('nutau_data_4p6.csv', 'nutau_data_6p6.csv', r'$\nu_\tau$ genie342 pythia6', r'$\nu_\tau$ genie362 pythia6', pdf=pdf)

    # 4. Nutau 6.6 vs 6.8
    compare_simulation_versions('nutau_data_6p6.csv', 'nutau_data_6p8.csv', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 6', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 8', pdf=pdf)
    
    # 5. Nutau (Pion) 4.6 vs 6.6
    #compare_simulation_versions('nutau_data_4p6.csv', 'nutau_data_6p6.csv', r'$\nu_\tau$ genie342 pythia6', r'$\nu_\tau (\pi)$ genie362 pythia6', pdf=pdf, is_pion_v1=True, is_pion_v2=True)

    # 6. Nutau (Pion) 6.6 vs 6.8
    compare_simulation_versions('nutau_data_6p6.csv', 'nutau_data_6p8.csv', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 6', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 8', pdf=pdf, is_pion_v1=True, is_pion_v2=True)
    
    # 7. Numu vs nutau 6.6
    compare_simulation_versions('numu_data_6p6.csv', 'nutau_data_6p6.csv', r'$\nu_\mu$ w GENIE 3.6.2 i PYTHIA 6', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 6', pdf=pdf, all_hist=False)
    
    # 8. Numu vs nutau 6.8
    compare_simulation_versions('numu_data_6p8.csv', 'nutau_data_6p8.csv', r'$\nu_\mu$ w GENIE 3.6.2 i PYTHIA 8', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 8', pdf=pdf, all_hist=False)
    # 9. Numu vs nutau (Pion) 6.6
    compare_simulation_versions('numu_data_6p6.csv', 'nutau_data_6p6.csv', r'$\nu_\mu$ w GENIE 3.6.2 i PYTHIA 6', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 6', pdf=pdf, is_pion_v2=True, all_hist=False)
    # 10. Numu vs nutau (Pion) 6.8
    compare_simulation_versions('numu_data_6p8.csv', 'nutau_data_6p8.csv', r'$\nu_\mu$ w GENIE 3.6.2 i PYTHIA 8', r'$\nu_\tau$ w GENIE 3.6.2 i PYTHIA 8', pdf=pdf, is_pion_v2=True, all_hist=False)

print("Gotowe! Wszystkie wykresy zapisane w pliku PDF.")