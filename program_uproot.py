import uproot
import pandas as pd
import awkward as ak
import time
import re

start_time = time.time()

# Konfiguracja
NEUTRAL = [12, -12, 14, -14, 16, -16, 2112]   # Neutrina i neutrony
FINAL_STATUS = 1

def sort_columns_by_suffix(df):
    def sort_key(col):
        match = re.match(r"(.+)_(\d+)", col)
        
        if match:
            prefix, num = match.groups()
            num = int(num)
            
            # Im mniejsza liczba 'rank', tym wcześniej będzie kolumna
            if "Pdg" in prefix:
                rank = 0       # Najważniejsze: Co to za cząstka?
            elif "MotherPdg" in prefix:                                 ########## raczej do usuniecia
                rank = 1       # Potem: Kto jest matką?
            elif prefix in ["px", "py", "pz"]:
                rank = 2       # Potem: Pędy
            elif "E" in prefix:
                rank = 3       # Na końcu: Energia
            else:
                rank = 4       # Wszystko inne
            
            # Zwracamy krotkę: (Numer cząstki, Priorytet, Nazwa)
            # Dzięki temu najpierw sortuje po numerze (1, 2), a wewnątrz numeru po naszej liście
            return num, rank, prefix
        
        else:
            # Kolumny bez numerków (EvtNum, EvtCode) idą na sam początek (priorytet -1)
            return -1, -1, col  
    
    return df[sorted(df.columns, key=sort_key)]


def extract_data(filename, exportname):
    print(f"Przetwarzanie: {filename}")
    tree = uproot.open(filename)["gRooTracker"]

    # Pobieramy potrzebne gałęzie do pamięci
    arrays = tree.arrays(["StdHepP4", "StdHepPdg", "StdHepStatus", 
                          "StdHepFm", "StdHepLm"])
    
    '''   
    def get_mother_pdg(idx_array, pdg_source):
        # Maskujemy indeksy -1 (brak matki), żeby nie brały ostatniej cząstki
        # Jeśli indeks >= 0, zostaje. Jeśli < 0, staje się "None"
        masked_idx = ak.mask(idx_array, idx_array >= 0)
        
        # Wyciągamy PDG używając indeksów
        # Działa wewnątrz każdego zdarzenia osobno
        mothers = pdg_source[masked_idx]
        
        # Zamieniamy None (tam gdzie był -1) na 0
        return ak.fill_none(mothers, 0)
    '''
    
    pdg_array = arrays["StdHepPdg"]
    #mother1_pdg = get_mother_pdg(arrays["StdHepFm"], pdg_array)
    #mother2_pdg = get_mother_pdg(arrays["StdHepLm"], pdg_array)
    

    # Tworzymy kompletny zestaw danych
    particles = ak.zip({
        "px": arrays["StdHepP4"][:, :, 0],
        "py": arrays["StdHepP4"][:, :, 1],
        "pz": arrays["StdHepP4"][:, :, 2],
        "E":  arrays["StdHepP4"][:, :, 3],
        "Pdg": arrays["StdHepPdg"],
        "status": arrays["StdHepStatus"],
        #"1MotherPdg": mother1_pdg,
        #"2MotherPdg": mother2_pdg,
    })

    # Konwersja do DataFrame
    df_part = ak.to_dataframe(particles).reset_index()
    df_part.rename(columns={"entry": "EvtNum"}, inplace=True)
    df_part = df_part.drop("subentry", axis=1)

    # Dane zdarzeń (EvtCode)
    df_ev = tree.arrays(["EvtCode/fString"], library="pd").reset_index()
    df_ev.rename(columns={"index": "EvtNum", "EvtCode/fString": "EvtCode"}, inplace=True)
    df_ev["EvtCode"] = df_ev["EvtCode"].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x))    
    
    # Łączymy dane cząstek z danymi zdarzeń
    total = pd.merge(df_part, df_ev, on="EvtNum")
    
    # Filtrowanie
    total = total[
        (total["status"] == FINAL_STATUS) & 
        (~total["Pdg"].isin(NEUTRAL)) &
        (total["EvtCode"].str.contains("CC") & total["EvtCode"].str.contains("QES"))
    ]

    # Sprzątanie i numerowanie (1, 2, 3, ...)
    total = total.drop(['status', 'EvtCode'], axis=1)
    total['row_number'] = total.groupby('EvtNum').cumcount() + 1

    # Zmieniamy z długiego na szeroki format (pivot)
    df_wide = total.pivot(index='EvtNum', columns='row_number')
    df_wide.columns = [f'{col}_{num}' for col, num in df_wide.columns]
    
    # Sortowanie kolumn i zapis
    df_final = pd.merge(df_ev, sort_columns_by_suffix(df_wide.reset_index()), on="EvtNum")
    df_final.fillna(0, inplace=True)
    
    # Konwersja z float na int dla kolumn PDG
    for col in df_final.columns:
        if "Pdg" in col:
            df_final[col] = df_final[col].astype(int)
    
    df_final.to_csv(exportname, index=False)
    print("Gotowe!")

# Uruchomienie
extract_data('gntp.0.ghep_numu.gtrac.root', 'numu_data_4p6.csv')
extract_data('gntp.0.ghep_nutau.gtrac.root', 'nutau_data_4p6.csv')
print(f"Czas: {time.time() - start_time:.2f} s")