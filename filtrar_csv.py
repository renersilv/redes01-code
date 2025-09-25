import pandas as pd
import os

# --- CONFIGURAÇÃO DE CAMINHOS ---
# Define o diretório base para os datasets
DATASET_ROOT_DIR = r"C:\Users\rener.menezes\OneDrive\MIA\Projetos Python\dataset"

# Define o nome do arquivo de entrada e de saída
INPUT_CSV = os.path.join(DATASET_ROOT_DIR, "enron_temporal_full.csv")
OUTPUT_CSV = os.path.join(DATASET_ROOT_DIR, "enron_temporal.csv")
# ---------------------------------

# --- CONFIGURAÇÃO DO FILTRO DE DATA ---
# Período válido para manter os registros (Enron: 2000 apenas)
MIN_YEAR = 2000
MAX_YEAR = 2000
START_YEAR = 2000  # Data de início para manter os registros
START_MONTH = 1
START_DAY = 1
END_YEAR = 2000    # Data final para manter os registros
END_MONTH = 12
END_DAY = 31
# ------------------------------------

def filtrar_dataset():
    """
    Carrega o CSV completo, filtra por data e salva um novo CSV menor.
    """
    print(f"Carregando o arquivo: {INPUT_CSV}...")
    try:
        df = pd.read_csv(INPUT_CSV)
        print(f"Arquivo carregado com sucesso. Total de {len(df)} registros.")
    except FileNotFoundError:
        print(f"ERRO: O arquivo de entrada não foi encontrado em '{INPUT_CSV}'")
        print("Por favor, verifique se o arquivo CSV completo está no lugar certo.")
        return

    # Converte a coluna de timestamp (segundos desde 1970) para o formato de data
    # O 'utc=True' é importante para padronizar o fuso horário
    print("Convertendo timestamps para datas...")
    df['date'] = pd.to_datetime(df['timestamp'], unit='s', utc=True)
    
    # Mostra estatísticas das datas antes da filtragem
    print(f"Período original: {df['date'].min()} a {df['date'].max()}")
    print(f"Registros por ano:")
    year_counts = df['date'].dt.year.value_counts().sort_index()
    for year, count in year_counts.items():
        print(f"  {year}: {count:,} registros")
    
    # Remove datas inválidas (fora do período esperado da Enron: 2000 apenas)
    print(f"\nFiltrando datas válidas (entre {MIN_YEAR} e {MAX_YEAR})...")
    mask_valid_years = (df['date'].dt.year >= MIN_YEAR) & (df['date'].dt.year <= MAX_YEAR)
    df_valid = df[mask_valid_years].copy()
    
    print(f"Registros removidos por datas inválidas: {len(df) - len(df_valid):,}")
    print(f"Período após correção: {df_valid['date'].min()} a {df_valid['date'].max()}")

    # Define as datas de corte para início e fim do período de análise
    start_date = pd.Timestamp(f"{START_YEAR}-{START_MONTH}-{START_DAY}", tz="UTC")
    end_date = pd.Timestamp(f"{END_YEAR}-{END_MONTH}-{END_DAY}", tz="UTC")

    # Aplica o filtro final por período específico
    print(f"\nFiltrando registros de {start_date.date()} até {end_date.date()}...")
    df_filtrado = df_valid[(df_valid['date'] >= start_date) & (df_valid['date'] <= end_date)].copy()

    print(f"Filtragem final concluída. Total de {len(df_filtrado)} registros restantes.")
    
    # Mostra estatísticas finais
    print(f"\nEstatísticas finais:")
    print(f"  Período: {df_filtrado['date'].min()} a {df_filtrado['date'].max()}")
    print(f"  Total de registros: {len(df_filtrado):,}")
    print(f"  Registros únicos por ano:")
    final_year_counts = df_filtrado['date'].dt.year.value_counts().sort_index()
    for year, count in final_year_counts.items():
        print(f"    {year}: {count:,} registros")

    # Remove a coluna de data auxiliar que criamos (APÓS mostrar as estatísticas)
    df_filtrado = df_filtrado.drop(columns=['date'])

    # Salva o novo dataframe em um novo arquivo CSV
    print(f"\nSalvando o arquivo filtrado em: {OUTPUT_CSV}...")
    df_filtrado.to_csv(OUTPUT_CSV, index=False)

    print("\n✅ Processo concluído com sucesso!")
    print(f"O arquivo '{os.path.basename(OUTPUT_CSV)}' foi salvo e está pronto para análise.")
    print(f"Dados inválidos foram removidos e o período foi ajustado para análise temporal.")

if __name__ == "__main__":
    filtrar_dataset()