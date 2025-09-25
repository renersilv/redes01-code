import os
import requests
import tarfile
import email
from email.utils import parsedate_to_datetime
import csv
from datetime import timezone

# --- CONFIGURAÇÃO DE CAMINHOS ---
# Diretório onde todos os arquivos de dados serão salvos.
# Use 'r' antes da string para tratar corretamente as barras invertidas do Windows.
DATASET_ROOT_DIR = r"C:\Users\rener.menezes\OneDrive\MIA\Projetos Python\dataset"

# URL da fonte de dados original e estável da CMU
DATA_URL = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"

# Nomes dos arquivos agora serão combinados com o diretório raiz
TAR_GZ_FILE = os.path.join(DATASET_ROOT_DIR, "enron.tar.gz")
EXTRACTED_DIR = os.path.join(DATASET_ROOT_DIR, "maildir")
OUTPUT_CSV = os.path.join(DATASET_ROOT_DIR, "enron_temporal.csv")
# ---------------------------------

def download_data():
    """Baixa o arquivo de dados se ele não existir."""
    if not os.path.exists(TAR_GZ_FILE):
        print(f"Baixando o dataset de {DATA_URL}...")
        try:
            response = requests.get(DATA_URL, stream=True)
            response.raise_for_status()  # Verifica se o request foi bem sucedido
            with open(TAR_GZ_FILE, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Download concluído.")
        except requests.exceptions.RequestException as e:
            print(f"Erro ao baixar o arquivo: {e}")
            return False
    else:
        print("Arquivo .tar.gz já existe. Pulando o download.")
    return True

def extract_data():
    """Extrai o arquivo .tar.gz se o diretório não existir."""
    if not os.path.exists(EXTRACTED_DIR):
        print(f"Extraindo os arquivos de {TAR_GZ_FILE}...")
        try:
            with tarfile.open(TAR_GZ_FILE, "r:gz") as tar:
                tar.extractall(path=DATASET_ROOT_DIR) # Extrai para o diretório de dataset
            print("Extração concluída.")
        except tarfile.TarError as e:
            print(f"Erro ao extrair o arquivo: {e}")
            return False
    else:
        print("Diretório 'maildir' já existe. Pulando a extração.")
    return True

def process_emails():
    """Processa os e-mails e cria o arquivo CSV final."""
    print("Processando e-mails para criar o CSV. Isso pode levar alguns minutos...")
    
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["source", "target", "timestamp"])
        
        processed_count = 0
        for root, _, files in os.walk(EXTRACTED_DIR):
            for filename in files:
                filepath = os.path.join(root, filename)
                try:
                    with open(filepath, "r", errors="ignore") as f:
                        msg = email.message_from_file(f)
                        
                        date_str = msg.get("Date")
                        from_str = msg.get("From")
                        to_str = msg.get("To")

                        if date_str and from_str and to_str:
                            dt = parsedate_to_datetime(date_str)
                            timestamp = int(dt.timestamp())
                            
                            sender = from_str.strip()
                            recipients = [r.strip() for r in to_str.split(',')]
                            
                            for recipient in recipients:
                                if recipient:
                                    csv_writer.writerow([sender, recipient, timestamp])
                                    
                            processed_count += 1
                            if processed_count % 10000 == 0:
                                print(f"{processed_count} e-mails processados...")

                except Exception:
                    pass

    print(f"\nProcessamento finalizado! {processed_count} e-mails foram analisados.")
    print(f"O arquivo final '{OUTPUT_CSV}' foi criado com sucesso.")

if __name__ == "__main__":
    # Garante que o diretório de destino exista
    os.makedirs(DATASET_ROOT_DIR, exist_ok=True)
    print(f"Usando o diretório para datasets: {DATASET_ROOT_DIR}")
    
    if download_data():
        if extract_data():
            process_emails()