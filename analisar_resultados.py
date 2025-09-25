"""
Script para Análise de Resultados de Predição de Arestas
Autor: Assistente de Programação Python
Data: Setembro 2025

Este script carrega os resultados de experimentos de predição de arestas e gera
tabelas e visualizações para analisar a performance dos modelos.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import warnings
import os
import sys
from datetime import datetime

# Configurações
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# =============================================================================
# SISTEMA DE LOGGING
# =============================================================================

class LogManager:
    """Gerenciador de logs que salva tanto no console quanto em arquivo."""
    
    def __init__(self, log_file=None, mode='a'):  # 'a' para append (adicionar ao arquivo existente)
        self.log_file = log_file
        self.mode = mode
        self.original_stdout = sys.stdout
        
    def __enter__(self):
        if self.log_file:
            # Criar pasta Results se não existir
            os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
            self.file_handle = open(self.log_file, self.mode, encoding='utf-8')
            sys.stdout = self.TeeOutput(self.original_stdout, self.file_handle)
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.log_file:
            sys.stdout = self.original_stdout
            self.file_handle.close()
    
    class TeeOutput:
        """Classe que escreve simultaneamente no console e no arquivo."""
        def __init__(self, stdout, file_handle):
            self.stdout = stdout
            self.file_handle = file_handle
            
        def write(self, text):
            self.stdout.write(text)
            self.file_handle.write(text)
            self.file_handle.flush()  # Força escrita imediata
            
        def flush(self):
            self.stdout.flush()
            self.file_handle.flush()

# Pasta para salvar os resultados
PASTA_RESULTADOS = 'Redes/Trabalho01/Results'

# Caminho completo para o diretório de resultados
RESULTS_DIR = r'C:\Users\rener.menezes\OneDrive\MIA\Projetos Python\src\Redes\Trabalho01\Results'

def carregar_dados(arquivo='resultados_predicao.csv'):
    """
    Carrega os dados do arquivo CSV.
    
    Args:
        arquivo (str): Nome do arquivo CSV com os resultados
        
    Returns:
        pd.DataFrame: Dataframe com os dados carregados
    """
    # Lista de possíveis caminhos para o arquivo
    caminhos_possiveis = [
        arquivo,  # Caminho original
        f'Results/{arquivo}',  # Pasta Results
        f'Redes/Trabalho01/Results/{arquivo}',  # Caminho completo relativo
        f'src/Redes/Trabalho01/Results/{arquivo}'  # Caminho alternativo
    ]
    
    for caminho in caminhos_possiveis:
        try:
            df = pd.read_csv(caminho)
            print(f"✓ Dados carregados com sucesso de: {caminho}")
            print(f"✓ Registros encontrados: {len(df)}")
            print(f"✓ Colunas disponíveis: {list(df.columns)}")
            return df
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"❌ Erro ao carregar dados de {caminho}: {e}")
            continue
    
    print(f"❌ Erro: Arquivo '{arquivo}' não encontrado em nenhum dos caminhos:")
    for caminho in caminhos_possiveis:
        print(f"   • {caminho}")
    return None

def tarefa_1_tabela_resumo(df):
    """
    Tarefa 1: Carregar os Dados e Gerar Tabela de Resumo
    
    Agrupa os resultados por dataset e modelo, calculando médias de AUC e Precision@100.
    """
    print("\n" + "="*60)
    print("TAREFA 1: TABELA DE RESUMO DA PERFORMANCE")
    print("="*60)
    
    # Agrupa por dataset e modelo, calculando médias
    resumo = df.groupby(['dataset_name', 'modelo']).agg({
        'auc': 'mean',
        'precision_k_100': 'mean'
    }).round(4)
    
    # Formata a tabela para impressão
    print("\nRESUMO DA PERFORMANCE MÉDIA POR DATASET E MODELO:")
    print("-" * 55)
    print(f"{'Dataset':<15} {'Modelo':<20} {'AUC Médio':<12} {'Precision@100':<15}")
    print("-" * 55)
    
    for (dataset, modelo), row in resumo.iterrows():
        print(f"{dataset:<15} {modelo:<20} {row['auc']:<12.4f} {row['precision_k_100']:<15.4f}")
    
    print("-" * 55)
    return resumo

def tarefa_2_graficos_barras(df):
    """
    Tarefa 2: Gerar Gráficos de Barras Comparativos (Performance Média)
    
    Cria gráficos de barras para cada dataset mostrando AUC médio por modelo.
    """
    print("\n" + "="*60)
    print("TAREFA 2: GRÁFICOS DE BARRAS COMPARATIVOS")
    print("="*60)
    
    datasets = df['dataset_name'].unique()
    
    for dataset in datasets:
        # Filtra dados do dataset
        df_dataset = df[df['dataset_name'] == dataset]
        
        # Calcula AUC médio por modelo
        auc_medio = df_dataset.groupby('modelo')['auc'].mean().sort_values(ascending=False)
        
        # Cria o gráfico
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(x=auc_medio.index, y=auc_medio.values)
        
        # Personaliza o gráfico
        plt.title(f'Performance Média (AUC) no Dataset {dataset.title()}', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Modelo', fontsize=12)
        plt.ylabel('AUC Médio', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
        # Adiciona valores nas barras
        for i, v in enumerate(auc_medio.values):
            ax.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        # Salva o gráfico na pasta Results
        nome_arquivo = f'comparacao_auc_{dataset.lower().replace(" ", "_")}.png'
        caminho_completo = os.path.join(PASTA_RESULTADOS, nome_arquivo)
        plt.savefig(caminho_completo, dpi=300, bbox_inches='tight')
        print(f"✓ Gráfico salvo: {caminho_completo}")
        plt.close()

def tarefa_3_graficos_linha_tempo(df):
    """
    Tarefa 3: Gerar Gráficos de Linha (Performance ao Longo do Tempo)
    
    Cria gráficos de linha mostrando evolução do AUC ao longo do tempo.
    """
    print("\n" + "="*60)
    print("TAREFA 3: GRÁFICOS DE LINHA (EVOLUÇÃO TEMPORAL)")
    print("="*60)
    
    # Converte período_teste_fim para datetime
    df['periodo_teste_fim'] = pd.to_datetime(df['periodo_teste_fim'])
    
    datasets = df['dataset_name'].unique()
    
    for dataset in datasets:
        # Filtra dados do dataset
        df_dataset = df[df['dataset_name'] == dataset]
        
        # Cria o gráfico
        plt.figure(figsize=(12, 7))
        
        # Gráfico de linha com uma linha para cada modelo
        sns.lineplot(data=df_dataset, x='periodo_teste_fim', y='auc', 
                    hue='modelo', marker='o', linewidth=2, markersize=6)
        
        # Personaliza o gráfico
        plt.title(f'Evolução da Performance (AUC) no Dataset {dataset.title()}', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Data do Período de Teste', fontsize=12)
        plt.ylabel('AUC', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Modelo', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Salva o gráfico na pasta Results
        nome_arquivo = f'evolucao_auc_{dataset.lower().replace(" ", "_")}.png'
        caminho_completo = os.path.join(PASTA_RESULTADOS, nome_arquivo)
        plt.savefig(caminho_completo, dpi=300, bbox_inches='tight')
        print(f"✓ Gráfico salvo: {caminho_completo}")
        plt.close()

# Função tarefa_4_crescimento_rede removida - gráficos não faziam sentido analítico

def tarefa_5_visualizacao_subgrafo():
    """
    Tarefa 5: Visualização de Subgrafo (Placeholder)
    
    Esta função é um placeholder para análises mais aprofundadas de predições específicas.
    """
    print("\n" + "="*60)
    print("TAREFA 5: VISUALIZAÇÃO DE SUBGRAFO (PLACEHOLDER)")
    print("="*60)
    print("Esta função deve ser implementada e chamada manualmente pelo usuário")
    print("para análises específicas de predições em subgrafos da rede.")
    print("\nParâmetros necessários:")
    print("- caminho_dados_originais: Path para os dados originais da rede")
    print("- data_analise: Data específica para análise")
    print("- id_no_central: ID do nó central para análise do subgrafo")
    print("- raio_subgrafo: Raio do subgrafo a ser analisado")
    print("- modelo_escolhido: Modelo para fazer as predições")

def visualizar_predicoes_subgrafo(caminho_dados_originais, data_analise, 
                                id_no_central, raio_subgrafo=2, modelo_escolhido=None):
    """
    Função placeholder para visualização de predições em subgrafo.
    
    Esta função precisa ser implementada pelo usuário conforme suas necessidades
    específicas de análise de subgrafos.
    
    Args:
        caminho_dados_originais (str): Caminho para os dados originais da rede
        data_analise (str): Data para análise no formato 'YYYY-MM-DD'
        id_no_central (int/str): ID do nó central para construir o subgrafo
        raio_subgrafo (int): Raio do subgrafo (padrão: 2)
        modelo_escolhido (str): Nome do modelo para fazer predições
        
    Returns:
        None: Esta é uma função placeholder
    """
    print(f"🔧 IMPLEMENTAÇÃO NECESSÁRIA:")
    print(f"   - Carregar dados originais de: {caminho_dados_originais}")
    print(f"   - Analisar data: {data_analise}")
    print(f"   - Nó central: {id_no_central}")
    print(f"   - Raio do subgrafo: {raio_subgrafo}")
    print(f"   - Modelo: {modelo_escolhido}")
    print("\n   Esta função deve:")
    print("   1. Carregar a rede original")
    print("   2. Extrair subgrafo centrado no nó especificado")
    print("   3. Aplicar o modelo de predição")
    print("   4. Visualizar as predições mais prováveis")
    print("   5. Destacar arestas existentes vs. preditas")

def gerar_estatisticas_adicionais(df):
    """
    Gera estatísticas adicionais sobre os dados.
    """
    print("\n" + "="*60)
    print("ESTATÍSTICAS ADICIONAIS")
    print("="*60)
    
    print(f"\n📊 VISÃO GERAL DOS DADOS:")
    print(f"   • Total de experimentos: {len(df)}")
    print(f"   • Datasets únicos: {df['dataset_name'].nunique()}")
    print(f"   • Modelos únicos: {df['modelo'].nunique()}")
    print(f"   • Iterações por dataset: {df.groupby('dataset_name')['iteracao'].nunique().to_dict()}")
    
    print(f"\n📈 ESTATÍSTICAS DE PERFORMANCE:")
    print(f"   • AUC médio geral: {df['auc'].mean():.4f}")
    print(f"   • AUC mediano: {df['auc'].median():.4f}")
    print(f"   • Desvio padrão AUC: {df['auc'].std():.4f}")
    print(f"   • Precision@100 médio: {df['precision_k_100'].mean():.4f}")
    
    print(f"\n🔢 ESTATÍSTICAS DA REDE:")
    print(f"   • Arestas de treino (média): {df['num_arestas_treino'].mean():.0f}")
    print(f"   • Arestas de teste (média): {df['num_arestas_teste'].mean():.0f}")
    print(f"   • Candidatos (média): {df['num_candidatos'].mean():.0f}")

def main():
    """
    Função principal que executa todas as tarefas de análise.
    """
    # Configurar caminho do log (append ao arquivo existente)
    log_file = os.path.join(RESULTS_DIR, 'registros.log')
    
    # Usar gerenciador de logs em modo append
    with LogManager(log_file, mode='a'):
        print("\n" + "=" * 70)
        print("🚀 INICIANDO ANÁLISE DE RESULTADOS DE PREDIÇÃO DE ARESTAS")
        print(f"📅 Data/Hora: {datetime.now()}")
        print("=" * 70)
        
        # Carrega os dados
        df = carregar_dados('resultados_predicao.csv')
        if df is None:
            print("❌ Erro: Não foi possível carregar os dados. Encerrando análise.")
            return
    
        # Verifica se todas as colunas necessárias estão presentes
        colunas_necessarias = [
            'iteracao', 'dataset_name', 'periodo_treino_inicio', 'periodo_treino_fim',
            'periodo_teste_inicio', 'periodo_teste_fim', 'modelo', 'auc', 
            'precision_k_100', 'num_arestas_treino', 'num_arestas_teste', 'num_candidatos'
        ]
        
        colunas_faltantes = [col for col in colunas_necessarias if col not in df.columns]
        if colunas_faltantes:
            print(f"❌ Erro: Colunas faltantes no arquivo: {colunas_faltantes}")
            return
        
        # Executa todas as tarefas
        try:
            # Tarefa 1: Tabela de resumo
            resumo = tarefa_1_tabela_resumo(df)
            
            # Tarefa 2: Gráficos de barras
            tarefa_2_graficos_barras(df)
            
            # Tarefa 3: Gráficos de linha temporal
            tarefa_3_graficos_linha_tempo(df)
            
            # Tarefa 4: Removida - gráficos AUC vs tamanho da rede não faziam sentido
            
            # Tarefa 5: Placeholder para visualização de subgrafo
            tarefa_5_visualizacao_subgrafo()
            
            # Estatísticas adicionais
            gerar_estatisticas_adicionais(df)
            
            print("\n" + "="*70)
            print("✅ ANÁLISE CONCLUÍDA COM SUCESSO!")
            print(f"✅ Todos os gráficos foram salvos na pasta: {PASTA_RESULTADOS}")
            print(f"📄 Log completo salvo em: {log_file}")
            print("="*70)
            
        except Exception as e:
            print(f"❌ Erro durante a análise: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
