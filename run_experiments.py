"""
Script completo para experimentos de predição de arestas temporais em redes complexas.
Implementa múltiplos algoritmos de predição e avalia performance usando AUC e Precision@K.
"""

import pandas as pd
import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import warnings
import random
from datetime import datetime
import os
import sys

warnings.filterwarnings('ignore')

# =============================================================================
# SISTEMA DE LOGGING
# =============================================================================

class LogManager:
    """Gerenciador de logs que salva tanto no console quanto em arquivo."""
    
    def __init__(self, log_file=None):
        self.log_file = log_file
        self.original_stdout = sys.stdout
        
    def __enter__(self):
        if self.log_file:
            # Criar pasta Results se não existir
            os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
            self.file_handle = open(self.log_file, 'w', encoding='utf-8')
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

# =============================================================================
# 1. CONFIGURAÇÃO DOS DATASETS
# =============================================================================

CONFIGURACOES = [
    {
        'name': 'Enron',
        'filepath': r'C:\Users\rener.menezes\OneDrive\MIA\Projetos Python\dataset\enron_temporal.csv',
        'source_col': 'source',
        'target_col': 'target',
        'timestamp_col': 'timestamp',
        'time_unit': 'M',  # Janelas mensais
    },
    {
        'name': 'CollegeMsg',
        'filepath': r'C:\Users\rener.menezes\OneDrive\MIA\Projetos Python\dataset\CollegeMsg.csv',
        'source_col': 'source',
        'target_col': 'target', 
        'timestamp_col': 'timestamp',
        'time_unit': 'M',  # Janelas mensais
    }
]

# =============================================================================
# 2. FUNÇÃO DE CARREGAMENTO E PRÉ-PROCESSAMENTO
# =============================================================================

def carregar_dados(config):
    """
    Carrega e pré-processa os dados temporais de rede.
    
    Args:
        config (dict): Dicionário com configurações do dataset
        
    Returns:
        pd.DataFrame: DataFrame ordenado por timestamp
    """
    print(f"Carregando dataset {config['name']}...")
    
    # Carregar CSV
    if config['name'] == 'CollegeMsg':
        # CollegeMsg tem formato diferente (sem cabeçalho)
        df = pd.read_csv(config['filepath'], sep=' ', header=None, 
                        names=['source', 'target', 'timestamp'])
    else:
        # Enron tem cabeçalho
        df = pd.read_csv(config['filepath'])
    
    # Converter timestamp Unix para datetime
    df['datetime'] = pd.to_datetime(df[config['timestamp_col']], unit='s')
    
    # Ordenar por data
    df = df.sort_values('datetime').reset_index(drop=True)
    
    print(f"Dataset carregado: {len(df)} arestas entre {df['datetime'].min()} e {df['datetime'].max()}")
    
    return df

# =============================================================================
# 3. FUNÇÕES DOS MODELOS DE PREDIÇÃO
# =============================================================================

def jaccard_coefficient_pred(G, candidate_edges):
    """Calcula Jaccard's Coefficient para pares de nós candidatos."""
    scores = {}
    jaccard_gen = nx.jaccard_coefficient(G, candidate_edges)
    for u, v, score in jaccard_gen:
        scores[(u, v)] = score
    return scores

def adamic_adar_pred(G, candidate_edges):
    """Calcula Adamic/Adar Index para pares de nós candidatos."""
    scores = {}
    
    for u, v in candidate_edges:
        try:
            # Verificar se ambos os nós estão no grafo
            if u not in G.nodes() or v not in G.nodes():
                scores[(u, v)] = 0.0
                continue
            
            # Calcular Adamic-Adar usando NetworkX
            aa_result = list(nx.adamic_adar_index(G, [(u, v)]))
            if aa_result:
                _, _, score = aa_result[0]
                # Verificar se o score é válido
                if np.isfinite(score) and score >= 0:
                    scores[(u, v)] = score
                else:
                    scores[(u, v)] = 0.0
            else:
                scores[(u, v)] = 0.0
                
        except (ZeroDivisionError, ValueError, nx.NetworkXError):
            scores[(u, v)] = 0.0
    
    return scores

def preferential_attachment_pred(G, candidate_edges):
    """Calcula Preferential Attachment para pares de nós candidatos."""
    scores = {}
    pa_gen = nx.preferential_attachment(G, candidate_edges)
    for u, v, score in pa_gen:
        scores[(u, v)] = score
    return scores

def ccpa_pred(G, candidate_edges):
    """
    Common Neighbor and Centrality Based Parameterized Algorithm (CCPA).
    Implementação baseada em vizinhos em comum.
    
    Nota: Esta é uma implementação simplificada. A versão completa incluiria
    métricas de centralidade mais complexas.
    """
    scores = {}
    
    for u, v in candidate_edges:
        # Vizinhos em comum
        common_neighbors = len(list(nx.common_neighbors(G, u, v)))
        
        # Graus dos nós
        degree_u = G.degree(u) if u in G else 0
        degree_v = G.degree(v) if v in G else 0
        
        # Fórmula CCPA simplificada: combina vizinhos em comum com graus
        if degree_u > 0 and degree_v > 0:
            score = common_neighbors / np.sqrt(degree_u * degree_v)
        else:
            score = 0
            
        scores[(u, v)] = score
    
    return scores

# =============================================================================
# 4. FUNÇÃO DE AVALIAÇÃO
# =============================================================================

def avaliar_predicoes(scores_dict, arestas_teste, k=100):
    """
    Avalia as predições usando AUC e Precision@K.
    
    Args:
        scores_dict (dict): Dicionário com scores das predições
        arestas_teste (set): Conjunto de arestas que realmente se formaram
        k (int): Valor K para Precision@K
        
    Returns:
        tuple: (auc, precision_k)
    """
    if not scores_dict or not arestas_teste:
        return 0.0, 0.0
    
    # Verificar interseção entre predições e arestas de teste
    todas_arestas_preditas = set(scores_dict.keys())
    intersecao = todas_arestas_preditas.intersection(arestas_teste)
    
    if len(intersecao) == 0:
        # Se não há interseção, não podemos avaliar adequadamente
        return 0.0, 0.0
    
    # Ordenar predições por score (descendente)
    predicoes_ordenadas = sorted(scores_dict.items(), key=lambda x: x[1], reverse=True)
    
    # Criar arestas negativas balanceadas (mesmo número que arestas positivas da interseção)
    arestas_negativas = todas_arestas_preditas - arestas_teste
    
    # Balancear: selecionar aleatoriamente arestas negativas
    num_positivas = len(intersecao)
    if len(arestas_negativas) > num_positivas:
        arestas_negativas = set(random.sample(list(arestas_negativas), num_positivas))
    
    # Criar vetores para AUC
    y_true = []
    y_scores = []
    
    for (u, v), score in scores_dict.items():
        if (u, v) in arestas_teste:
            y_true.append(1)
            y_scores.append(score)
        elif (u, v) in arestas_negativas:
            y_true.append(0)
            y_scores.append(score)
    
    # Calcular AUC
    if len(set(y_true)) > 1 and len(y_true) > 0:
        try:
            auc = roc_auc_score(y_true, y_scores)
        except ValueError:
            auc = 0.0
    else:
        auc = 0.0
    
    # Calcular Precision@K
    top_k_predicoes = [aresta for aresta, _ in predicoes_ordenadas[:k]]
    top_k_corretas = sum(1 for aresta in top_k_predicoes if aresta in arestas_teste)
    precision_k = top_k_corretas / min(k, len(predicoes_ordenadas)) if predicoes_ordenadas else 0.0
    
    return auc, precision_k

# =============================================================================
# 5. FUNÇÃO PRINCIPAL DO EXPERIMENTO TEMPORAL
# =============================================================================

def executar_experimento_temporal(df, config, min_janelas=3):
    """
    Executa experimento de predição com janelas de tempo crescentes.
    
    Args:
        df (pd.DataFrame): DataFrame com dados temporais
        config (dict): Configuração do dataset
        min_janelas (int): Número mínimo de janelas para começar predições
        
    Returns:
        list: Lista com resultados de cada iteração
    """
    resultados = []
    
    # Criar janelas temporais
    data_inicio = df['datetime'].min()
    data_fim = df['datetime'].max()
    
    # Gerar períodos mensais
    periodos = pd.date_range(start=data_inicio, end=data_fim, freq=config['time_unit'])
    
    print(f"Executando experimento com {len(periodos)} períodos...")
    
    # Iterar sobre janelas crescentes
    for i in tqdm(range(min_janelas, len(periodos)), desc=f"Processando {config['name']}"):
        periodo_treino_fim = periodos[i]
        periodo_teste_fim = periodos[i + 1] if i + 1 < len(periodos) else data_fim
        
        # Dividir dados em treino e teste
        dados_treino = df[df['datetime'] <= periodo_treino_fim]
        dados_teste = df[(df['datetime'] > periodo_treino_fim) & 
                        (df['datetime'] <= periodo_teste_fim)]
        
        if len(dados_treino) == 0 or len(dados_teste) == 0:
            continue
        
        # Criar grafo de treino
        G_train = nx.Graph()
        for _, row in dados_treino.iterrows():
            G_train.add_edge(row[config['source_col']], row[config['target_col']])
        
        # Arestas de teste (que realmente se formaram)
        arestas_teste = set()
        for _, row in dados_teste.iterrows():
            u, v = row[config['source_col']], row[config['target_col']]
            # CORREÇÃO: Certificar que ambos os nós existem no grafo de treino e a aresta não existia
            if u in G_train.nodes() and v in G_train.nodes() and not G_train.has_edge(u, v):
                arestas_teste.add((min(u, v), max(u, v)))  # Normalizar ordem
        
        if len(arestas_teste) == 0:
            continue
        
        # Gerar candidatos (pares não conectados no grafo de treino)
        nos = list(G_train.nodes())
        candidatos = []
        
        # CORREÇÃO: Estratégia balanceada de candidatos
        max_candidatos = 10000
        
        # 1. Filtrar arestas de teste válidas (ambos os nós no grafo)
        arestas_teste_validas = set()
        for aresta in arestas_teste:
            u, v = aresta
            if u in G_train.nodes() and v in G_train.nodes():
                arestas_teste_validas.add(aresta)
        
        # 2. Incluir uma amostra das arestas de teste (max 30% dos candidatos)
        max_arestas_teste_incluir = min(len(arestas_teste_validas), max_candidatos // 3)
        
        if max_arestas_teste_incluir > 0:
            arestas_teste_amostra = random.sample(list(arestas_teste_validas), max_arestas_teste_incluir)
            candidatos.extend(arestas_teste_amostra)
        
        # 3. Completar com candidatos negativos aleatórios
        candidatos_set = set(candidatos)
        candidatos_adicionais_necessarios = max_candidatos - len(candidatos)
        candidatos_gerados = 0
        
        # Usar amostragem aleatória para eficiência
        max_tentativas = min(candidatos_adicionais_necessarios * 10, len(nos) * 50)
        tentativas = 0
        
        while candidatos_gerados < candidatos_adicionais_necessarios and tentativas < max_tentativas:
            u = random.choice(nos)
            v = random.choice(nos)
            
            if u != v and not G_train.has_edge(u, v):
                aresta_normalizada = (min(u, v), max(u, v))
                if aresta_normalizada not in candidatos_set:
                    candidatos.append(aresta_normalizada)
                    candidatos_set.add(aresta_normalizada)
                    candidatos_gerados += 1
            
            tentativas += 1
        
        if len(candidatos) == 0:
            continue
        
        # Aplicar modelos de predição
        modelos = {
            'Jaccard': jaccard_coefficient_pred,
            'Adamic_Adar': adamic_adar_pred,
            'Preferential_Attachment': preferential_attachment_pred,
            'CCPA': ccpa_pred
        }
        
        for nome_modelo, funcao_modelo in modelos.items():
            try:
                scores = funcao_modelo(G_train, candidatos)
                
                if scores:
                    auc, precision_k = avaliar_predicoes(scores, arestas_teste, k=100)
                    
                    resultado = {
                        'iteracao': i - min_janelas + 1,
                        'dataset_name': config['name'],
                        'periodo_treino_inicio': data_inicio.strftime('%Y-%m-%d'),
                        'periodo_treino_fim': periodo_treino_fim.strftime('%Y-%m-%d'),
                        'periodo_teste_inicio': (periodo_treino_fim + pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                        'periodo_teste_fim': periodo_teste_fim.strftime('%Y-%m-%d'),
                        'modelo': nome_modelo,
                        'auc': auc,
                        'precision_k_100': precision_k,
                        'num_arestas_treino': G_train.number_of_edges(),
                        'num_arestas_teste': len(arestas_teste),
                        'num_candidatos': len(candidatos)
                    }
                    
                    resultados.append(resultado)
                    
            except Exception as e:
                print(f"Erro no modelo {nome_modelo}: {str(e)}")
                continue
    
    return resultados

# =============================================================================
# 6. FUNÇÃO PRINCIPAL
# =============================================================================

def main():
    """Função principal que executa todos os experimentos."""
    # Configurar caminho do log
    results_dir = r'C:\Users\rener.menezes\OneDrive\MIA\Projetos Python\src\Redes\Trabalho01\Results'
    log_file = os.path.join(results_dir, 'registros.log')
    
    # Usar gerenciador de logs
    with LogManager(log_file):
        print("=== INÍCIO DOS EXPERIMENTOS DE PREDIÇÃO DE ARESTAS TEMPORAIS ===")
        print(f"Data/Hora: {datetime.now()}")
        print(f"Log sendo salvo em: {log_file}")
        print()
        
        todos_resultados = []
    
        for config in CONFIGURACOES:
            try:
                # Carregar dados
                df = carregar_dados(config)
                
                # Executar experimento
                resultados = executar_experimento_temporal(df, config)
                
                # Adicionar aos resultados gerais
                todos_resultados.extend(resultados)
                
                print(f"Concluído {config['name']}: {len(resultados)} resultados coletados")
                print()
                
            except Exception as e:
                print(f"Erro ao processar dataset {config['name']}: {str(e)}")
                continue
        
        # Salvar resultados em CSV
        if todos_resultados:
            df_resultados = pd.DataFrame(todos_resultados)
            
            # Caminho para salvar o arquivo
            output_path = os.path.join(results_dir, 'resultados_predicao.csv')
            df_resultados.to_csv(output_path, index=False)
            
            print(f"=== RESULTADOS SALVOS ===")
            print(f"Arquivo: {output_path}")
            print(f"Total de resultados: {len(todos_resultados)}")
            print()
            
            # Mostrar estatísticas resumidas
            print("=== ESTATÍSTICAS RESUMIDAS ===")
            resumo = df_resultados.groupby(['dataset_name', 'modelo']).agg({
                'auc': ['mean', 'std', 'count'],
                'precision_k_100': ['mean', 'std']
            }).round(4)
            
            print(resumo)
            
        else:
            print("Nenhum resultado foi coletado!")
        
        print("\n=== EXPERIMENTOS CONCLUÍDOS ===")
        print(f"Log completo salvo em: {log_file}")

if __name__ == "__main__":
    # Configurar seed para reprodutibilidade
    random.seed(42)
    np.random.seed(42)
    
    main()
