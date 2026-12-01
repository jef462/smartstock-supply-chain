import sqlite3
import pandas as pd

# ==============================================================================
# 1. CARGA DE DADOS (ETL: CSV -> SQLITE)
# ==============================================================================
print("A carregar ficheiros CSV para a base de dados SQLite...")

# Cria (ou liga-se) à base de dados na pasta data/
conn = sqlite3.connect("data/smartstock.db")

# Lê os 3 CSVs e grava-os como tabelas relacionais
pd.read_csv("data/produtos.csv").to_sql("produtos", conn, if_exists="replace", index=False)
pd.read_csv("data/movimentacoes_logistica.csv").to_sql("movimentacoes", conn, if_exists="replace", index=False)
pd.read_csv("data/reposicoes_fornecedor.csv").to_sql("reposicoes", conn, if_exists="replace", index=False)

print("Base de dados 'data/smartstock.db' criada com sucesso!\n")

# ==============================================================================
# 2. CONSULTA SQL 1: CURVA ABC (PARETO) COM WINDOW FUNCTIONS
# ==============================================================================
query_abc = """
WITH vendas_sku AS (
    SELECT 
        p.sku,
        p.nome,
        p.categoria,
        SUM(m.quantidade) AS total_unidades,
        ROUND(SUM(m.valor_total), 2) AS faturacao_total
    FROM movimentacoes m
    JOIN produtos p ON m.sku = p.sku
    GROUP BY p.sku, p.nome, p.categoria
),
acumulado AS (
    SELECT 
        *,
        ROUND(
            SUM(faturacao_total) OVER (ORDER BY faturacao_total DESC) * 100.0 /
            SUM(faturacao_total) OVER (), 2
        ) AS pct_acumulado
    FROM vendas_sku
)
SELECT 
    sku,
    nome,
    total_unidades,
    faturacao_total,
    pct_acumulado,
    CASE 
        WHEN pct_acumulado <= 80.0 THEN 'A (Crítico)'
        WHEN pct_acumulado <= 95.0 THEN 'B (Intermédio)'
        ELSE 'C (Baixo Impacto)'
    END AS classe_abc
FROM acumulado
ORDER BY faturacao_total DESC;
"""

df_abc = pd.read_sql_query(query_abc, conn)
print("=== 1. CURVA ABC DE FATURAÇÃO (PARETO) ===")
print(df_abc.to_string(index=False))
print("\n")

# ==============================================================================
# 3. CONSULTA SQL 2: OTIF (ENTREGAS NO PRAZO) POR REGIÃO
# ==============================================================================
query_otif = """
SELECT 
    regiao_cliente,
    COUNT(id_pedido) AS total_pedidos,
    ROUND(AVG(prazo_previsto_dias), 1) AS prazo_previsto_medio,
    ROUND(AVG(tempo_transito_real_dias), 1) AS transito_real_medio,
    ROUND(AVG(entregue_no_prazo) * 100.0, 2) AS otif_pct
FROM movimentacoes
GROUP BY regiao_cliente
ORDER BY otif_pct ASC;
"""

df_otif = pd.read_sql_query(query_otif, conn)
print("=== 2. INDICADOR LOGÍSTICO OTIF POR REGIÃO ===")
print(df_otif.to_string(index=False))
print("\n")

# ==============================================================================
# 4. CONSULTA SQL 3: DESEMPENHO DOS FORNECEDORES (ATRASOS DE REPOSIÇÃO)
# ==============================================================================
query_fornecedores = """
SELECT 
    fornecedor,
    COUNT(id_compra) AS total_compras,
    ROUND(AVG(lead_time_previsto), 1) AS lt_previsto_dias,
    ROUND(AVG(lead_time_real), 1) AS lt_real_dias,
    ROUND(AVG(fornecedor_atrasou) * 100.0, 2) AS taxa_atraso_pct
FROM reposicoes
GROUP BY fornecedor
ORDER BY taxa_atraso_pct DESC;
"""

df_forn = pd.read_sql_query(query_fornecedores, conn)
print("=== 3. DESEMPENHO DE FORNECEDORES (LEAD TIME) ===")
print(df_forn.to_string(index=False))

# Guarda o resultado da Curva ABC para usarmos no motor de decisão (Fase 5)
df_abc.to_csv("data/curva_abc.csv", index=False)

conn.close()