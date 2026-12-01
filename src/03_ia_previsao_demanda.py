import sqlite3
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

print("A iniciar o módulo de IA de Previsão de Demanda (Random Forest)...")

# ==============================================================================
# 1. EXTRAIR HISTÓRICO DIÁRIO DA BASE DE DADOS SQLITE
# ==============================================================================
conn = sqlite3.connect("data/smartstock.db")
df_vendas = pd.read_sql_query("""
    SELECT data_pedido, sku, SUM(quantidade) AS qtd_vendida
    FROM movimentacoes
    GROUP BY data_pedido, sku
""", conn)
conn.close()

df_vendas["data_pedido"] = pd.to_datetime(df_vendas["data_pedido"])

# Função de Feature Engineering (extrai padrões de calendário)
def criar_features_temporais(df, coluna_data):
    df = df.copy()
    df["dia_semana"] = df[coluna_data].dt.dayofweek
    df["eh_fim_de_semana"] = (df["dia_semana"] >= 5).astype(int)
    df["mes"] = df[coluna_data].dt.month
    df["trimestre"] = df[coluna_data].dt.quarter
    df["ano"] = df[coluna_data].dt.year
    return df

features = ["dia_semana", "eh_fim_de_semana", "mes", "trimestre", "ano"]

# ==============================================================================
# 2. TREINO DO MODELO E PREVISÃO PARA OS PRÓXIMOS 30 DIAS POR SKU
# ==============================================================================
ultima_data = df_vendas["data_pedido"].max()
datas_futuras = pd.date_range(start=ultima_data + pd.Timedelta(days=1), periods=30, freq="D")

previsoes_consolidadas = []
metricas_modelo = []

for sku, grupo in df_vendas.groupby("sku"):
    # Prepara dados históricos do SKU
    grupo = criar_features_temporais(grupo, "data_pedido").sort_values("data_pedido")
    
    # Separa 80% para treino e 20% mais recentes para validação (boas práticas de séries temporais)
    corte = int(len(grupo) * 0.8)
    treino = grupo.iloc[:corte]
    teste = grupo.iloc[corte:]
    
    modelo = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    modelo.fit(treino[features], treino["qtd_vendida"])
    
    # Avalia o erro médio absoluto (MAE) nos dados de teste
    pred_teste = modelo.predict(teste[features])
    mae = mean_absolute_error(teste["qtd_vendida"], pred_teste)
    
    # Re-treina com 100% do histórico para fazer a previsão mais atualizada possível
    modelo.fit(grupo[features], grupo["qtd_vendida"])
    
    # Cria o calendário dos próximos 30 dias
    df_futuro = pd.DataFrame({"data_prevista": datas_futuras})
    df_futuro = criar_features_temporais(df_futuro, "data_prevista")
    df_futuro["sku"] = sku
    df_futuro["demanda_prevista_dia"] = np.round(modelo.predict(df_futuro[features]), 2)
    
    previsoes_consolidadas.append(df_futuro[["data_prevista", "sku", "demanda_prevista_dia"]])
    
    metricas_modelo.append({
        "sku": sku,
        "mae_erro_medio_pecas": round(mae, 2),
        "demanda_media_prevista_dia": round(df_futuro["demanda_prevista_dia"].mean(), 2),
        "demanda_total_30d": int(round(df_futuro["demanda_prevista_dia"].sum()))
    })

# ==============================================================================
# 3. GUARDAR RESULTADOS E MOSTRAR RESUMO
# ==============================================================================
df_previsoes = pd.concat(previsoes_consolidadas, ignore_index=True)
df_metricas = pd.DataFrame(metricas_modelo).sort_values("demanda_total_30d", ascending=False)

df_previsoes.to_csv("data/previsao_demanda_30d.csv", index=False)
df_metricas.to_csv("data/resumo_ia_demanda.csv", index=False)

print("\n=== PREVISÃO DE DEMANDA (PRÓXIMOS 30 DIAS) E PRECISÃO DA IA ===")
print(df_metricas.to_string(index=False))
print("\nFicheiros 'previsao_demanda_30d.csv' e 'resumo_ia_demanda.csv' guardados na pasta 'data/'.")