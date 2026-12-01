import pandas as pd
import numpy as np

print("A iniciar o Motor de Decisão Automática de Compras (SmartStock AI)...\n")

# ==============================================================================
# 1. CARREGAR TODAS AS FONTES DE DADOS DO PIPELINE
# ==============================================================================
df_produtos = pd.read_csv("data/produtos.csv")
df_ia = pd.read_csv("data/resumo_ia_demanda.csv")
df_abc = pd.read_csv("data/curva_abc.csv")[["sku", "classe_abc"]]
df_reposicoes = pd.read_csv("data/reposicoes_fornecedor.csv")

# Calcula o Lead Time REAL (média e desvio-padrão) a partir do histórico de entregas
df_lt_real = df_reposicoes.groupby("sku").agg(
    lt_real_medio=("lead_time_real", "mean"),
    lt_real_desvio=("lead_time_real", "std")
).reset_index()

# Unifica tudo numa única tabela analítica (Master Table)
df = (
    df_produtos
    .merge(df_ia, on="sku", how="left")
    .merge(df_abc, on="sku", how="left")
    .merge(df_lt_real, on="sku", how="left")
)

# ==============================================================================
# 2. DEFINIR NÍVEL DE SERVIÇO (FATOR Z) CONFORME A CURVA ABC
# ==============================================================================
mapa_z = {
    "A (Crítico)": 2.33,       # 99% de nível de serviço (não pode faltar!)
    "B (Intermédio)": 1.65,    # 95% de nível de serviço
    "C (Baixo Impacto)": 1.28  # 90% de nível de serviço
}
df["fator_z"] = df["classe_abc"].map(mapa_z)

# ==============================================================================
# 3. CALCULAR STOCK DE SEGURANÇA (SS) E PONTO DE PEDIDO (ROP)
# ==============================================================================
# Usamos o MAE da IA como aproximação da variabilidade diária da demanda
df["stock_seguranca"] = np.ceil(
    df["fator_z"] * np.sqrt(
        (df["lt_real_medio"] * (df["mae_erro_medio_pecas"] ** 2)) +
        ((df["demanda_media_prevista_dia"] ** 2) * (df["lt_real_desvio"] ** 2))
    )
).astype(int)

df["ponto_pedido_rop"] = np.ceil(
    (df["demanda_media_prevista_dia"] * df["lt_real_medio"]) + df["stock_seguranca"]
).astype(int)

# Dias de cobertura do stock atual (quantos dias o stock aguenta sem comprar)
df["dias_cobertura_atual"] = np.round(df["estoque_atual"] / df["demanda_media_prevista_dia"], 1)

# ==============================================================================
# 4. REGRA DE DECISÃO AUTOMÁTICA E GERAÇÃO DE ORDEM DE COMPRA
# ==============================================================================
def definir_status(row):
    if row["estoque_atual"] <= row["stock_seguranca"]:
        return "CRÍTICO - COMPRAR JÁ"
    elif row["estoque_atual"] <= row["ponto_pedido_rop"]:
        return "REPOR AGORA"
    else:
        return "OK - STOCK SAUDÁVEL"

df["status_estoque"] = df.apply(definir_status, axis=1)

# Se precisar comprar, o sistema calcula a quantidade para cobrir 30 dias + Stock de Segurança
df["qtd_sugerida_compra"] = np.where(
    df["status_estoque"] != "OK - STOCK SAUDÁVEL",
    np.maximum(0, (df["demanda_total_30d"] + df["stock_seguranca"]) - df["estoque_atual"]),
    0
).astype(int)

df["valor_ordem_compra"] = np.round(df["qtd_sugerida_compra"] * df["custo_unit"], 2)

# Ordena por urgência e impacto financeiro
df = df.sort_values(by=["qtd_sugerida_compra", "valor_ordem_compra"], ascending=[False, False])

# ==============================================================================
# 5. EXPORTAR E APRESENTAR PAINEL DE DECISÃO NO TERMINAL
# ==============================================================================
df.to_csv("data/ordens_compra_automaticas.csv", index=False)

colunas_resumo = [
    "sku", "classe_abc", "estoque_atual", "stock_seguranca",
    "ponto_pedido_rop", "dias_cobertura_atual", "status_estoque",
    "qtd_sugerida_compra", "valor_ordem_compra"
]

print("=== MOTOR DE DECISÃO AUTOMÁTICA DE REPOSIÇÃO ===")
print(df[colunas_resumo].to_string(index=False))

total_investimento = df["valor_ordem_compra"].sum()
qtd_ordens = (df["qtd_sugerida_compra"] > 0).sum()

print("\n" + "-" * 60)
print(f"Total de Ordens de Compra geradas automaticamente: {qtd_ordens} SKUs")
print(f"Investimento total recomendado em reposição: R$ {total_investimento:,.2f}")
print("Ficheiro 'data/ordens_compra_automaticas.csv' guardado com sucesso!")