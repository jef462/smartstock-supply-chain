import streamlit as st
import pandas as pd
import numpy as np
import sqlite3

st.set_page_config(page_title="SmartStock AI — Supply Chain", layout="wide")

# ==============================================================================
# 1. CARREGAMENTO DE DADOS
# ==============================================================================
@st.cache_data
def carregar_dados():
    df_ordens = pd.read_csv("data/ordens_compra_automaticas.csv")
    df_prev = pd.read_csv("data/previsao_demanda_30d.csv")
    conn = sqlite3.connect("data/smartstock.db")
    df_otif = pd.read_sql_query("""
        SELECT regiao_cliente,
               ROUND(AVG(entregue_no_prazo) * 100.0, 2) AS otif_pct,
               COUNT(id_pedido) AS total_pedidos
        FROM movimentacoes
        GROUP BY regiao_cliente
    """, conn)
    conn.close()
    return df_ordens, df_prev, df_otif

df_ordens, df_prev, df_otif = carregar_dados()

# ==============================================================================
# 2. BARRA LATERAL: SIMULADOR DE CENÁRIOS (WHAT-IF)
# ==============================================================================
st.sidebar.title("Simulador de Cenários")
st.sidebar.markdown("Ajusta os parâmetros para recalcular as ordens de compra em tempo real:")

dias_cobertura_alvo = st.sidebar.slider("Cobertura desejada (dias)", min_value=15, max_value=60, value=30, step=5)
fator_demanda = st.sidebar.slider("Variação esperada na procura (%)", min_value=-20, max_value=50, value=0, step=5)
filtro_classe = st.sidebar.multiselect(
    "Filtrar Curva ABC",
    options=df_ordens["classe_abc"].unique(),
    default=df_ordens["classe_abc"].unique()
)

# Recalcula a simulação com base nos controlos da barra lateral
df_sim = df_ordens[df_ordens["classe_abc"].isin(filtro_classe)].copy()
multiplicador = 1 + (fator_demanda / 100.0)
df_sim["demanda_simulada_periodo"] = np.ceil(df_sim["demanda_media_prevista_dia"] * dias_cobertura_alvo * multiplicador).astype(int)
df_sim["qtd_compra_simulada"] = np.maximum(0, (df_sim["demanda_simulada_periodo"] + df_sim["stock_seguranca"]) - df_sim["estoque_atual"]).astype(int)
df_sim["custo_simulado"] = np.round(df_sim["qtd_compra_simulada"] * df_sim["custo_unit"], 2)

# ==============================================================================
# 3. CABEÇALHO E KPIs EXECUTIVOS
# ==============================================================================
st.title("SmartStock AI — Controlo de Stock e Reposição Automática")
st.caption("Sistema de Apoio à Decisão em Supply Chain com Machine Learning (Random Forest) e SQL")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Investimento em Reposição", f"R$ {df_sim['custo_simulado'].sum():,.2f}")
col2.metric("SKUs em Estado Crítico", int((df_sim["status_estoque"] == "CRÍTICO - COMPRAR JÁ").sum()))
col3.metric("OTIF Médio (Entregas no Prazo)", f"{df_otif['otif_pct'].mean():.1f}%")
col4.metric("Peças a Comprar (Simulação)", f"{int(df_sim['qtd_compra_simulada'].sum()):,}")

st.divider()

# ==============================================================================
# 4. TABELA DE ORDENS DE COMPRA E EXPORTAÇÃO PARA ERP
# ==============================================================================
st.subheader("Motor de Ordens de Compra Automáticas")

colunas_exibir = [
    "sku", "nome", "fornecedor", "classe_abc", "estoque_atual",
    "stock_seguranca", "ponto_pedido_rop", "dias_cobertura_atual",
    "status_estoque", "qtd_compra_simulada", "custo_simulado"
]
st.dataframe(df_sim[colunas_exibir], use_container_width=True, hide_index=True)

csv_export = df_sim[colunas_exibir].to_csv(index=False).encode("utf-8")
st.download_button(
    label="Exportar Ordens de Compra (CSV para ERP)",
    data=csv_export,
    file_name="ordens_compra_aprovadas.csv",
    mime="text/csv"
)

st.divider()

# ==============================================================================
# 5. GRÁFICOS ANALÍTICOS (PREVISÃO DA IA + OTIF LOGÍSTICO)
# ==============================================================================
esq, dir_col = st.columns(2)

with esq:
    st.subheader("Previsão de Procura por SKU (Próximos 30 Dias)")
    sku_escolhido = st.selectbox("Seleciona o SKU:", df_ordens["sku"].unique())
    df_sku_prev = df_prev[df_prev["sku"] == sku_escolhido].set_index("data_prevista")
    st.line_chart(df_sku_prev["demanda_prevista_dia"])

with dir_col:
    st.subheader("Desempenho Logístico — OTIF por Região (%)")
    st.bar_chart(df_otif.set_index("regiao_cliente")["otif_pct"])