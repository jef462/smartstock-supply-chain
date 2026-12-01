import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# 1. GARANTIR REPRODUTIBILIDADE
# O seed(42) trava a aleatoriedade: toda vez que rodar, gera os mesmos números.
# Isso é boa prática em Ciência de Dados para testes e auditoria.
np.random.seed(42)

# Garante que a pasta 'data' existe
os.makedirs("data", exist_ok=True)

print("Iniciando simulação de Supply Chain (SmartStock AI)...")

# ==============================================================================
# 2. TABELA DIMENSÃO: PRODUTOS (SKUs) E FORNECEDORES
# ==============================================================================
produtos_lista = [
    {"sku": "SKU-001", "nome": "Pastilha de Freio Dianteira", "categoria": "Freios", "fornecedor": "Bosch Auto", "custo_unit": 85.00, "preco_venda": 165.00, "lead_time_medio": 5, "lead_time_desvio": 1.5, "demanda_base_dia": 18, "estoque_atual": 110},
    {"sku": "SKU-002", "nome": "Filtro de Óleo Motor", "categoria": "Motor", "fornecedor": "Mann Filter", "custo_unit": 22.00, "preco_venda": 49.90, "lead_time_medio": 3, "lead_time_desvio": 0.8, "demanda_base_dia": 35, "estoque_atual": 140},
    {"sku": "SKU-003", "nome": "Amortecedor Traseiro", "categoria": "Suspensão", "fornecedor": "Cofap Ind", "custo_unit": 190.00, "preco_venda": 340.00, "lead_time_medio": 7, "lead_time_desvio": 2.0, "demanda_base_dia": 10, "estoque_atual": 45},
    {"sku": "SKU-004", "nome": "Correia Dentada", "categoria": "Motor", "fornecedor": "Continental", "custo_unit": 60.00, "preco_venda": 125.00, "lead_time_medio": 6, "lead_time_desvio": 1.5, "demanda_base_dia": 15, "estoque_atual": 95},
    {"sku": "SKU-005", "nome": "Bateria 60Ah Selada", "categoria": "Elétrica", "fornecedor": "Moura Distrib", "custo_unit": 260.00, "preco_venda": 450.00, "lead_time_medio": 4, "lead_time_desvio": 1.0, "demanda_base_dia": 12, "estoque_atual": 30},
    {"sku": "SKU-006", "nome": "Disco de Freio Ventilado", "categoria": "Freios", "fornecedor": "Fremax", "custo_unit": 140.00, "preco_venda": 270.00, "lead_time_medio": 6, "lead_time_desvio": 1.8, "demanda_base_dia": 14, "estoque_atual": 80},
    {"sku": "SKU-007", "nome": "Vela de Ignição Iridium", "categoria": "Elétrica", "fornecedor": "NGK Brasil", "custo_unit": 45.00, "preco_venda": 95.00, "lead_time_medio": 4, "lead_time_desvio": 1.0, "demanda_base_dia": 25, "estoque_atual": 120},
    {"sku": "SKU-008", "nome": "Kit Embreagem Completo", "categoria": "Transmissão", "fornecedor": "LuK Sistemas", "custo_unit": 420.00, "preco_venda": 780.00, "lead_time_medio": 10, "lead_time_desvio": 3.0, "demanda_base_dia": 5, "estoque_atual": 22},
    {"sku": "SKU-009", "nome": "Radiador de Água Alumínio", "categoria": "Arrefecimento", "fornecedor": "Valeo", "custo_unit": 310.00, "preco_venda": 590.00, "lead_time_medio": 8, "lead_time_desvio": 2.5, "demanda_base_dia": 6, "estoque_atual": 35},
    {"sku": "SKU-010", "nome": "Lâmpada LED H7 Farol", "categoria": "Elétrica", "fornecedor": "Philips Auto", "custo_unit": 55.00, "preco_venda": 119.00, "lead_time_medio": 3, "lead_time_desvio": 0.7, "demanda_base_dia": 22, "estoque_atual": 75},
]

df_produtos = pd.DataFrame(produtos_lista)
df_produtos.to_csv("data/produtos.csv", index=False)

# ==============================================================================
# 3. TABELA FATO: DEMANDA DIÁRIA E LOGÍSTICA DE SAÍDA (ATÉ O CLIENTE)
# ==============================================================================
# Período de simulação: 2 anos completos (2025-01-01 até 2026-11-30)
datas = pd.date_range(start="2025-01-01", end="2026-11-30", freq="D")

regioes = {
    "Sudeste": {"peso": 0.50, "prazo_padrao": 2},
    "Sul": {"peso": 0.20, "prazo_padrao": 4},
    "Nordeste": {"peso": 0.15, "prazo_padrao": 6},
    "Centro-Oeste": {"peso": 0.10, "prazo_padrao": 5},
    "Norte": {"peso": 0.05, "prazo_padrao": 8},
}
lista_regioes = list(regioes.keys())
pesos_regioes = [r["peso"] for r in regioes.values()]

movimentacoes = []
id_pedido = 10001

for data in datas:
    # Sazonalidade mensal: novembro e dezembro têm +25% de demanda (férias/revisões)
    fator_mes = 1.25 if data.month in [11, 12] else (1.10 if data.month == 7 else 1.0)
    
    # Sazonalidade semanal: sábado e domingo vendem menos (-45%)
    fator_dia_semana = 0.55 if data.weekday() >= 5 else 1.0
    
    # Tendência leve de crescimento da empresa ao longo de 2026 (+8%)
    fator_crescimento = 1.08 if data.year == 2026 else 1.0

    for _, prod in df_produtos.iterrows():
        media_ajustada = prod["demanda_base_dia"] * fator_mes * fator_dia_semana * fator_crescimento
        
        # Distribuição de Poisson: padrão estatístico para contagem de vendas diárias
        qtd_vendida = np.random.poisson(lam=media_ajustada)
        
        if qtd_vendida > 0:
            regiao = np.random.choice(lista_regioes, p=pesos_regioes)
            prazo_previsto = regioes[regiao]["prazo_padrao"]
            
            # Tempo de separação no galpão (0 ou 1 dia)
            dias_separacao = np.random.choice([0, 1], p=[0.75, 0.25])
            data_saida = data + timedelta(days=int(dias_separacao))
            
            # Simula atraso no transporte (12% de chance de atrasar, sobe para 22% em Nov/Dez)
            prob_atraso = 0.22 if data.month in [11, 12] else 0.12
            atraso = np.random.choice([0, 1, 2, 3], p=[1 - prob_atraso, prob_atraso * 0.5, prob_atraso * 0.35, prob_atraso * 0.15])
            
            tempo_transito_real = prazo_previsto + int(atraso)
            data_entrega = data_saida + timedelta(days=tempo_transito_real)
            entregue_no_prazo = 1 if tempo_transito_real <= prazo_previsto else 0
            
            movimentacoes.append({
                "id_pedido": f"PED-{id_pedido}",
                "data_pedido": data.strftime("%Y-%m-%d"),
                "sku": prod["sku"],
                "quantidade": qtd_vendida,
                "valor_total": round(qtd_vendida * prod["preco_venda"], 2),
                "regiao_cliente": regiao,
                "data_saida_galpao": data_saida.strftime("%Y-%m-%d"),
                "prazo_previsto_dias": prazo_previsto,
                "tempo_transito_real_dias": tempo_transito_real,
                "data_entrega_cliente": data_entrega.strftime("%Y-%m-%d"),
                "entregue_no_prazo": entregue_no_prazo
            })
            id_pedido += 1

df_movimentacoes = pd.DataFrame(movimentacoes)
df_movimentacoes.to_csv("data/movimentacoes_logistica.csv", index=False)

# ==============================================================================
# 4. TABELA FATO: REPOSIÇÕES DE FORNECEDORES (ENTRADAS NO GALPÃO)
# ==============================================================================
reposicoes = []
id_compra = 5001

# Simula compras feitas a cada ~15 dias por produto
datas_compras = pd.date_range(start="2025-01-05", end="2026-11-20", freq="15D")

for data_c in datas_compras:
    for _, prod in df_produtos.iterrows():
        # Quantidade comprada baseada em ~15 dias de demanda
        qtd_compra = int(prod["demanda_base_dia"] * 15 * np.random.uniform(0.9, 1.15))
        
        # Lead Time real varia em torno da média (Distribuição Normal)
        lt_real = int(round(np.random.normal(prod["lead_time_medio"], prod["lead_time_desvio"])))
        lt_real = max(1, lt_real)  # Nunca pode ser menor que 1 dia
        
        data_chegada = data_c + timedelta(days=lt_real)
        atrasou_fornecedor = 1 if lt_real > prod["lead_time_medio"] else 0
        
        reposicoes.append({
            "id_compra": f"OC-{id_compra}",
            "data_compra": data_c.strftime("%Y-%m-%d"),
            "sku": prod["sku"],
            "fornecedor": prod["fornecedor"],
            "quantidade_comprada": qtd_compra,
            "custo_total_compra": round(qtd_compra * prod["custo_unit"], 2),
            "lead_time_previsto": prod["lead_time_medio"],
            "lead_time_real": lt_real,
            "data_chegada_galpao": data_chegada.strftime("%Y-%m-%d"),
            "fornecedor_atrasou": atrasou_fornecedor
        })
        id_compra += 1

df_reposicoes = pd.DataFrame(reposicoes)
df_reposicoes.to_csv("data/reposicoes_fornecedor.csv", index=False)

print("-" * 50)
print("Simulação concluída com sucesso!")
print(f"Produtos gerados: {len(df_produtos)} SKUs")
print(f"Pedidos de saída (clientes): {len(df_movimentacoes):,} registros")
print(f"Ordens de compra (fornecedores): {len(df_reposicoes):,} registros")
print("Arquivos salvos na pasta 'data/'.")