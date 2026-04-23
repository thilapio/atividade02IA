import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

file_path = 'logistics_dataset_with_maintenance_required.csv'
df = pd.read_csv(file_path)

print("--- ITEM 4: INSPEÇÃO INICIAL ---")

print("\nPrimeiras linhas (Head):")
print(df.head())

print("\nÚltimas linhas (Tail):")
print(df.tail())

print(f"\nTamanho do dataset (linhas, colunas): {df.shape}")

print("\nInformações do Dataset:")
df.info()

print("\nValores nulos por coluna:")
print(df.isnull().sum())

print("\nResumo Estatístico:")
print(df.describe())

# --- ITEM 5: SELEÇÃO E FILTROS ---
print("\n" + "="*30)
print("ITEM 5: SELEÇÃO E FILTROS")

selecao_colunas = df[['Vehicle_ID', 'Make_and_Model', 'Maintenance_Cost', 'Maintenance_Required']]
print("\nExemplo de Seleção (Múltiplas Colunas):")
print(selecao_colunas.head())

filtro_manutencao = df[df['Maintenance_Required'] == 1]
print(f"\nResultado Filtro 1: {len(filtro_manutencao)} veículos precisam de manutenção.")

filtro_ano = df[df['Year_of_Manufacture'] < 2015]
print(f"Resultado Filtro 2: {len(filtro_ano)} veículos são da frota antiga (pré-2015).")

# --- ITEM 6: TRANSFORMAÇÕES ---
print("\n" + "="*30)
print("ITEM 6: TRANSFORMAÇÕES")

# 1. Conversão de Data
print("\n[TRANSFORMAÇÃO 1: DATA]")
print(f"Tipo da coluna ANTES: {df['Last_Maintenance_Date'].dtype}")
df['Last_Maintenance_Date'] = pd.to_datetime(df['Last_Maintenance_Date'])
print(f"Tipo da coluna DEPOIS: {df['Last_Maintenance_Date'].dtype}")

# 2. Padronização de Texto (Make_and_Model para MAIÚSCULO)
print("\n[TRANSFORMAÇÃO 2: TEXTO]")
print("Exemplo ANTES:", df['Make_and_Model'].iloc[0])
df['Make_and_Model'] = df['Make_and_Model'].str.upper()
print("Exemplo DEPOIS:", df['Make_and_Model'].iloc[0])

# 3. Criação de Nova Coluna (Idle_Capacity)
print("\n[TRANSFORMAÇÃO 3: NOVA COLUNA]")
df['Idle_Capacity'] = df['Load_Capacity'] - df['Actual_Load']
print("Novas colunas criadas:")
print(df[['Load_Capacity', 'Actual_Load', 'Idle_Capacity']].head())

# 4. Remoção de Duplicatas (Caso existam)
print("\n[TRANSFORMAÇÃO 4: DUPLICATAS]")
antes_dup = len(df)
df = df.drop_duplicates()
depois_dup = len(df)
print(f"Linhas antes: {antes_dup} | Linhas depois: {depois_dup}")

# --- ITEM 7: AGRUPAMENTO ---
print("\n" + "="*30)
print("ITEM 7: AGRUPAMENTO")

# Agrupando por modelo de veículo para ver a média de custo de manutenção
agrupamento = df.groupby('Make_and_Model')['Maintenance_Cost'].mean().sort_values(ascending=False).head(10)

print("\nMédia de Custo de Manutenção por Modelo (Top 10):")
print(agrupamento)

# --- ITEM 10: VISUALIZAÇÃO DE DADOS ---
print("\nGerando gráfico para o Item 10...")

# Criando um Boxplot para ver a distribuição de custos por modelo
plt.figure(figsize=(12, 6))
# Filtrar apenas os modelos que apareceram no agrupamento para o gráfico não ficar poluído
top_modelos = agrupamento.index
df_filtrado_grafico = df[df['Make_and_Model'].isin(top_modelos)]

sns.boxplot(x='Make_and_Model', y='Maintenance_Cost', data=df_filtrado_grafico)
plt.title('Distribuição de Custos de Manutenção por Modelo (Top 10)')
plt.xticks(rotation=45) # Rotaciona os nomes para não amontoar
plt.tight_layout()

# Salva o gráfico como imagem 
plt.savefig('grafico_item_10.png')
print("Gráfico salvo como 'grafico_item_10.png'.")

plt.show()