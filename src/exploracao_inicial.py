
import pandas as pd

# Caminho da base de dados original
caminho = "data/raw/E Commerce Dataset.xlsx - E Comm.csv"

# Leitura do arquivo CSV
df = pd.read_csv(caminho)

# Exibe as primeiras linhas
print("PRIMEIRAS 5 LINHAS:")
print(df.head())

# Exibe as dimensões da base
print("\nDIMENSÕES DA BASE:")
print(df.shape)

# Exibe os nomes das colunas
print("\nCOLUNAS:")
print(df.columns.tolist())


# Informações gerais da base
print("\nINFORMAÇÕES DA BASE:")
df.info()

# Quantidade de valores ausentes por coluna
print("\nVALORES AUSENTES:")
print(df.isnull().sum())

# Estatísticas descritivas
print("\nESTATÍSTICAS DESCRITIVAS:")
print(df.describe())

# Distribuição da variável alvo Churn
print("\nDISTRIBUIÇÃO DO CHURN:")
print(df["Churn"].value_counts())

print("\nPERCENTUAL DO CHURN:")
print(df["Churn"].value_counts(normalize=True) * 100)